"""
Event-level retry / replay loop.

This is the core Monte Carlo driver.  For each flit we

    1. advance the channel state by one flit period,
    2. sample whether the flit is in error using the channel's
       ``flit_error_prob`` (a single Bernoulli trial, not L_flit Bernoullis),
    3. if FEC is enabled, sample whether FEC recovers the flit using the
       analytical residual-error probability for the current channel state,
    4. if the flit still fails, charge a replay round-trip and resample
       until the flit succeeds or the configured retry cap is reached, in
       which case we charge a link retrain and reset.

Latency accounting
------------------
We charge the following ns per flit:

    - one ``flit_period_ns`` for the initial transmission,
    - ``fec_decode_latency_ns`` on every flit if FEC is enabled,
    - on each retry, one ``rt_latency_ns`` (sideband NAK round-trip) plus
      one ``flit_period_ns`` for the replay,
    - on retrain, a fixed ``retrain_latency_ns`` penalty.

Because UCIe runs hundreds of lanes in parallel, the ``flit_period_ns`` we
use is the per-flit interval at the cluster bandwidth, not the per-lane
bit period.  At 64 GT/s on 64 data lanes a 256 B flit clears the link in
~256 ns / 64 lanes / 0.0156 ns/bit ~= 4 ns, which is the default we use.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Optional

from .channel import UniformChannel, GilbertElliottChannel, ThermalDriftChannel
from .fec import rs_residual_flit_error


# -----------------------------------------------------------------------------
# Configuration and result objects
# -----------------------------------------------------------------------------

@dataclass
class SimConfig:
    """Configuration for a single simulator run.

    All time-domain quantities are in nanoseconds.  The defaults
    correspond to a UCIe 3.0 64 GT/s advanced-package module with a
    256 B flit and Fmt5-style 160-bit CRC.
    """

    n_flits: int = 1_000_000
    L_flit_bits: int = 2048
    w_crc: int = 128

    flit_period_ns: float = 4.0
    rt_latency_ns: float = 4.0
    retrain_latency_ns: float = 1000.0

    fec_enabled: bool = False
    fec_decode_latency_ns: float = 2.0
    fec_symbol_bits: int = 8
    fec_interleave: int = 3
    fec_t_correct: int = 1

    max_retries_before_retrain: int = 5
    seed: int = 42


@dataclass
class SimResult:
    """Aggregate results from a single simulator run."""

    config: dict
    n_flits: int
    n_retries: int
    n_retrains: int
    n_undetected_estimated: float           # expected, not observed
    total_time_ns: float
    retry_rate: float                       # retries / flits
    retrain_rate: float                     # retrains / flits
    mean_latency_per_flit_ns: float

    @classmethod
    def empty(cls, cfg: SimConfig) -> "SimResult":
        return cls(
            config=asdict(cfg),
            n_flits=0,
            n_retries=0,
            n_retrains=0,
            n_undetected_estimated=0.0,
            total_time_ns=0.0,
            retry_rate=0.0,
            retrain_rate=0.0,
            mean_latency_per_flit_ns=0.0,
        )


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

def simulate(channel, cfg: SimConfig) -> SimResult:
    """Run the event-level retry/replay simulator.

    Parameters
    ----------
    channel : UniformChannel | GilbertElliottChannel | ThermalDriftChannel
        Any object exposing ``step(dt) -> ChannelState`` and
        ``flit_error_prob(L_flit_bits, t) -> float``.
    cfg : SimConfig
        Run configuration.

    Returns
    -------
    SimResult
        Aggregated retry rate, retrain rate, total latency, and an
        analytical estimate of the number of undetected errors that
        leaked through the CRC of the surviving flits.

    Notes
    -----
    Per-flit ``flit_error_prob`` is sampled once and used to decide both
    the initial transmission and the retry retransmissions.  This is an
    optimistic but reasonable assumption: a bursty channel that errors
    out the first transmission is likely to error out the retry too.  We
    instead refresh the channel state between retries by calling
    ``channel.step`` again, which lets the Markov chain transition out of
    the Bad state during the round-trip wait.
    """
    rng = np.random.default_rng(cfg.seed)

    n_retries = 0
    n_retrains = 0
    total_time_ns = 0.0
    sum_p_ue = 0.0      # analytical expected undetected errors (rare)

    p_escape_per_flit = 2.0 ** (-cfg.w_crc) if cfg.w_crc > 0 else 1.0

    for i in range(cfg.n_flits):
        ch_state = channel.step(cfg.flit_period_ns * 1e-9)
        t_now_s = ch_state.t_seconds
        p_err = channel.flit_error_prob(cfg.L_flit_bits, t=t_now_s)

        # Initial transmission
        total_time_ns += cfg.flit_period_ns
        if cfg.fec_enabled:
            total_time_ns += cfg.fec_decode_latency_ns

        has_err = rng.random() < p_err

        # FEC recovery
        if has_err and cfg.fec_enabled:
            p_residual = rs_residual_flit_error(
                cfg.L_flit_bits,
                ch_state.ber,
                symbol_bits=cfg.fec_symbol_bits,
                interleave=cfg.fec_interleave,
                t_correct=cfg.fec_t_correct,
            )
            has_err = rng.random() < p_residual

        # Track expected undetected errors analytically (cannot observe
        # them via MC at realistic CRC widths)
        sum_p_ue += p_err * p_escape_per_flit

        if not has_err:
            continue

        # ---- retry loop ---------------------------------------------------
        n_retries += 1
        retries = 0
        cleared = False
        while retries < cfg.max_retries_before_retrain:
            retries += 1
            ch_state = channel.step(cfg.flit_period_ns * 1e-9)
            p_err_retry = channel.flit_error_prob(cfg.L_flit_bits, t=ch_state.t_seconds)
            total_time_ns += cfg.rt_latency_ns + cfg.flit_period_ns
            if cfg.fec_enabled:
                total_time_ns += cfg.fec_decode_latency_ns
            has_err_retry = rng.random() < p_err_retry
            if has_err_retry and cfg.fec_enabled:
                p_res = rs_residual_flit_error(
                    cfg.L_flit_bits,
                    ch_state.ber,
                    symbol_bits=cfg.fec_symbol_bits,
                    interleave=cfg.fec_interleave,
                    t_correct=cfg.fec_t_correct,
                )
                has_err_retry = rng.random() < p_res
            if not has_err_retry:
                cleared = True
                break

        if not cleared:
            n_retrains += 1
            total_time_ns += cfg.retrain_latency_ns

    return SimResult(
        config=asdict(cfg),
        n_flits=cfg.n_flits,
        n_retries=n_retries,
        n_retrains=n_retrains,
        n_undetected_estimated=sum_p_ue,
        total_time_ns=total_time_ns,
        retry_rate=n_retries / cfg.n_flits,
        retrain_rate=n_retrains / cfg.n_flits,
        mean_latency_per_flit_ns=total_time_ns / cfg.n_flits,
    )
