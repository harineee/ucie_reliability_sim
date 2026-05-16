"""
Sweep drivers for parameter studies.

These are the entry points used by the experiment scripts in
``experiments/`` and are kept deliberately small: each function performs a
single sweep over one parameter and returns a list of (parameter,
SimResult) pairs.
"""

from __future__ import annotations
import numpy as np
from dataclasses import asdict, replace
from typing import Callable, Iterable, List, Tuple, Optional

from .channel import UniformChannel, GilbertElliottChannel
from .retry import SimConfig, SimResult, simulate
from .analytical import retry_probability, undetected_error_bound
from .lane_repair import link_survival_prob, mc_link_survival


# -----------------------------------------------------------------------------
# Sweep over BER (uniform OR Gilbert-Elliott)
# -----------------------------------------------------------------------------

def sweep_ber(
    bers: Iterable[float],
    cfg: SimConfig,
    channel_factory: Optional[Callable[[float], object]] = None,
) -> List[Tuple[float, SimResult]]:
    """Run ``simulate`` once for each BER in ``bers``.

    Parameters
    ----------
    bers : iterable of float
        BER operating points to sweep.
    cfg : SimConfig
        Base configuration.  Each run uses a copy of ``cfg`` with the
        seed perturbed deterministically by the index, so reruns are
        reproducible.
    channel_factory : callable, optional
        Function mapping a BER to a channel object.  Defaults to
        ``UniformChannel``.  Pass a closure that builds a
        ``GilbertElliottChannel`` to sweep the bursty channel.

    Returns
    -------
    list of (BER, SimResult)
    """
    if channel_factory is None:
        channel_factory = UniformChannel

    out: List[Tuple[float, SimResult]] = []
    for i, ber in enumerate(bers):
        local_cfg = replace(cfg, seed=cfg.seed + i)
        channel = channel_factory(ber)
        result = simulate(channel, local_cfg)
        out.append((ber, result))
    return out


# -----------------------------------------------------------------------------
# Sweep over spare-lane count
# -----------------------------------------------------------------------------

def sweep_spare_lanes(
    N_data: int,
    spare_counts: Iterable[int],
    p_defects: Iterable[float],
    trials: int = 200_000,
    seed: int = 0,
) -> List[dict]:
    """Sweep lane-repair survival probability over (N_spare, p_defect) pairs.

    Returns one dict per (spare_count, p_defect) combination with:

        - 'N_spare', 'p_defect'
        - 'analytical'      : closed-form survival probability
        - 'mc_estimate'     : Monte Carlo survival probability
        - 'mc_halfwidth'    : 95% CI half-width on the MC estimate
        - 'abs_error'       : |analytical - mc_estimate|
    """
    rng = np.random.default_rng(seed)
    rows: List[dict] = []
    for s in spare_counts:
        for p in p_defects:
            analytical = link_survival_prob(N_data, s, p)
            mc_estimate, halfwidth = mc_link_survival(N_data, s, p, trials, rng)
            rows.append({
                "N_data": N_data,
                "N_spare": int(s),
                "p_defect": float(p),
                "analytical": analytical,
                "mc_estimate": mc_estimate,
                "mc_halfwidth": halfwidth,
                "abs_error": abs(analytical - mc_estimate),
            })
    return rows


# -----------------------------------------------------------------------------
# Sweep over CRC widths (analytical)
# -----------------------------------------------------------------------------

def sweep_crc_widths(
    L_flit_bits: int,
    bers: Iterable[float],
    crc_widths: Iterable[int],
) -> List[dict]:
    """Compute the analytical undetected-error bound for every (BER, w_crc)
    combination.

    This is the data backing Figure D and Table II of the survey paper.
    """
    rows: List[dict] = []
    for w in crc_widths:
        for ber in bers:
            pue = undetected_error_bound(L_flit_bits, ber, int(w))
            rows.append({
                "L_flit_bits": L_flit_bits,
                "w_crc": int(w),
                "ber": float(ber),
                "p_undetected_bound": float(pue),
            })
    return rows


# -----------------------------------------------------------------------------
# Sweep over flit formats (Table II of survey)
# -----------------------------------------------------------------------------

def sweep_flit_formats(
    flit_formats: dict,
    bers: Iterable[float],
) -> List[dict]:
    rows = []
    for ber in bers:
        for fmt_name, fmt in flit_formats.items():
            pue = undetected_error_bound(fmt.total_bits, ber, fmt.crc_bits_effective)
            p_retry = retry_probability(fmt.total_bits, ber)
            rows.append({
                "format": fmt_name,
                "payload_bytes": fmt.payload_bytes,
                "total_bytes": fmt.total_bytes,
                "L_flit_bits": fmt.total_bits,
                "w_crc": fmt.crc_bits_effective,
                "ber": float(ber),
                "p_retry": float(p_retry),
                "p_undetected_bound": float(pue),
            })
    return rows
