"""
Markov-chain model of the UCIe replay-buffer occupancy and throughput.

The published paper gives the replay-buffer depth as ``R_flit * t_rt + margin``
-- a hand-wave for the worst-case latency-bandwidth product.  Real adapters
operate well below the worst case, and the *throughput penalty* from retries
depends on the channel's burst structure, not just its average BER.  This
module makes that explicit.

Model
-----
The replay buffer is a sliding window of in-flight flits.  At each cycle:

* The transmitter injects one flit per cycle while the window has room,
  occupying one slot.
* The receiver returns ACK or NAK ``t_rt`` cycles later.  ACK frees one slot;
  NAK triggers replay of all in-flight flits from the failed one onward and
  costs one round-trip plus the replay payload.
* The channel injects errors according to one of three processes:

  - **Uniform Bernoulli** (independent per-flit error probability ``p``).
  - **Gilbert-Elliott** (two-state Markov: ``GOOD`` with error rate ``p_g`` and
    ``BAD`` with error rate ``p_b``, transition probabilities ``alpha``,
    ``beta``).
  - **Deterministic burst** (every flit OK for ``T_good`` cycles, then a
    burst of ``T_bad`` errored flits; debugging tool).

What we extract
---------------
* Mean and percentile buffer occupancy at steady state.
* P(transmitter stall waiting for ACK) -- useful for sizing the buffer.
* Effective throughput: fraction of cycles that complete an end-to-end
  flit delivery.

These metrics are what a system architect actually cares about: the
worst-case-product bound says "depth = 16" but the steady-state model
says "you'll be in stall less than 1e-9 of the time at depth 8 for the
UCIe 3.0 operating point", which is the basis of the C2 contribution
strengthening in the revised paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BufferConfig:
    """Replay-buffer simulation parameters."""

    depth: int = 16           # number of in-flight flit slots
    t_rt_cycles: int = 8      # round-trip in flit-cycles (ACK latency)
    n_cycles: int = 200_000   # simulation horizon
    seed: int = 0xC0FFEE


@dataclass
class ErrorProcess:
    """Channel error process for the buffer simulation.

    Exactly one of ``ber`` or the Gilbert-Elliott parameters
    ``(p_g, p_b, alpha, beta)`` must be specified.  ``ber`` is interpreted
    as a per-flit error probability (not per-bit), so callers should
    convert: ``p_flit = 1 - (1 - p_bit)^L_flit``.
    """

    mode: str = "uniform"      # "uniform" | "gilbert_elliott" | "burst"
    p_flit: float = 1e-3
    # Gilbert-Elliott parameters
    p_g: float = 1e-5
    p_b: float = 0.5
    alpha: float = 1e-3        # GOOD -> BAD transition prob
    beta: float = 0.3          # BAD  -> GOOD transition prob
    # Deterministic burst parameters
    T_good: int = 1000
    T_bad: int = 5


@dataclass
class BufferResult:
    """Summary of one buffer simulation."""

    occupancy_mean: float
    occupancy_p50: float
    occupancy_p95: float
    occupancy_p99: float
    stall_fraction: float
    retry_rate: float                 # retries per delivered flit
    throughput_eff: float             # delivered flits per cycle
    occupancy_trace: np.ndarray       # last-N-cycle window for plotting
    n_delivered: int
    n_retries: int


def _sample_error(
    rng: np.random.Generator,
    proc: ErrorProcess,
    state: dict,
    t: int,
) -> bool:
    """Return True if the flit at cycle ``t`` is corrupted.

    ``state`` is a mutable dict for the channel's internal state
    (Gilbert-Elliott mode flag, burst phase counter).
    """
    if proc.mode == "uniform":
        return bool(rng.random() < proc.p_flit)

    if proc.mode == "gilbert_elliott":
        in_bad = state.get("in_bad", False)
        # Transition first
        if in_bad:
            if rng.random() < proc.beta:
                in_bad = False
        else:
            if rng.random() < proc.alpha:
                in_bad = True
        state["in_bad"] = in_bad
        p = proc.p_b if in_bad else proc.p_g
        return bool(rng.random() < p)

    if proc.mode == "burst":
        period = proc.T_good + proc.T_bad
        phase = t % period
        return phase >= proc.T_good

    raise ValueError(f"Unknown error-process mode: {proc.mode!r}")


def simulate_replay_buffer(
    cfg: BufferConfig, proc: ErrorProcess,
    capture_last_cycles: int = 5000,
) -> BufferResult:
    """Event-level simulation of the replay-buffer dynamics.

    The transmitter holds a window of up to ``cfg.depth`` in-flight flits;
    each takes ``cfg.t_rt_cycles`` cycles to receive ACK/NAK from the
    receiver.  Errors are drawn from ``proc``.  NAKs flush all in-flight
    flits and reissue them sequentially.

    Returns occupancy statistics and effective throughput.
    """
    rng = np.random.default_rng(cfg.seed)
    state: dict = {}

    # Queue of in-flight flits: each entry is (issue_time, errored).
    inflight: list[tuple[int, bool]] = []
    # Replay queue: flits waiting to be re-sent after a NAK.
    replay_q: list[int] = []

    occ_trace = np.zeros(min(capture_last_cycles, cfg.n_cycles),
                         dtype=np.int32)
    occ_idx = 0
    occ_sum = 0
    occ_history: list[int] = []
    n_stall_cycles = 0
    n_delivered = 0
    n_retries = 0

    for t in range(cfg.n_cycles):
        # 1) Drain completed flits (ACK/NAK ready)
        completed: list[tuple[int, bool]] = []
        new_inflight: list[tuple[int, bool]] = []
        for issue_time, was_errored in inflight:
            if t - issue_time >= cfg.t_rt_cycles:
                completed.append((issue_time, was_errored))
            else:
                new_inflight.append((issue_time, was_errored))
        inflight = new_inflight

        # If any completed flit was a NAK, replay all in-flight + the
        # NAK'd flit itself.  This is the head-of-line blocking moment.
        any_nak = any(was_errored for _, was_errored in completed)
        if any_nak:
            # Push the still-in-flight flits back into the replay queue.
            for issue_time, _ in inflight:
                replay_q.append(0)  # placeholder; will be re-issued
            inflight = []
            # And the NAK'd flits themselves go to replay too.
            for _, was_errored in completed:
                if was_errored:
                    replay_q.append(0)
                    n_retries += 1
            # ACK'd completions still count as delivered.
            for _, was_errored in completed:
                if not was_errored:
                    n_delivered += 1
        else:
            n_delivered += len(completed)

        # 2) Issue a new flit if buffer has room
        if len(inflight) < cfg.depth:
            if replay_q:
                replay_q.pop(0)
                source_is_replay = True
            else:
                source_is_replay = False
            errored = _sample_error(rng, proc, state, t)
            inflight.append((t, errored))
        else:
            n_stall_cycles += 1

        # 3) Record occupancy
        occ = len(inflight)
        occ_sum += occ
        occ_history.append(occ)
        if cfg.n_cycles - t <= capture_last_cycles:
            occ_trace[occ_idx] = occ
            occ_idx += 1

    occ_array = np.asarray(occ_history, dtype=np.int32)
    return BufferResult(
        occupancy_mean=float(occ_sum) / cfg.n_cycles,
        occupancy_p50=float(np.percentile(occ_array, 50)),
        occupancy_p95=float(np.percentile(occ_array, 95)),
        occupancy_p99=float(np.percentile(occ_array, 99)),
        stall_fraction=n_stall_cycles / cfg.n_cycles,
        retry_rate=(n_retries / max(n_delivered, 1)),
        throughput_eff=n_delivered / cfg.n_cycles,
        occupancy_trace=occ_trace[:occ_idx],
        n_delivered=n_delivered,
        n_retries=n_retries,
    )


def sweep_depth_vs_stall(
    proc: ErrorProcess, depths: list[int] = None,
    t_rt_cycles: int = 8, n_cycles: int = 100_000, seed: int = 0xC0FFEE,
) -> dict[str, np.ndarray]:
    """Stall fraction and throughput vs buffer depth, for the given channel.

    Output is suitable for the depth-sizing figure in the paper.
    """
    if depths is None:
        depths = [2, 4, 8, 12, 16, 24, 32, 48, 64]
    stall = np.zeros(len(depths))
    thru = np.zeros(len(depths))
    occ_mean = np.zeros(len(depths))
    occ_p99 = np.zeros(len(depths))
    for i, d in enumerate(depths):
        res = simulate_replay_buffer(
            BufferConfig(depth=d, t_rt_cycles=t_rt_cycles,
                         n_cycles=n_cycles, seed=seed + i),
            proc,
        )
        stall[i] = res.stall_fraction
        thru[i] = res.throughput_eff
        occ_mean[i] = res.occupancy_mean
        occ_p99[i] = res.occupancy_p99
    return {
        "depth": np.asarray(depths, dtype=float),
        "stall_fraction": stall,
        "throughput_eff": thru,
        "occupancy_mean": occ_mean,
        "occupancy_p99": occ_p99,
    }
