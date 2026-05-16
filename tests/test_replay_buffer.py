"""Unit tests for src.replay_buffer."""

from __future__ import annotations

import pytest

from src.replay_buffer import (
    BufferConfig, ErrorProcess, simulate_replay_buffer,
    sweep_depth_vs_stall,
)


def test_clean_channel_no_retries() -> None:
    """At p=0 there are no retries and no stalls."""
    cfg = BufferConfig(depth=16, t_rt_cycles=8, n_cycles=5000)
    proc = ErrorProcess(mode="uniform", p_flit=0.0)
    res = simulate_replay_buffer(cfg, proc)
    assert res.n_retries == 0
    assert res.stall_fraction == 0.0
    # Effective throughput is close to 1.0 minus the round-trip start-up phase
    assert res.throughput_eff > 0.9


def test_shallow_buffer_stalls_on_long_rt() -> None:
    """Depth < t_rt forces stalls every cycle once the buffer fills."""
    cfg = BufferConfig(depth=2, t_rt_cycles=8, n_cycles=5000)
    proc = ErrorProcess(mode="uniform", p_flit=0.0)
    res = simulate_replay_buffer(cfg, proc)
    # The buffer fills in 2 cycles, then stalls for 6 cycles until the
    # first ACK arrives.  Steady-state stall fraction is 6/8.
    assert res.stall_fraction > 0.6


def test_uniform_retry_rate_matches_p_flit() -> None:
    """At p_flit ≈ p, the retry rate is approximately p."""
    p = 1e-3
    cfg = BufferConfig(depth=16, t_rt_cycles=8, n_cycles=50_000)
    proc = ErrorProcess(mode="uniform", p_flit=p)
    res = simulate_replay_buffer(cfg, proc)
    # Retries per delivered flit is approximately p, plus the head-of-line
    # amplification (every NAK invalidates the in-flight window).  We give
    # the upper bound 8*p (~ p * (in-flight window)).
    assert res.retry_rate <= 8 * p + 1e-3


def test_gilbert_elliott_runs_without_error() -> None:
    """Smoke test the GE mode."""
    cfg = BufferConfig(depth=16, t_rt_cycles=8, n_cycles=5000)
    proc = ErrorProcess(mode="gilbert_elliott",
                        p_g=1e-7, p_b=0.3, alpha=1e-3, beta=0.3)
    res = simulate_replay_buffer(cfg, proc)
    assert res.n_delivered > 0


def test_sweep_depth_vs_stall_returns_arrays() -> None:
    proc = ErrorProcess(mode="uniform", p_flit=1e-3)
    out = sweep_depth_vs_stall(proc, depths=[4, 8, 16],
                                n_cycles=3000, t_rt_cycles=8)
    assert set(out.keys()) >= {"depth", "stall_fraction",
                                "throughput_eff", "occupancy_mean",
                                "occupancy_p99"}
    assert len(out["depth"]) == 3
    # Stall fraction should be monotone non-increasing in depth
    sf = out["stall_fraction"]
    assert sf[0] >= sf[1] >= sf[2]
