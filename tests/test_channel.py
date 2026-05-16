"""Unit tests for src.channel."""

import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT)

from src.channel import (
    UniformChannel,
    GilbertElliottChannel,
    ThermalDriftChannel,
)


def test_uniform_flit_error_prob_matches_analytical():
    ber = 1e-9
    L = 2048
    ch = UniformChannel(ber)
    expected = 1.0 - (1.0 - ber) ** L
    assert np.isclose(ch.flit_error_prob(L), expected, rtol=1e-10)


def test_uniform_flit_error_prob_at_tiny_ber():
    """At BER=1e-15 the linear approximation should match within 1e-3 relative."""
    ber = 1e-15
    L = 2048
    ch = UniformChannel(ber)
    approx = L * ber
    actual = ch.flit_error_prob(L)
    assert abs(actual - approx) / approx < 1e-3


def test_uniform_rejects_invalid_ber():
    try:
        UniformChannel(-0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("UniformChannel should reject negative BER")

    try:
        UniformChannel(1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("UniformChannel should reject BER >= 1")


def test_gilbert_elliott_steady_state():
    p_GB, p_BG = 0.01, 0.10
    expected_pB = p_GB / (p_GB + p_BG)
    rng = np.random.default_rng(0)
    ch = GilbertElliottChannel(1e-15, 1e-9, p_GB, p_BG, rng=rng)
    assert np.isclose(ch.steady_state_p_bad(), expected_pB)

    # Empirically validate steady state by stepping the chain
    n_steps = 200_000
    bad_count = 0
    for _ in range(n_steps):
        s = ch.step(1.0)
        if s.burst_state == "B":
            bad_count += 1
    p_bad_empirical = bad_count / n_steps
    assert abs(p_bad_empirical - expected_pB) < 0.005, \
        f"empirical P(B)={p_bad_empirical} expected {expected_pB}"


def test_gilbert_elliott_mean_burst_length():
    ch = GilbertElliottChannel(0, 1e-3, 0.1, 0.2)
    assert np.isclose(ch.mean_burst_length(), 5.0)


def test_thermal_drift_resets():
    ch = ThermalDriftChannel(ber0=1e-12, alpha_per_K=0.2,
                              dT_rate_K_per_s=10.0, t_recal_s=1.0)
    ber_at_zero = ch._ber_at(0.0)
    ber_just_before_recal = ch._ber_at(0.999)
    ber_just_after_recal = ch._ber_at(1.001)
    assert ber_just_before_recal > ber_at_zero
    assert np.isclose(ber_at_zero, ber_just_after_recal, rtol=1e-3)


if __name__ == "__main__":
    test_uniform_flit_error_prob_matches_analytical()
    test_uniform_flit_error_prob_at_tiny_ber()
    test_uniform_rejects_invalid_ber()
    test_gilbert_elliott_steady_state()
    test_gilbert_elliott_mean_burst_length()
    test_thermal_drift_resets()
    print("channel tests passed")
