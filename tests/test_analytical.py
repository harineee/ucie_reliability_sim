"""Unit tests for src.analytical and Monte Carlo consistency checks."""

import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT)

from src.analytical import (
    retry_probability,
    undetected_error_bound,
    burst_detection_certainty,
)
from src.channel import UniformChannel
from src.retry import SimConfig, simulate


def test_retry_probability_zero_ber_is_zero():
    assert retry_probability(2048, 0.0) == 0.0


def test_retry_probability_unit_ber_is_one():
    assert retry_probability(2048, 0.9999) > 0.9999


def test_retry_probability_linear_at_tiny_ber():
    ber = 1e-12
    L = 2048
    assert abs(retry_probability(L, ber) - L * ber) / (L * ber) < 1e-6


def test_retry_probability_vectorises():
    bers = np.array([1e-12, 1e-9, 1e-6])
    out = retry_probability(2048, bers)
    assert out.shape == bers.shape
    assert np.all(np.diff(out) > 0)


def test_undetected_error_bound_zero_crc_returns_retry():
    ber = 1e-9
    L = 2048
    p_retry = retry_probability(L, ber)
    p_ue = undetected_error_bound(L, ber, 0)
    assert np.isclose(p_retry, p_ue)


def test_undetected_error_bound_scales_with_crc_width():
    ber = 1e-9
    L = 2048
    p_16 = undetected_error_bound(L, ber, 16)
    p_32 = undetected_error_bound(L, ber, 32)
    p_128 = undetected_error_bound(L, ber, 128)
    assert p_16 > p_32 > p_128


def test_burst_certainty():
    assert burst_detection_certainty(w_crc=32, burst_length_bits=32)
    assert not burst_detection_certainty(w_crc=32, burst_length_bits=33)


def test_mc_retry_rate_matches_analytical_at_moderate_ber():
    """At a BER where MC observes events frequently, the empirical retry
    rate should match the analytical retry probability within 5%."""
    ber = 1e-6
    L = 2048
    n_flits = 200_000
    cfg = SimConfig(n_flits=n_flits, L_flit_bits=L, w_crc=128, seed=1)
    result = simulate(UniformChannel(ber), cfg)
    expected = retry_probability(L, ber)
    rel_err = abs(result.retry_rate - expected) / expected
    assert rel_err < 0.05, f"empirical={result.retry_rate:.4e}, expected={expected:.4e}"


if __name__ == "__main__":
    test_retry_probability_zero_ber_is_zero()
    test_retry_probability_unit_ber_is_one()
    test_retry_probability_linear_at_tiny_ber()
    test_retry_probability_vectorises()
    test_undetected_error_bound_zero_crc_returns_retry()
    test_undetected_error_bound_scales_with_crc_width()
    test_burst_certainty()
    test_mc_retry_rate_matches_analytical_at_moderate_ber()
    print("analytical tests passed")
