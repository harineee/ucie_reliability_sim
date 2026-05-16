"""Unit tests for src.fec."""

import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT)

from src.fec import (
    rs_residual_flit_error,
    rs_correction_capability,
    fec_overhead_bytes,
)


def test_correction_capability():
    # PCIe 6.0 uses 6 bytes of parity per flit across 3 codewords, i.e.
    # 2 parity bytes per codeword. RS over GF(2^8) corrects (n-k)/2 = 1.
    assert rs_correction_capability(2) == 1
    assert rs_correction_capability(8) == 4


def test_residual_decreases_with_lower_ber():
    L = 2048
    p_high = rs_residual_flit_error(L, 1e-5)
    p_low = rs_residual_flit_error(L, 1e-9)
    assert p_low < p_high


def test_residual_at_zero_ber_is_zero():
    L = 2048
    p = rs_residual_flit_error(L, 0.0)
    assert p == 0.0


def test_burst_amplification_worsens_residual():
    L = 2048
    ber = 1e-7
    p_plain = rs_residual_flit_error(L, ber, burst_amplification=1.0)
    p_burst = rs_residual_flit_error(L, ber, burst_amplification=5.0)
    assert p_burst > p_plain


def test_higher_t_correct_lowers_residual():
    L = 2048
    ber = 1e-5
    p_t1 = rs_residual_flit_error(L, ber, t_correct=1)
    p_t3 = rs_residual_flit_error(L, ber, t_correct=3)
    assert p_t3 < p_t1


def test_fec_overhead_bytes():
    assert fec_overhead_bytes() == 6  # PCIe-6 default


if __name__ == "__main__":
    test_correction_capability()
    test_residual_decreases_with_lower_ber()
    test_residual_at_zero_ber_is_zero()
    test_burst_amplification_worsens_residual()
    test_higher_t_correct_lowers_residual()
    test_fec_overhead_bytes()
    print("fec tests passed")
