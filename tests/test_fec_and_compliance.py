"""Unit tests for src.fec_pipeline and src.ber_to_compliance."""

from __future__ import annotations
import math

import numpy as np
import pytest

from src.fec_pipeline import (
    RSCode, symbol_error_probability,
    fec_decoder_failure_prob, fec_miscorrection_prob,
    fec_then_crc_residual, compare_ucie_vs_pcie,
)
from src.ber_to_compliance import (
    q_function, ber_from_snr, ber_from_margin,
    margin_from_ber, ThermalProfile, thermal_ber_trace,
)


# ---------- fec_pipeline -------------------------------------------------

def test_rs_code_default_pcie_params() -> None:
    rs = RSCode()
    assert rs.m == 8
    assert rs.n == 255
    assert rs.k == 252
    assert rs.t == 1
    assert rs.interleave == 3


def test_symbol_error_prob_monotone() -> None:
    for m in (4, 8, 12):
        bers = [0, 1e-9, 1e-6, 1e-3]
        prev = -1.0
        for b in bers:
            p = symbol_error_probability(b, m)
            assert p >= prev
            prev = p


def test_fec_failure_decreases_with_clean_channel() -> None:
    rs = RSCode()
    p_clean = fec_decoder_failure_prob(symbol_error_probability(1e-12, 8),
                                       rs)
    p_dirty = fec_decoder_failure_prob(symbol_error_probability(1e-3, 8),
                                       rs)
    assert p_dirty > p_clean


def test_pcie_residual_below_target() -> None:
    """PCIe 6.0 at BER=1e-6 produces p_silent well below 1e-15."""
    out = fec_then_crc_residual(p_bit=1e-6, rs=RSCode(), w_crc_bits=64)
    assert out["p_silent"] < 1e-15


def test_ucie_residual_below_target_without_fec() -> None:
    """UCIe at BER=1e-12 also clears 1e-15 without any FEC."""
    cmp = compare_ucie_vs_pcie(ber_ucie=1e-12, ber_pcie=1e-6)
    assert cmp["ucie"]["p_silent"] < 1e-15
    assert cmp["pcie"]["p_silent"] < 1e-15


# ---------- ber_to_compliance --------------------------------------------

def test_q_function_known_values() -> None:
    # Q(0) = 0.5, Q(inf) -> 0
    assert q_function(0.0) == pytest.approx(0.5)
    assert q_function(10.0) < 1e-20


def test_ber_from_snr_monotone_decreasing() -> None:
    snrs = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    bers = ber_from_snr(snrs)
    for i in range(1, len(bers)):
        assert bers[i] < bers[i - 1]


def test_margin_zero_recovers_compliance() -> None:
    """At margin = 0 dB the BER hits the compliance threshold."""
    for target in (1e-12, 1e-15):
        b = float(ber_from_margin(0.0, ber_compliance=target))
        assert math.isclose(b, target, rel_tol=1e-2)


def test_margin_round_trip() -> None:
    """ber_from_margin and margin_from_ber should be inverses."""
    for m in (0.0, 1.0, 2.0, 5.0):
        b = ber_from_margin(m, ber_compliance=1e-12)
        m_back = float(margin_from_ber(b, ber_compliance=1e-12))
        assert math.isclose(m, m_back, abs_tol=0.05)


def test_thermal_ber_trace_recalibration() -> None:
    """100ms recal should yield a lower mean BER than no recal."""
    pf_no = ThermalProfile(margin_dB_initial=1.5, drift_dB_per_K=0.3,
                            dT_dt_K_per_s=2.0, duration_s=5.0, n_samples=200,
                            recal_interval_s=1e9, ber_compliance=1e-12)
    pf_fast = ThermalProfile(margin_dB_initial=1.5, drift_dB_per_K=0.3,
                              dT_dt_K_per_s=2.0, duration_s=5.0, n_samples=200,
                              recal_interval_s=0.1, ber_compliance=1e-12)
    _, ber_no = thermal_ber_trace(pf_no)
    _, ber_fast = thermal_ber_trace(pf_fast)
    assert ber_fast.mean() < ber_no.mean()
