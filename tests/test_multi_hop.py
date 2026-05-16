"""Unit tests for src.multi_hop."""

from __future__ import annotations
import math

import pytest

from src.multi_hop import (
    HopParams, MultiHopPath,
    cxl_mem_2hop, cxl_mem_3hop, hetero_path,
    sweep_hop_count, sweep_e2e_width,
)


def test_single_hop_matches_per_hop_residual() -> None:
    """A 1-hop path's residual equals the per-hop residual."""
    h = HopParams(ber=1e-12, w_crc_bits=32)
    path = MultiHopPath(hops=[h], w_e2e_crc_bits=0)
    assert path.end_to_end_residual_no_e2e_crc() == h.per_hop_residual()


def test_union_bound_for_small_per_hop() -> None:
    """For small per-hop residuals, end-to-end is approximately N * p_hop."""
    h = HopParams(ber=1e-12, w_crc_bits=32)
    p_hop = h.per_hop_residual()
    for n in (2, 3, 5, 10):
        path = MultiHopPath(hops=[h] * n, w_e2e_crc_bits=0)
        residual = path.end_to_end_residual_no_e2e_crc()
        # Union bound: exact match in the small-p regime
        assert residual == pytest.approx(n * p_hop, rel=1e-6)


def test_e2e_crc_attenuation() -> None:
    """A w-bit e2e CRC attenuates residual by 2^-w."""
    h = HopParams(ber=1e-12, w_crc_bits=32)
    n_hops = 3
    no_e2e = MultiHopPath(hops=[h] * n_hops, w_e2e_crc_bits=0)
    with_e2e_32 = MultiHopPath(hops=[h] * n_hops, w_e2e_crc_bits=32)

    ratio = no_e2e.end_to_end_residual_no_e2e_crc() / \
            with_e2e_32.end_to_end_residual_with_e2e_crc()
    # Expected attenuation: 2^32 ~= 4.3e9
    assert math.isclose(ratio, 2 ** 32, rel_tol=1e-3)


def test_hetero_path_respects_per_hop_params() -> None:
    """Heterogeneous BERs and CRC widths combine correctly."""
    bers = [1e-12, 1e-9, 1e-15]
    widths = [32, 16, 64]
    path = hetero_path(bers, widths, w_e2e=0)
    pis = path.per_hop_residuals()
    assert len(pis) == 3
    # The middle hop (1e-9 BER, 16-bit CRC) should dominate
    assert pis[1] > pis[0]
    assert pis[1] > pis[2]


def test_cxl_mem_topologies_match_paper_numbers() -> None:
    """Smoke-check the documented worked example."""
    p2 = cxl_mem_2hop(ber=1e-12, w_e2e=32)
    assert p2.n_hops == 2
    # 2-hop, 32b per-hop CRC, 32b E2E CRC: ~ 2 * 4.8e-19 * 2^-32 ~= 2.2e-28
    r = p2.end_to_end_residual_with_e2e_crc()
    assert 1e-29 < r < 1e-27

    p3 = cxl_mem_3hop(ber=1e-12)
    assert p3.n_hops == 3


def test_sweep_hop_count_shape() -> None:
    sw = sweep_hop_count(max_hops=4, w_e2e_options=(0, 32))
    assert len(sw["hop_counts"]) == 4
    assert "residual_no_e2e" in sw
    assert "residual_w_e2e_32b" in sw
    # E2E CRC must give lower residual
    for i in range(4):
        assert sw["residual_w_e2e_32b"][i] < sw["residual_no_e2e"][i]


def test_sweep_e2e_width_is_monotone_decreasing() -> None:
    """Wider e2e CRC -> lower residual."""
    sw = sweep_e2e_width(n_hops=3, e2e_widths=(0, 16, 32, 48))
    rs = sw["residual"]
    for i in range(1, len(rs)):
        assert rs[i] < rs[i - 1]
