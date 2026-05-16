"""Unit tests for src.lane_repair."""

import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT)

from src.lane_repair import (
    link_survival_prob,
    mc_link_survival,
    expected_repaired_lanes,
    break_even_spare_count,
)


def test_no_defects_always_survives():
    assert link_survival_prob(64, 4, 0.0) == 1.0


def test_certain_defects_only_survive_with_full_redundancy():
    assert link_survival_prob(64, 0, 1.0) == 0.0
    assert link_survival_prob(64, 64, 1.0) == 0.0  # need at most 64 defects in 128


def test_mc_matches_analytical():
    rng = np.random.default_rng(42)
    for N_data, N_spare, p in [(64, 4, 1e-3), (32, 2, 1e-2), (16, 1, 1e-1)]:
        analytical = link_survival_prob(N_data, N_spare, p)
        mc, halfwidth = mc_link_survival(N_data, N_spare, p, 50_000, rng)
        # Allow 3x the 95% half-width margin
        assert abs(analytical - mc) < 3 * halfwidth + 0.01, \
            f"N={N_data},S={N_spare},p={p}: analytical={analytical}, mc={mc}"


def test_more_spares_means_higher_survival():
    p = 1e-2
    for s in range(0, 8):
        assert link_survival_prob(64, s, p) <= link_survival_prob(64, s + 1, p)


def test_expected_repaired_lanes_bounded():
    p = 1e-3
    e = expected_repaired_lanes(64, 4, p)
    assert 0 <= e <= 4


def test_break_even_spare_count():
    s = break_even_spare_count(64, 1e-3, target_survival=0.9999)
    assert s >= 0
    assert link_survival_prob(64, s, 1e-3) >= 0.9999
    if s > 0:
        assert link_survival_prob(64, s - 1, 1e-3) < 0.9999


if __name__ == "__main__":
    test_no_defects_always_survives()
    test_certain_defects_only_survive_with_full_redundancy()
    test_mc_matches_analytical()
    test_more_spares_means_higher_survival()
    test_expected_repaired_lanes_bounded()
    test_break_even_spare_count()
    print("lane_repair tests passed")
