"""Unit tests for src.correlated_defects."""

from __future__ import annotations
import numpy as np
import pytest

from src.correlated_defects import (
    LaneGrid, draw_defect_mask,
    repair_global_pool, repair_adjacent_only,
    survival_probability,
)


def test_lane_grid_shapes() -> None:
    g = LaneGrid(n_data_x=8, n_data_y=8, n_spare_y=2)
    assert g.n_data == 64
    assert g.shape == (10, 8)
    assert g.n_spare == 16


def test_zero_defects_always_survive() -> None:
    """Zero-defect mask trivially survives both repair policies."""
    g = LaneGrid(n_data_x=4, n_data_y=4, n_spare_y=1)
    mask = np.zeros(g.shape, dtype=bool)
    assert repair_global_pool(mask, g)
    assert repair_adjacent_only(mask, g)


def test_all_defective_never_survives_pool() -> None:
    g = LaneGrid(n_data_x=4, n_data_y=4, n_spare_y=1)
    mask = np.ones(g.shape, dtype=bool)
    assert not repair_global_pool(mask, g)


def test_pool_is_lenient_vs_adjacency() -> None:
    """For a given defect mask, pool repair >= adjacent repair."""
    g = LaneGrid(n_data_x=8, n_data_y=8, n_spare_y=2)
    rng = np.random.default_rng(42)
    for _ in range(20):
        mask = draw_defect_mask(g, "independent", 0.02, rng)
        pool_ok = repair_global_pool(mask, g)
        adj_ok = repair_adjacent_only(mask, g)
        if adj_ok:
            assert pool_ok, "adjacent repair succeeded but pool failed?!"


def test_cluster_harsher_than_independent_under_adjacency() -> None:
    """At equal mean defect rate, cluster + adjacent_only repair fails more
    often than independent + adjacent_only repair.

    This is the reviewer M9 claim quantified: spatially correlated defects
    are harder to repair with adjacency constraints because adjacent spares
    are also more likely to be already-defective.
    """
    g = LaneGrid(n_data_x=8, n_data_y=8, n_spare_y=2)
    p_def = 0.03   # moderate defect rate
    p_indep, _ = survival_probability(
        g, "independent", p_def,
        repair_fn=repair_adjacent_only, n_trials=600,
    )
    p_cluster, _ = survival_probability(
        g, "cluster", p_def,
        repair_fn=repair_adjacent_only, n_trials=600,
        mu_cluster=3.0,
    )
    # Cluster should have a strictly lower survival probability.
    assert p_cluster < p_indep


def test_survival_probability_in_unit_interval() -> None:
    g = LaneGrid(n_data_x=4, n_data_y=4, n_spare_y=1)
    p_hat, se = survival_probability(
        g, "independent", 0.05,
        repair_fn=repair_global_pool, n_trials=200,
    )
    assert 0.0 <= p_hat <= 1.0
    assert se >= 0.0
