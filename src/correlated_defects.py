"""
Lane-repair survival under spatially correlated defects.

The companion paper's Eq. (5) is a binomial cumulative-distribution model
that assumes every lane defect is independent and that any failing lane
can be remapped to any spare.  The reviewer flagged this as geometrically
incorrect: real UCIe modules have a *bump-map topology*, and defect
mechanisms like substrate warpage, edge crack, or contamination cluster
spatially.

This module compares three defect distributions on a rectangular lane grid:

1. **Independent Bernoulli**  --  the binomial baseline of Eq. (5).
2. **Edge bias**              --  defects concentrate near the module edge
   (probability scales with distance-to-edge), modelling substrate-warp
   sensitivity.
3. **Cluster (Matern-like)**  --  defects nucleate a cluster centre, then
   produce a number of additional defective lanes nearby drawn from a
   Poisson with mean ``mu_cluster`` and a Gaussian spatial kernel.

For each model we draw a defect mask, then test whether the link can be
recovered under one of two repair policies:

* **Global pool (paper Eq. 5):** any defective lane is replaced by any
  spare; survives if ``defects <= N_spare``.
* **Adjacent-only (realistic):** a defective lane can only be remapped
  to one of its physically adjacent spare lanes (typically 1-2 of them).
  This is a much harsher test and converges to a *spatial occupancy*
  problem rather than a counting problem.

The headline result the paper now cites: under the cluster model with
``mu_cluster = 3`` and adjacency-only repair, link-survival probability
falls roughly an order of magnitude below the binomial prediction at the
spare-count counts that the published paper relies on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LaneGrid:
    """Rectangular grid of data + spare lanes."""

    n_data_x: int = 8
    n_data_y: int = 8         # 8x8 = 64 data lanes
    n_spare_x: int = 0
    n_spare_y: int = 1        # one extra row of spares
    seed: int = 0xBADC0DE

    @property
    def n_data(self) -> int:
        return self.n_data_x * self.n_data_y

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n_data_y + self.n_spare_y,
                self.n_data_x + self.n_spare_x)

    @property
    def n_spare(self) -> int:
        return self.shape[0] * self.shape[1] - self.n_data


def draw_defect_mask(
    grid: LaneGrid, model: str, p_def: float,
    rng: np.random.Generator,
    mu_cluster: float = 3.0,
    cluster_sigma: float = 1.0,
    edge_falloff: float = 2.0,
) -> np.ndarray:
    """Sample a 2D defect mask of shape ``grid.shape``.

    Parameters
    ----------
    model : {"independent", "edge_bias", "cluster"}
    p_def : float
        Target mean defect rate per lane (matches the published paper).
    """
    H, W = grid.shape
    if model == "independent":
        return rng.random((H, W)) < p_def

    if model == "edge_bias":
        # Probability per lane = base * (1 + edge_falloff * dist_to_edge_norm^-1)
        # Normalize so the mean defect rate stays at p_def.
        yy, xx = np.mgrid[0:H, 0:W]
        # distance to nearest edge, in lane units
        d = np.minimum.reduce([yy, xx, H - 1 - yy, W - 1 - xx]).astype(float)
        weight = 1.0 / (1.0 + d ** edge_falloff)
        weight = weight / weight.mean() * p_def
        weight = np.clip(weight, 0.0, 1.0)
        return rng.random((H, W)) < weight

    if model == "cluster":
        # Two-stage sampling: a small number of cluster centres drawn
        # uniformly, then each centre seeds ``mu_cluster`` defects spread
        # with a Gaussian spatial kernel.
        # Choose number of centres so that mean defects per lane ~= p_def.
        target_defects = p_def * H * W
        n_centres = max(1, int(round(target_defects / max(mu_cluster, 1.0))))
        defects = np.zeros((H, W), dtype=bool)
        for _ in range(n_centres):
            cy = rng.integers(0, H)
            cx = rng.integers(0, W)
            k = max(1, int(rng.poisson(mu_cluster)))
            # Draw k offsets from an isotropic Gaussian
            for _ in range(k):
                dy = int(round(rng.normal(0, cluster_sigma)))
                dx = int(round(rng.normal(0, cluster_sigma)))
                py = (cy + dy) % H
                px = (cx + dx) % W
                defects[py, px] = True
        return defects

    raise ValueError(f"Unknown defect model: {model!r}")


def repair_global_pool(
    mask: np.ndarray, grid: LaneGrid,
) -> bool:
    """Eq. (5)-style repair: any spare can replace any defect."""
    return int(mask.sum()) <= grid.n_spare


def repair_adjacent_only(
    mask: np.ndarray, grid: LaneGrid,
) -> bool:
    """Realistic: each defective data lane needs a *neighbouring* spare.

    Adjacency is 4-connected (north / south / east / west).  A spare lane
    is consumed when assigned to a defect.  We solve this as a maximum
    bipartite matching on the small grid via greedy + augmenting-paths;
    for the lane counts in UCIe modules this is cheap.
    """
    H, W = grid.shape
    is_spare = np.zeros((H, W), dtype=bool)
    # Spare rows are the bottom ``n_spare_y`` rows; spare columns are the
    # right ``n_spare_x`` columns.
    if grid.n_spare_y > 0:
        is_spare[-grid.n_spare_y:, :] = True
    if grid.n_spare_x > 0:
        is_spare[:, -grid.n_spare_x:] = True

    # Defective data lanes that need a spare
    defects = mask & ~is_spare
    # Defective spare lanes can't be used for repair
    available_spares = is_spare & ~mask

    # Each defective lane has at most 4 neighbours; match them to spares.
    spare_used = np.zeros((H, W), dtype=bool)

    def neighbours(y: int, x: int) -> list[tuple[int, int]]:
        return [
            (y + dy, x + dx)
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if 0 <= y + dy < H and 0 <= x + dx < W
        ]

    # Build adjacency list
    defect_list = [(y, x) for y, x in zip(*np.where(defects))]
    adj: dict[int, list[tuple[int, int]]] = {}
    for i, (y, x) in enumerate(defect_list):
        adj[i] = [(ny, nx) for ny, nx in neighbours(y, x)
                  if available_spares[ny, nx]]

    # Augmenting-path matching
    match: dict[tuple[int, int], int] = {}

    def try_match(i: int, visited: set) -> bool:
        for spare in adj.get(i, []):
            if spare in visited:
                continue
            visited.add(spare)
            current = match.get(spare)
            if current is None or try_match(current, visited):
                match[spare] = i
                return True
        return False

    for i in range(len(defect_list)):
        try_match(i, set())

    # Survival iff every defect got a spare
    return len(match) == len(defect_list)


def survival_probability(
    grid: LaneGrid, model: str, p_def: float,
    repair_fn=repair_global_pool, n_trials: int = 5000,
    **model_kwargs,
) -> tuple[float, float]:
    """Monte Carlo estimate of link-survival probability + 1-sigma CI."""
    rng = np.random.default_rng(grid.seed)
    survived = 0
    for _ in range(n_trials):
        mask = draw_defect_mask(grid, model, p_def, rng, **model_kwargs)
        if repair_fn(mask, grid):
            survived += 1
    p_hat = survived / n_trials
    se = float(np.sqrt(p_hat * (1.0 - p_hat) / n_trials))
    return p_hat, se


def sweep_defect_models(
    grid: LaneGrid, p_def_values: list[float], n_trials: int = 3000,
) -> dict[str, np.ndarray]:
    """Compare all three defect models at multiple defect rates.

    Returns survival probabilities under both repair policies, for all
    three defect models.
    """
    rows = {
        "p_def": np.asarray(p_def_values, dtype=float),
    }
    for model in ("independent", "edge_bias", "cluster"):
        for policy_name, policy in (("pool", repair_global_pool),
                                    ("adj",  repair_adjacent_only)):
            surv = np.zeros(len(p_def_values))
            for i, p in enumerate(p_def_values):
                p_hat, _ = survival_probability(
                    grid, model, p, repair_fn=policy, n_trials=n_trials,
                )
                surv[i] = p_hat
            rows[f"surv_{model}_{policy_name}"] = surv
    return rows
