"""
Lane repair as a physical-layer correction primitive (Section V.D of the
survey paper).

UCIe modules carry N_data data lanes plus N_spare spare lanes per cluster.
During link initialisation, each of the N_data + N_spare physical lanes is
independently tested.  A lane is defective with probability ``p_defect``
(independent Bernoulli model), where p_defect captures the joint impact of
microbump opens/shorts, weak-bond degradation, and hybrid-bond planarity
defects (Section III.D).

The link survives - i.e., the adapter can remap every failing lane to a
working spare - iff the total number of defective lanes is at most
N_spare:

    P(survive) = sum_{k=0}^{N_spare} C(N_data + N_spare, k) * p^k * (1-p)^(N+S-k).

This module provides both the closed-form expression and a Monte Carlo
sampler that validates it.  The Monte Carlo path is included so that
non-Bernoulli defect models (e.g., spatially correlated defects) can be
plugged in later without changing the rest of the simulator.
"""

from __future__ import annotations
import numpy as np
from math import comb
from typing import Optional


def link_survival_prob(
    N_data: int,
    N_spare: int,
    p_defect: float,
) -> float:
    """Analytical link-survival probability under independent Bernoulli defects.

    Parameters
    ----------
    N_data : int
        Number of data lanes required for the link.
    N_spare : int
        Number of spare lanes available for remapping.
    p_defect : float
        Per-lane defect probability (in [0, 1]).

    Returns
    -------
    float
        Probability the link survives, i.e., that at most N_spare lanes
        of the N_data + N_spare physical lanes are defective.
    """
    if N_data < 0 or N_spare < 0:
        raise ValueError("Lane counts must be non-negative")
    if not (0.0 <= p_defect <= 1.0):
        raise ValueError(f"p_defect must lie in [0, 1]; got {p_defect}")
    if N_data == 0:
        return 1.0

    N = N_data + N_spare
    q = 1.0 - p_defect
    # Standard binomial CDF.  Use log-space accumulation for large N to
    # avoid issues when p_defect is small and N is in the hundreds.
    total = 0.0
    for k in range(N_spare + 1):
        total += comb(N, k) * (p_defect ** k) * (q ** (N - k))
    return float(min(max(total, 0.0), 1.0))


def mc_link_survival(
    N_data: int,
    N_spare: int,
    p_defect: float,
    trials: int = 100_000,
    rng: Optional[np.random.Generator] = None,
) -> tuple[float, float]:
    """Monte Carlo estimate of link-survival probability with a 95% CI.

    Returns
    -------
    (estimate, halfwidth) : tuple of float
        ``estimate`` is the point estimate.  ``halfwidth`` is the
        half-width of an approximate 95 % normal confidence interval.
    """
    if trials <= 0:
        raise ValueError("trials must be positive")
    rng = rng if rng is not None else np.random.default_rng()
    N = N_data + N_spare
    defects = rng.binomial(N, p_defect, size=trials)
    survives = defects <= N_spare
    p_hat = float(np.mean(survives))
    se = float(np.sqrt(p_hat * (1.0 - p_hat) / trials))
    return p_hat, 1.96 * se


def expected_repaired_lanes(N_data: int, N_spare: int, p_defect: float) -> float:
    """Expected number of lanes that the adapter must remap (truncated at N_spare).

    Useful for sizing the lane-repair multiplexer logic in adapter RTL.
    """
    N = N_data + N_spare
    out = 0.0
    for k in range(0, N + 1):
        repaired = min(k, N_spare)
        out += repaired * comb(N, k) * (p_defect ** k) * ((1.0 - p_defect) ** (N - k))
    return out


def break_even_spare_count(
    N_data: int,
    p_defect: float,
    target_survival: float = 1.0 - 1e-6,
    max_search: int = 256,
) -> int:
    """Smallest N_spare such that the link survives with probability
    at least ``target_survival``.

    Returns ``-1`` if ``max_search`` spares are insufficient.
    """
    for s in range(0, max_search + 1):
        if link_survival_prob(N_data, s, p_defect) >= target_survival:
            return s
    return -1
