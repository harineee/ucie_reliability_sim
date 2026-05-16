"""
Figure H -- Spatially correlated lane defects vs the binomial baseline.

The paper's Eq. (5) assumes independent per-lane defects with a global
spare pool.  Reviewer M9 noted that real UCIe modules:

* Have a 2D bump-map topology with spatial correlation in defect rates,
* Can only remap to *adjacent* spare lanes (not a free pool),

so the binomial CDF is an over-optimistic bound on link survival.  This
figure quantifies the gap.

Panels:

* Left:  survival vs per-lane defect rate, three defect distributions
  (independent, edge-biased, cluster) under the binomial "global pool"
  repair policy.  Shows that the *defect distribution* matters even at
  fixed mean rate.

* Right: survival vs per-lane defect rate, all three distributions under
  the realistic "adjacent-only" repair policy.  Cluster + adjacency is
  ~10x harsher than the binomial baseline at the spare-count counts the
  paper relies on.

Output: results/figures/fig_h_correlated_defects.{png,pdf}
        results/tables/fig_h_correlated_defects.csv
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT)

from src.correlated_defects import (
    LaneGrid, survival_probability,
    repair_global_pool, repair_adjacent_only,
)
from src.plotting import apply_style, save_fig, IEEE_COL_WIDTH_IN


def run() -> None:
    apply_style()

    # 64-data-lane module with 2 rows of spares = 16 spares
    grid = LaneGrid(n_data_x=8, n_data_y=8, n_spare_y=2)

    # Sweep defect rates
    p_def_vals = np.logspace(-3, -1, 9)  # 1e-3 to 1e-1
    models = ["independent", "edge_bias", "cluster"]
    policies = [
        ("pool", repair_global_pool, "global pool"),
        ("adj", repair_adjacent_only, "adjacent only"),
    ]

    survivals: dict[tuple[str, str], np.ndarray] = {}
    for model in models:
        for pol_key, pol_fn, _ in policies:
            print(f"  sweeping {model} + {pol_key}...")
            s = np.zeros(len(p_def_vals))
            for i, p in enumerate(p_def_vals):
                p_hat, _ = survival_probability(
                    grid, model, float(p), repair_fn=pol_fn,
                    n_trials=2000,
                )
                s[i] = p_hat
            survivals[(model, pol_key)] = s

    # CSV
    out_csv = os.path.join(
        ROOT, "results", "tables", "fig_h_correlated_defects.csv"
    )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["p_def", "model", "policy", "survival"])
        for i, p in enumerate(p_def_vals):
            for model in models:
                for pol_key, _, _ in policies:
                    w.writerow([float(p), model, pol_key,
                                survivals[(model, pol_key)][i]])
    print(f"wrote {out_csv}")

    # Plot
    fig, axes = plt.subplots(
        1, 2, figsize=(2 * IEEE_COL_WIDTH_IN, 0.55 * IEEE_COL_WIDTH_IN),
    )

    colors = {"independent": "C0", "edge_bias": "C1", "cluster": "C3"}
    styles = {"independent": "o-", "edge_bias": "s--", "cluster": "^-"}
    labels = {
        "independent": "Independent (Eq.~5 baseline)",
        "edge_bias": "Edge-biased",
        "cluster": "Cluster ($\\mu$=3)",
    }

    for ax, (pol_key, _, pol_label) in zip(axes, policies):
        for model in models:
            unrel = 1.0 - survivals[(model, pol_key)]
            unrel = np.clip(unrel, 1e-4, None)
            ax.loglog(p_def_vals, unrel,
                      styles[model], color=colors[model],
                      label=labels[model], markersize=4)
        ax.set_xlabel("Per-lane defect rate $p_{\\rm def}$")
        ax.set_ylabel("$1 - P(\\mathrm{link\\ survives})$")
        ax.set_title(f"({'ab'[axes.tolist().index(ax)]}) Repair policy: "
                     f"{pol_label}")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_ylim(1e-4, 1.5)

    fig.tight_layout()
    save_fig(fig, os.path.join(ROOT, "results", "figures", "fig_h_correlated_defects"))


if __name__ == "__main__":
    run()
