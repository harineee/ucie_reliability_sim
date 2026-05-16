"""
Figure C - Lane-repair link-survival probability vs spare-lane count.

For three representative per-lane defect probabilities (1e-4, 1e-3, 1e-2)
and a 64-data-lane UCIe module we plot:

    - the closed-form binomial survival probability
        P(survive) = sum_{k=0}^{N_spare} C(N+S, k) p^k (1-p)^(N+S-k)
    - the Monte Carlo estimate over 200 000 trials with 95% CIs.

The figure shows that even a handful of spare lanes (4-8) drives the
survival probability above 1 - 1e-6 across the plausible defect range,
which is the architectural justification for UCIe's spare-lane
provisioning and for the aggressive over-provisioning made economical by
hybrid-bond pitch in UCIe-3D.

Output: results/figures/fig_c_lane_repair.{png,pdf}
        results/tables/fig_c_lane_repair.csv
"""

from __future__ import annotations
import os
import csv
import sys
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT)

import matplotlib.pyplot as plt

from src.lane_repair import link_survival_prob, mc_link_survival
from src.plotting import apply_style, save_fig, IEEE_COL_WIDTH_IN


def run() -> None:
    apply_style()

    N_data = 64
    spare_counts = list(range(0, 12 + 1))
    p_defects = [1e-4, 1e-3, 1e-2]
    trials = 200_000

    rng = np.random.default_rng(7)
    rows = []
    for p in p_defects:
        for s in spare_counts:
            analytical = link_survival_prob(N_data, s, p)
            mc_est, halfwidth = mc_link_survival(N_data, s, p, trials, rng)
            rows.append({
                "p_defect": p, "N_spare": s,
                "analytical": analytical,
                "mc_estimate": mc_est,
                "mc_halfwidth": halfwidth,
            })

    table_path = os.path.join(ROOT, "results", "tables", "fig_c_lane_repair.csv")
    os.makedirs(os.path.dirname(table_path), exist_ok=True)
    with open(table_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p_defect", "N_spare", "analytical_survival",
                    "mc_survival", "mc_ci95_halfwidth"])
        for r in rows:
            w.writerow([r["p_defect"], r["N_spare"], r["analytical"],
                        r["mc_estimate"], r["mc_halfwidth"]])
    print(f"wrote {table_path}")

    # ---- plot ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(IEEE_COL_WIDTH_IN, 2.7))
    colors = ["#1f77b4", "#ff7f0e", "#d62728"]
    markers = ["o", "s", "^"]

    for idx, p in enumerate(p_defects):
        analytical = np.array([link_survival_prob(N_data, s, p) for s in spare_counts])
        mc = np.array([r["mc_estimate"] for r in rows if r["p_defect"] == p])
        ci = np.array([r["mc_halfwidth"] for r in rows if r["p_defect"] == p])

        # 1 - survival lets us show the log-scale tail
        unrel_an = 1.0 - analytical
        unrel_mc = 1.0 - mc

        ax.semilogy(spare_counts, np.maximum(unrel_an, 1e-12),
                    "-", color=colors[idx], label=fr"$p_{{\rm def}}={p:g}$, analytical")
        ax.semilogy(spare_counts, np.maximum(unrel_mc, 1e-12),
                    markers[idx], color=colors[idx],
                    label=fr"$p_{{\rm def}}={p:g}$, MC",
                    markersize=4)

    ax.axhline(1e-6, color="gray", lw=0.6, ls=":")
    ax.text(spare_counts[-1], 1.2e-6, r"$10^{-6}$ RAS target",
            ha="right", va="bottom", fontsize=6, color="gray")

    ax.set_xlabel("Number of spare lanes $N_{\\mathrm{spare}}$")
    ax.set_ylabel(r"Link unreliability $1 - P(\mathrm{survive})$")
    ax.set_ylim(1e-12, 1.0)
    ax.set_xlim(spare_counts[0], spare_counts[-1])
    ax.legend(loc="lower left", framealpha=0.9, ncol=1, fontsize=6.5)
    ax.set_title(f"Lane-repair survival, $N_{{\\mathrm{{data}}}}={N_data}$")

    fig_path = os.path.join(ROOT, "results", "figures", "fig_c_lane_repair")
    png, pdf = save_fig(fig, fig_path)
    print(f"wrote {png} and {pdf}")


if __name__ == "__main__":
    run()
