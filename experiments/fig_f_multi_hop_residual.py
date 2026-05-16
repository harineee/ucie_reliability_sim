"""
Figure F -- Multi-hop end-to-end residual error in chiplet topologies.

A growing class of chiplet products forwards CXL.mem traffic across two,
three, or four UCIe links in series.  This figure quantifies how the
per-flit residual error accumulates with hop count, and how much an
end-to-end (E2E) CRC layer attenuates it.

The figure has two panels:

* Left: residual error vs hop count, three curves
    -- no E2E CRC (per-hop CRC only)
    -- with 16-bit E2E CRC
    -- with 32-bit E2E CRC

* Right: residual error vs E2E CRC width, at fixed 3-hop topology.
  Shows the diminishing marginal return as the E2E CRC width grows.

Output: results/figures/fig_f_multi_hop_residual.{png,pdf}
        results/tables/fig_f_multi_hop_residual.csv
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

from src.multi_hop import sweep_hop_count, sweep_e2e_width
from src.plotting import apply_style, save_fig, IEEE_COL_WIDTH_IN


def run() -> None:
    apply_style()

    # ---- Panel data ---------------------------------------------------------
    hop_sweep = sweep_hop_count(
        max_hops=6, ber=1e-12, w_per_hop=32,
        w_e2e_options=(0, 16, 32, 48),
    )
    width_sweep = sweep_e2e_width(
        n_hops=3, ber=1e-12, w_per_hop=32,
        e2e_widths=(0, 8, 16, 24, 32, 40, 48, 56, 64),
    )

    # ---- CSV emission -------------------------------------------------------
    out_csv = os.path.join(
        ROOT, "results", "tables", "fig_f_multi_hop_residual.csv"
    )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "panel", "x_name", "x_value", "series", "y_value",
        ])
        for x in hop_sweep["hop_counts"]:
            for key in ("residual_no_e2e", "residual_w_e2e_16b",
                        "residual_w_e2e_32b", "residual_w_e2e_48b"):
                idx = int(x) - 1
                w.writerow([
                    "left", "hop_count", x, key, hop_sweep[key][idx],
                ])
        for i, x in enumerate(width_sweep["w_e2e_bits"]):
            w.writerow([
                "right", "w_e2e_bits", x, "residual_3hop",
                width_sweep["residual"][i],
            ])
    print(f"wrote {out_csv}")

    # ---- Plot ---------------------------------------------------------------
    fig, axes = plt.subplots(
        1, 2, figsize=(2 * IEEE_COL_WIDTH_IN, 0.55 * IEEE_COL_WIDTH_IN),
    )

    ax = axes[0]
    series = [
        ("residual_no_e2e", "no E2E CRC", "C3", "o-"),
        ("residual_w_e2e_16b", "16-bit E2E CRC", "C1", "s--"),
        ("residual_w_e2e_32b", "32-bit E2E CRC", "C0", "^-"),
        ("residual_w_e2e_48b", "48-bit E2E CRC", "C2", "d:"),
    ]
    for key, label, color, style in series:
        ax.semilogy(hop_sweep["hop_counts"], hop_sweep[key],
                    style, color=color, label=label, markersize=4)
    ax.axhline(1e-15, color="gray", linestyle=":", alpha=0.5,
               label="$10^{-15}$ protocol target")
    ax.set_xlabel("Hop count $N$ (UCIe links in series)")
    ax.set_ylabel("End-to-end residual error $P_{e2e}$")
    ax.set_title("(a) Residual vs hop count, BER=$10^{-12}$, $w_{\\rm hop}$=32 b")
    ax.set_ylim(1e-30, 1e-14)
    ax.legend(fontsize=7, loc="center right")
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    # Right panel: only entries with w_e2e > 0 are meaningful as "with CRC"
    ws = width_sweep["w_e2e_bits"]
    rs = width_sweep["residual"]
    ax.semilogy(ws, rs, "o-", color="C0", markersize=4)
    # Mark the no-CRC baseline as horizontal line
    no_crc = rs[0]
    ax.axhline(no_crc, color="C3", linestyle="--", alpha=0.6,
               label="No E2E CRC baseline")
    ax.axhline(1e-15, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("End-to-end CRC width $w_{\\rm e2e}$ (bits)")
    ax.set_ylabel("3-hop residual error $P_{e2e}$")
    ax.set_title("(b) Marginal return of widening the E2E CRC")
    ax.legend(fontsize=7)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    save_fig(fig, os.path.join(ROOT, "results", "figures", "fig_f_multi_hop_residual"))


if __name__ == "__main__":
    run()
