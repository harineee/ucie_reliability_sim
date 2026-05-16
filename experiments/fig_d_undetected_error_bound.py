"""
Figure D - Analytical undetected-error bound vs BER for varied CRC widths.

Implements equation (4) of the survey paper for a 256 B (2048-bit) flit:

    P_ue(BER) <= (1 - (1-BER)^L_flit) * 2^(-w_CRC)

with w_CRC in {16, 32, 48, 64, 96, 128, 160}.  The 16-bit case
corresponds to the UCIe Fmt2 legacy 68 B flit and is the only entry in
the UCIe error-control stack with a non-negligible undetected-error
exposure; the wider CRCs of Fmt3-Fmt5 sit far below any conceivable
system-level target.

This is a purely analytical figure - Monte Carlo at these probabilities
would require >1e30 trials to observe a single event.  The figure is the
authoritative companion to Table II of the survey paper.

Output: results/figures/fig_d_undetected_error_bound.{png,pdf}
        results/tables/fig_d_undetected_error_bound.csv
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

from src.analytical import undetected_error_bound
from src.plotting import apply_style, save_fig, IEEE_COL_WIDTH_IN


def run() -> None:
    apply_style()

    L_flit_bits = 2048
    bers = np.logspace(-15, -6, 91)
    crc_widths = [16, 32, 48, 64, 96, 128, 160]
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(crc_widths)))

    # ---- save CSV --------------------------------------------------------
    table_path = os.path.join(ROOT, "results", "tables", "fig_d_undetected_error_bound.csv")
    os.makedirs(os.path.dirname(table_path), exist_ok=True)
    with open(table_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ber"] + [f"P_ue_w{wc}" for wc in crc_widths])
        for i, ber in enumerate(bers):
            row = [ber] + [undetected_error_bound(L_flit_bits, ber, wc) for wc in crc_widths]
            w.writerow(row)
    print(f"wrote {table_path}")

    # ---- plot ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(IEEE_COL_WIDTH_IN, 2.9))

    for wc, color in zip(crc_widths, colors):
        p_ue = undetected_error_bound(L_flit_bits, bers, wc)
        ax.loglog(bers, p_ue, "-", color=color,
                  label=fr"$w_{{\rm CRC}}={wc}$ b")

    # Reference horizontal lines
    targets = [(1e-15, "Protocol\nresidual target"),
               (1e-30, "Deep RAS\nfloor")]
    for y, txt in targets:
        ax.axhline(y, color="gray", lw=0.5, ls=":")
        ax.text(bers[0], y * 0.3, txt, fontsize=6, color="gray", va="top")

    # Mark UCIe operating points on x-axis
    for ber_op, label in [(1e-27, "UCIe 1.0"),
                          (1e-15, "UCIe 3.0\n48 GT/s"),
                          (1e-12, "UCIe 3.0\n64 GT/s")]:
        if bers[0] <= ber_op <= bers[-1]:
            ax.axvline(ber_op, color="black", lw=0.4, ls=":")
            ax.text(ber_op, 1e2, label, rotation=90, fontsize=5.5,
                    color="black", ha="right", va="top")

    ax.set_xlabel("Raw BER (per-bit)")
    ax.set_ylabel(r"$P_{ue}$ upper bound per flit")
    ax.set_xlim(bers[0], bers[-1])
    ax.set_ylim(1e-80, 1e2)
    ax.legend(loc="lower right", framealpha=0.9, ncol=2, fontsize=6.5)
    ax.set_title(rf"Per-flit undetected-error bound, $L_{{\rm flit}}={L_flit_bits}$ b")

    fig_path = os.path.join(ROOT, "results", "figures", "fig_d_undetected_error_bound")
    png, pdf = save_fig(fig, fig_path)
    print(f"wrote {png} and {pdf}")


if __name__ == "__main__":
    run()
