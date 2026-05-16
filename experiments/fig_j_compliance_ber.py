"""
Figure J -- VTF compliance margin <-> BER mapping, with thermal drift trace.

The published paper's Fig. 7 used a hand-tuned exponential BER drift model
that the reviewer flagged as unconnected to the spec.  This figure derives
the BER trace from the *compliance margin* (the quantity the spec
actually measures) via the NRZ Q-function.

Panels:

* Left: forward map -- BER as a function of compliance margin (dB).  A
  fast-falling curve via the Q-function; ~3 dB of margin buys roughly
  ten orders of magnitude of BER headroom.

* Right: thermal-drift trace showing the same trio of recalibration
  policies as the paper's Fig. 7, but now derived from a margin-domain
  drift (3 K/s warm-up, 0.20 dB/K margin loss) rather than directly
  postulating an exponential BER drift.

Output: results/figures/fig_j_compliance_ber.{png,pdf}
        results/tables/fig_j_compliance_ber.csv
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

from src.ber_to_compliance import (
    ber_from_margin, ThermalProfile, thermal_ber_trace,
)
from src.plotting import apply_style, save_fig, IEEE_COL_WIDTH_IN


def run() -> None:
    apply_style()

    # Forward map data
    margins = np.linspace(0.0, 8.0, 81)
    bers = ber_from_margin(margins, ber_compliance=1e-12)

    # Thermal trace data: three recal intervals
    recal_intervals = [
        (0.0,  "No recal", "C3", "--"),
        (1.0,  "1 s recal (UCIe 3.0)", "C0", "-"),
        (0.1,  "100 ms recal", "C2", "-"),
    ]
    traces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for interval, label, _, _ in recal_intervals:
        prof = ThermalProfile(
            margin_dB_initial=1.5,        # cold-start ~3 orders below target
            drift_dB_per_K=0.30,          # ~0.3 dB compliance loss per K
            dT_dt_K_per_s=2.0,            # 2 K/s warm-up
            duration_s=5.0,
            n_samples=400,
            recal_interval_s=interval if interval > 0 else 1e9,
            ber_compliance=1e-12,
        )
        t, ber = thermal_ber_trace(prof)
        traces[label] = (t, ber)

    # CSV
    out_csv = os.path.join(
        ROOT, "results", "tables", "fig_j_compliance_ber.csv"
    )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["margin_dB", "ber"])
        for m, b in zip(margins, bers):
            w.writerow([float(m), float(b)])
    print(f"wrote {out_csv}")

    # Plot
    fig, axes = plt.subplots(
        1, 2, figsize=(2 * IEEE_COL_WIDTH_IN, 0.55 * IEEE_COL_WIDTH_IN),
    )

    ax = axes[0]
    ax.semilogy(margins, np.clip(bers, 1e-40, None),
                "-", color="C0", linewidth=1.5)
    ax.axhline(1e-12, color="green", linestyle=":", alpha=0.5)
    ax.axhline(1e-15, color="orange", linestyle=":", alpha=0.5)
    ax.text(0.1, 1e-12 * 0.3, "UCIe 3.0 64 GT/s target",
            fontsize=6, color="green")
    ax.text(0.1, 1e-15 * 0.3, "UCIe 3.0 48 GT/s target",
            fontsize=6, color="orange")
    ax.set_xlabel("VTF compliance margin (dB)")
    ax.set_ylabel("BER (NRZ, Q-function map)")
    ax.set_title("(a) Margin $\\to$ BER through $Q(\\cdot)$")
    ax.set_ylim(1e-40, 1.0)
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[1]
    for interval, label, color, style in recal_intervals:
        t, ber = traces[label]
        ax.semilogy(t, np.clip(ber, 1e-40, None),
                    style, color=color, label=label, linewidth=1.5)
    ax.axhline(1e-12, color="gray", linestyle=":", alpha=0.4,
               label="$10^{-12}$ target")
    ax.set_xlabel("Time since cold-start training (s)")
    ax.set_ylabel("Effective BER")
    ax.set_title("(b) Thermal drift, derived from margin domain")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_ylim(1e-18, 1e-3)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    save_fig(fig, os.path.join(ROOT, "results", "figures", "fig_j_compliance_ber"))


if __name__ == "__main__":
    run()
