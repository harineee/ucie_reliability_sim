"""
Figure E (bonus) - Thermal-drift retry rate over a recalibration cycle.

Demonstrates the failure mode discussed in Section III.C of the survey:
without runtime recalibration, the link's effective BER grows as the
junction temperature drifts above the trained operating point, and the
retry rate climbs accordingly.  We compare three configurations:

    1. Cold-start equalisation only (no recalibration), 5 s window.
    2. UCIe 3.0-style recalibration every 1 s.
    3. Aggressive recalibration every 100 ms.

The figure makes the case for the runtime-recalibration feature added in
UCIe 3.0 by showing the retry-rate envelope each policy produces.

Output: results/figures/fig_e_thermal_drift.{png,pdf}
        results/tables/fig_e_thermal_drift.csv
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

from src.channel import ThermalDriftChannel
from src.analytical import retry_probability
from src.plotting import apply_style, save_fig, IEEE_COL_WIDTH_IN


def trace_thermal(ber0: float,
                  alpha: float,
                  dT_rate: float,
                  t_recal: float,
                  t_window: float,
                  L_flit_bits: int,
                  n_samples: int = 2000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ch = ThermalDriftChannel(ber0=ber0, alpha_per_K=alpha,
                              dT_rate_K_per_s=dT_rate, t_recal_s=t_recal)
    times = np.linspace(0, t_window, n_samples)
    bers = np.array([ch._ber_at(t) for t in times])
    p_retry = retry_probability(L_flit_bits, bers)
    return times, bers, p_retry


def run() -> None:
    apply_style()

    L_flit_bits = 2048
    ber0 = 1e-12
    alpha = 0.20            # BER multiplier per K above trained point
    dT_rate = 3.0           # K/s, modest thermal drift
    t_window = 5.0          # s

    cases = [
        ("No recal (5 s)",      1e9,    "#d62728", "--"),
        ("Recal @ 1 s (UCIe 3.0)", 1.0, "#1f77b4", "-"),
        ("Recal @ 100 ms",      0.1,    "#2ca02c", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(IEEE_COL_WIDTH_IN, 4.0),
                                    sharex=True)

    table_path = os.path.join(ROOT, "results", "tables", "fig_e_thermal_drift.csv")
    os.makedirs(os.path.dirname(table_path), exist_ok=True)
    with open(table_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "t_s", "ber", "p_retry"])

        for label, t_recal, color, linestyle in cases:
            times, bers, p_retry = trace_thermal(ber0, alpha, dT_rate, t_recal,
                                                  t_window, L_flit_bits)
            ax1.semilogy(times, bers, color=color, linestyle=linestyle, label=label)
            ax2.semilogy(times, np.maximum(p_retry, 1e-20),
                         color=color, linestyle=linestyle, label=label)
            for ti, bi, pi in zip(times, bers, p_retry):
                w.writerow([label, ti, bi, pi])

    print(f"wrote {table_path}")

    ax1.set_ylabel("Effective BER")
    ax1.legend(loc="upper right", fontsize=6.5, framealpha=0.9)
    ax1.set_title("Thermal drift with runtime recalibration")

    ax2.set_ylabel("Per-flit retry prob.")
    ax2.set_xlabel("Time since cold-start training (s)")
    ax2.set_xlim(0, t_window)

    fig_path = os.path.join(ROOT, "results", "figures", "fig_e_thermal_drift")
    png, pdf = save_fig(fig, fig_path)
    print(f"wrote {png} and {pdf}")


if __name__ == "__main__":
    run()
