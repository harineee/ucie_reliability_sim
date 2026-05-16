"""
Figure G -- Replay-buffer occupancy and stall fraction vs depth, under three
channel models.

The published paper sizes the replay buffer with a worst-case product
bound (R_flit * t_rt + margin); this figure shows what the steady-state
occupancy distribution actually looks like.  For the UCIe operating
point it is heavily skewed toward small occupancy, with the worst-case
bound only mattering when the buffer is sized aggressively small.

Panels:

* Left: stall fraction vs depth for three channels (uniform low BER,
  uniform 1e-3 BER, Gilbert-Elliott bursty).  Three curves on log-y.

* Right: P99 occupancy vs depth -- the bound a designer would actually
  hit in a 1-in-100-cycle worst case.

Output: results/figures/fig_g_replay_buffer_occupancy.{png,pdf}
        results/tables/fig_g_replay_buffer_occupancy.csv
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

from src.replay_buffer import (
    BufferConfig, ErrorProcess, sweep_depth_vs_stall,
    simulate_replay_buffer,
)
from src.plotting import apply_style, save_fig, IEEE_COL_WIDTH_IN


def run() -> None:
    apply_style()

    depths = [2, 4, 6, 8, 12, 16, 24, 32]
    channels = [
        ("clean", ErrorProcess(mode="uniform", p_flit=1e-7), "C0",
         "Uniform $p$=$10^{-7}$"),
        ("medium", ErrorProcess(mode="uniform", p_flit=1e-3), "C1",
         "Uniform $p$=$10^{-3}$"),
        ("bursty", ErrorProcess(mode="gilbert_elliott", p_g=1e-7, p_b=0.5,
                                alpha=1e-3, beta=0.3), "C3",
         "Gilbert-Elliott (bursty)"),
    ]

    all_results: dict[str, dict[str, np.ndarray]] = {}
    for name, proc, _color, _label in channels:
        print(f"  sweeping depth for channel '{name}'...")
        all_results[name] = sweep_depth_vs_stall(
            proc, depths=depths, t_rt_cycles=8,
            n_cycles=50_000, seed=0xC0FFEE,
        )

    # ---- CSV emission -------------------------------------------------------
    out_csv = os.path.join(
        ROOT, "results", "tables", "fig_g_replay_buffer_occupancy.csv"
    )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["channel", "depth", "stall_fraction",
                    "throughput_eff", "occ_mean", "occ_p99"])
        for name, _, _, _ in channels:
            r = all_results[name]
            for i, d in enumerate(r["depth"]):
                w.writerow([
                    name, int(d), r["stall_fraction"][i],
                    r["throughput_eff"][i],
                    r["occupancy_mean"][i], r["occupancy_p99"][i],
                ])
    print(f"wrote {out_csv}")

    # ---- Plot ---------------------------------------------------------------
    fig, axes = plt.subplots(
        1, 2, figsize=(2 * IEEE_COL_WIDTH_IN, 0.55 * IEEE_COL_WIDTH_IN),
    )

    # Left: stall fraction
    ax = axes[0]
    for name, _, color, label in channels:
        r = all_results[name]
        ax.semilogy(r["depth"],
                    np.clip(r["stall_fraction"], 1e-6, None),
                    "o-", color=color, label=label, markersize=4)
    ax.set_xlabel("Replay-buffer depth (flits)")
    ax.set_ylabel("Fraction of cycles stalled")
    ax.set_title("(a) Stall fraction vs depth, $t_{rt}$=8 cycles")
    ax.set_ylim(1e-6, 1.5)
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, which="both", alpha=0.3)

    # Right: P99 occupancy
    ax = axes[1]
    for name, _, color, label in channels:
        r = all_results[name]
        ax.plot(r["depth"], r["occupancy_p99"],
                "o-", color=color, label=label, markersize=4)
    # Diagonal: depth = occupancy (the "buffer is full" line)
    ax.plot(depths, depths, "--", color="gray", alpha=0.5, label="$y=x$")
    ax.set_xlabel("Replay-buffer depth (flits)")
    ax.set_ylabel("99th percentile occupancy (flits)")
    ax.set_title("(b) P99 occupancy: where the high-water mark sits")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_fig(fig, os.path.join(ROOT, "results", "figures", "fig_g_replay_buffer_occupancy"))


if __name__ == "__main__":
    run()
