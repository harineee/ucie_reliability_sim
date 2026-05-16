"""
Figure I -- PCIe 6.0's FEC-then-CRC pipeline, layer by layer.

Visualises how PCIe 6.0 reaches a 1e-15 residual target starting from a
1e-6 first-burst BER.  Four curves on a shared log-y axis vs BER:

  * P(symbol error)           -- the raw symbol-error rate at the AFE
  * P(FEC failure)            -- decoder declares uncorrectable (retry)
  * P(FEC miscorrection)      -- decoder picks a wrong codeword
  * P(silent corruption)      -- miscorrection passes CRC: the residual
                                 the protocol observes

The figure tells the reader, in one frame, what each layer attenuates.
The PCIe 6.0 operating point at BER = 1e-6 is marked; UCIe at 1e-12 is
marked for comparison.  The "silent" curve at PCIe's operating point
(~1e-25) is the right-of-arithmetic answer to "why does the protocol see
a 1e-15 residual" -- the actual residual is many orders below that
target, the missing margin gets spent on coding gain margin.

Output: results/figures/fig_i_fec_pipeline.{png,pdf}
        results/tables/fig_i_fec_pipeline.csv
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

from src.fec_pipeline import RSCode, sweep_ber_pipeline
from src.plotting import apply_style, save_fig, IEEE_COL_WIDTH_IN


def run() -> None:
    apply_style()

    bers = np.logspace(-12, -3, 30)
    rs = RSCode()      # PCIe 6.0 RS(255,252) over GF(2^8), 3-way interleave
    cols = sweep_ber_pipeline(
        bers=list(bers), rs=rs, w_crc_bits=64, L_flit_bits=2048,
    )

    # CSV
    out_csv = os.path.join(
        ROOT, "results", "tables", "fig_i_fec_pipeline.csv"
    )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(cols.keys()))
        for i in range(len(bers)):
            w.writerow([cols[k][i] for k in cols.keys()])
    print(f"wrote {out_csv}")

    # Plot
    fig, ax = plt.subplots(figsize=(IEEE_COL_WIDTH_IN,
                                    0.75 * IEEE_COL_WIDTH_IN))
    ax.loglog(cols["ber"], np.clip(cols["p_sym"], 1e-40, None),
              "-", color="C7", label="P(symbol error)")
    ax.loglog(cols["ber"], np.clip(cols["p_fec_fail"], 1e-40, None),
              "-", color="C1", label="P(FEC failure $\\to$ retry)")
    ax.loglog(cols["ber"], np.clip(cols["p_fec_miscorrect"], 1e-40, None),
              "--", color="C3", label="P(FEC miscorrect, no CRC)")
    ax.loglog(cols["ber"], np.clip(cols["p_silent"], 1e-40, None),
              "-", color="C0", label="P(silent: FEC mc $\\cap$ CRC miss)")

    # Markers
    ax.axvline(1e-6, color="purple", linestyle=":", alpha=0.5)
    ax.text(1e-6 * 1.3, 1e-30, "PCIe 6.0\nBER", fontsize=6,
            color="purple", va="center")
    ax.axvline(1e-12, color="green", linestyle=":", alpha=0.5)
    ax.text(1e-12 * 1.3, 1e-30, "UCIe 3.0\n64 GT/s", fontsize=6,
            color="green", va="center")
    ax.axhline(1e-15, color="gray", linestyle="--", alpha=0.5)
    ax.text(1e-11, 1e-15 * 0.3, "$10^{-15}$ protocol residual target",
            fontsize=6, color="gray")

    ax.set_xlabel("Raw bit-error rate (per-bit)")
    ax.set_ylabel("Probability per flit")
    ax.set_title("PCIe 6.0 FEC-then-CRC pipeline\nRS(255,252) GF($2^8$), 3-way IL, 64-bit CRC")
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_ylim(1e-40, 1.0)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    save_fig(fig, os.path.join(ROOT, "results", "figures", "fig_i_fec_pipeline"))


if __name__ == "__main__":
    run()
