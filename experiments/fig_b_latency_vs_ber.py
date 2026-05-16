"""
Figure B - Mean per-flit latency vs raw BER, with and without FEC.

Two curves:

    - UCIe CRC + retry only (no FEC).  Latency per flit is one flit period
      plus an expected number of retry round-trips.
    - UCIe CRC + retry + an RS-style FEC overlay similar to PCIe 6.0
      (interleave=3, t=1, decode latency 2 ns).  Latency per flit pays the
      FEC decode cost on every flit but enjoys a vastly reduced retry rate.

Argument: FEC adds a fixed latency tax even on error-free flits, while
retry adds latency only when errors occur.  Therefore CRC+retry is the
better operating point at low BER (the UCIe target regime), but FEC
becomes attractive once the retry rate is high enough to outweigh the
fixed FEC tax.

The crossover BER predicted by the curves is annotated on the figure.

Output: results/figures/fig_b_latency_vs_ber.{png,pdf}
        results/tables/fig_b_latency_vs_ber.csv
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

from src.channel import UniformChannel
from src.retry import SimConfig, simulate
from src.analytical import retry_probability
from src.plotting import apply_style, save_fig, IEEE_TWO_COL_WIDTH_IN


def run() -> None:
    apply_style()

    L_flit_bits = 2048
    bers = np.logspace(-13, -3, 21)
    n_flits = 100_000

    flit_period_ns = 4.0
    rt_latency_ns = 4.0
    fec_decode_ns = 2.0

    base = dict(
        n_flits=n_flits,
        L_flit_bits=L_flit_bits,
        w_crc=128,
        flit_period_ns=flit_period_ns,
        rt_latency_ns=rt_latency_ns,
        fec_decode_latency_ns=fec_decode_ns,
        retrain_latency_ns=1000.0,
        max_retries_before_retrain=5,
    )

    lat_no_fec = np.zeros_like(bers)
    lat_with_fec = np.zeros_like(bers)
    retry_no_fec = np.zeros_like(bers)
    retry_with_fec = np.zeros_like(bers)

    for i, ber in enumerate(bers):
        cfg_no = SimConfig(**{**base, "fec_enabled": False, "seed": 1000 + i})
        cfg_yes = SimConfig(**{**base, "fec_enabled": True, "seed": 2000 + i})

        r1 = simulate(UniformChannel(ber), cfg_no)
        r2 = simulate(UniformChannel(ber), cfg_yes)

        lat_no_fec[i] = r1.mean_latency_per_flit_ns
        lat_with_fec[i] = r2.mean_latency_per_flit_ns
        retry_no_fec[i] = r1.retry_rate
        retry_with_fec[i] = r2.retry_rate

    # ---- analytical latency models ----------------------------------------
    # No FEC: lat = flit_period + p_retry * (rt + flit_period)
    p_retry_an = retry_probability(L_flit_bits, bers)
    lat_no_fec_an = flit_period_ns + p_retry_an * (rt_latency_ns + flit_period_ns)
    # With FEC: lat ~ flit_period + fec_decode + p_residual * (rt + flit_period + fec_decode)
    # Approximate p_residual as very small for the analytical curve.
    lat_with_fec_an = flit_period_ns + fec_decode_ns

    # ---- find crossover BER -----------------------------------------------
    crossover_ber = None
    sign = np.sign(lat_no_fec - lat_with_fec)
    for i in range(len(bers) - 1):
        if sign[i] != sign[i + 1] and sign[i] != 0:
            log_b = np.log10(bers)
            x0, x1 = log_b[i], log_b[i + 1]
            y0 = lat_no_fec[i] - lat_with_fec[i]
            y1 = lat_no_fec[i + 1] - lat_with_fec[i + 1]
            log_cross = x0 - y0 * (x1 - x0) / (y1 - y0)
            crossover_ber = 10 ** log_cross
            break

    # ---- save CSV ---------------------------------------------------------
    table_path = os.path.join(ROOT, "results", "tables", "fig_b_latency_vs_ber.csv")
    os.makedirs(os.path.dirname(table_path), exist_ok=True)
    with open(table_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ber", "lat_no_fec_ns", "lat_with_fec_ns",
                    "retry_no_fec", "retry_with_fec",
                    "lat_no_fec_analytical_ns", "lat_with_fec_analytical_ns"])
        for i, ber in enumerate(bers):
            w.writerow([ber, lat_no_fec[i], lat_with_fec[i],
                        retry_no_fec[i], retry_with_fec[i],
                        lat_no_fec_an[i], lat_with_fec_an])
    print(f"wrote {table_path}")
    if crossover_ber is not None:
        print(f"  estimated crossover BER ~ {crossover_ber:.2e}")

    # ---- plot -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(IEEE_TWO_COL_WIDTH_IN * 0.55, 3.0))
    ax.loglog(bers, lat_no_fec_an, "-", color="#1f77b4", linewidth=1.5,
              label="CRC+retry, analytical")
    ax.loglog(bers, lat_no_fec, "o", color="#1f77b4", markersize=4,
              markerfacecolor="white", markeredgewidth=1.2,
              label="CRC+retry, MC")
    ax.axhline(flit_period_ns + fec_decode_ns, color="#d62728", linewidth=1.5,
               label=f"CRC+retry+FEC, analytical = {flit_period_ns + fec_decode_ns:g} ns")
    ax.loglog(bers, lat_with_fec, "s", color="#d62728", markersize=4,
              markerfacecolor="white", markeredgewidth=1.2,
              label="CRC+retry+FEC, MC")

    # UCIe operating points
    for ber_op, label in [(1e-12, "UCIe 3.0\n64 GT/s"),
                          (1e-9, "burst regime")]:
        if bers[0] <= ber_op <= bers[-1]:
            ax.axvline(ber_op, color="gray", lw=0.5, ls=":")
            ax.text(ber_op * 0.85, ax.get_ylim()[1] * 0.7, label, rotation=90,
                    fontsize=6.5, color="dimgray", ha="right", va="top")

    if crossover_ber is not None and bers[0] <= crossover_ber <= bers[-1]:
        ax.axvline(crossover_ber, color="green", lw=1.0, ls="--",
                   label=fr"crossover @ BER$\sim${crossover_ber:.1e}")

    ax.set_xlabel("Raw BER (per-bit)")
    ax.set_ylabel("Mean per-flit latency (ns, log scale)")
    ax.set_xlim(bers[0], bers[-1])
    ax.set_ylim(3, 2e3)
    ax.legend(loc="upper center", framealpha=0.95, fontsize=6.5,
              bbox_to_anchor=(0.45, 0.98), ncol=1)
    ax.set_title("Latency overhead: CRC+retry vs CRC+retry+FEC")

    fig_path = os.path.join(ROOT, "results", "figures", "fig_b_latency_vs_ber")
    png, pdf = save_fig(fig, fig_path)
    print(f"wrote {png} and {pdf}")


if __name__ == "__main__":
    run()
