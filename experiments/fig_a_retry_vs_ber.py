"""
Figure A - Retry rate vs raw BER for UCIe CRC+retry.

Sweeps the per-bit error rate of an i.i.d. UniformChannel and a
GilbertElliottChannel (Good 1e-15, Bad 1e-9, 1% time in Bad on average) and
plots:

    - the analytical retry-probability curve  P_retry = 1 - (1 - BER)^L_flit
    - the Monte Carlo retry rate measured by the event-level simulator
      (uniform channel)
    - the Monte Carlo retry rate measured under the bursty Gilbert-Elliott
      channel, plotted against the steady-state mean BER

The figure backs the survey-paper claim that CRC+retry comfortably
absorbs uniform-error channels at UCIe target BERs but that the retry
rate rises sharply once a burst-state BER enters the 1e-9..1e-8 range.

Output: results/figures/fig_a_retry_vs_ber.{png,pdf}
        results/tables/fig_a_retry_vs_ber.csv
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

from src.analytical import retry_probability
from src.channel import UniformChannel, GilbertElliottChannel
from src.retry import SimConfig, simulate
from src.plotting import apply_style, save_fig, IEEE_TWO_COL_WIDTH_IN


def run() -> None:
    apply_style()

    L_flit_bits = 2048
    bers = np.logspace(-15, -5, 21)
    n_flits_uniform = 300_000
    n_flits_burst = 300_000

    cfg_base = SimConfig(
        n_flits=n_flits_uniform,
        L_flit_bits=L_flit_bits,
        w_crc=128,
        flit_period_ns=4.0,
        rt_latency_ns=4.0,
        fec_enabled=False,
        seed=12345,
    )

    # --- analytical baseline -----------------------------------------------
    p_retry_analytical = retry_probability(L_flit_bits, bers)

    # --- Monte Carlo: uniform channel --------------------------------------
    mc_uniform = np.zeros_like(bers)
    n_obs_uniform = np.zeros_like(bers)
    for i, ber in enumerate(bers):
        cfg = SimConfig(**{**cfg_base.__dict__, "seed": cfg_base.seed + i,
                            "n_flits": n_flits_uniform})
        ch = UniformChannel(ber)
        result = simulate(ch, cfg)
        mc_uniform[i] = result.retry_rate
        n_obs_uniform[i] = result.n_retries

    # --- Monte Carlo: Gilbert-Elliott bursty channel -----------------------
    p_bad_target = 0.01
    burst_amplification = 10.0
    mc_burst = np.zeros_like(bers)
    n_obs_burst = np.zeros_like(bers)
    for i, mean_ber in enumerate(bers):
        ber_good = mean_ber / (1 - p_bad_target + burst_amplification * p_bad_target)
        ber_bad = burst_amplification * ber_good
        p_BG = 0.05
        p_GB = p_BG * p_bad_target / (1 - p_bad_target)
        ch = GilbertElliottChannel(ber_good, ber_bad, p_GB, p_BG,
                                    rng=np.random.default_rng(cfg_base.seed + 9000 + i))
        cfg = SimConfig(**{**cfg_base.__dict__, "seed": cfg_base.seed + 1000 + i,
                            "n_flits": n_flits_burst})
        result = simulate(ch, cfg)
        mc_burst[i] = result.retry_rate
        n_obs_burst[i] = result.n_retries

    # --- save CSV ----------------------------------------------------------
    table_path = os.path.join(ROOT, "results", "tables", "fig_a_retry_vs_ber.csv")
    os.makedirs(os.path.dirname(table_path), exist_ok=True)
    with open(table_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ber", "analytical_p_retry", "mc_uniform_retry_rate",
                    "mc_uniform_n_obs", "mc_burst_retry_rate", "mc_burst_n_obs"])
        for i, ber in enumerate(bers):
            w.writerow([ber, p_retry_analytical[i], mc_uniform[i],
                        int(n_obs_uniform[i]), mc_burst[i], int(n_obs_burst[i])])
    print(f"wrote {table_path}")

    # --- plot --------------------------------------------------------------
    # Mask MC points where no events were observed
    mask_u = n_obs_uniform > 0
    mask_b = n_obs_burst > 0

    fig, ax = plt.subplots(figsize=(IEEE_TWO_COL_WIDTH_IN * 0.55, 3.0))
    ax.loglog(bers, p_retry_analytical, "k-",
              label=r"Analytical $1-(1-\mathrm{BER})^{L_{\rm flit}}$",
              linewidth=1.6)
    ax.loglog(bers[mask_u], mc_uniform[mask_u], "o", color="#1f77b4",
              label="MC, uniform channel", markersize=4.5,
              markerfacecolor="white", markeredgewidth=1.2)
    ax.loglog(bers[mask_b], mc_burst[mask_b], "s", color="#d62728",
              label=fr"MC, Gilbert-Elliott (P(B)={p_bad_target:g}, amp=$10\times$)",
              markersize=4.5, markerfacecolor="white", markeredgewidth=1.2)

    # MC floor: 1 event in N_flits is the resolution limit
    mc_floor = 1.0 / n_flits_uniform
    ax.axhline(mc_floor, color="gray", lw=0.5, ls=":")
    ax.text(bers[0] * 1.5, mc_floor * 1.4, "MC resolution floor",
            fontsize=6.5, color="gray", va="bottom")

    # UCIe operating points
    op_labels = [
        (1e-15, "UCIe 3.0\n48 GT/s"),
        (1e-12, "UCIe 3.0\n64 GT/s"),
        (1e-6, "PCIe 6.0\nfirst-burst"),
    ]
    for ber_op, label in op_labels:
        if bers[0] <= ber_op <= bers[-1]:
            ax.axvline(ber_op, color="gray", lw=0.5, ls=":")
            ax.text(ber_op * 0.85, 2e-1, label, rotation=90, fontsize=6.5,
                    color="dimgray", ha="right", va="top")

    ax.set_xlabel("Raw BER (per-bit)")
    ax.set_ylabel("Per-flit retry probability")
    ax.set_xlim(bers[0], bers[-1])
    ax.set_ylim(mc_floor * 0.1, 5e-1)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=7)
    ax.set_title(f"UCIe retry rate vs raw BER, $L_{{\\rm flit}}={L_flit_bits}$ b")

    fig_path = os.path.join(ROOT, "results", "figures", "fig_a_retry_vs_ber")
    png, pdf = save_fig(fig, fig_path)
    print(f"wrote {png} and {pdf}")


if __name__ == "__main__":
    run()
