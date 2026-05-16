"""
UCIe Reliability Lab — interactive Streamlit dashboard.

Five hands-on "labs", each exposing one of the simulator's analytical or
Monte Carlo modules as sliders and live plots.  Designed to be runnable by
someone with no background in chiplet engineering: every slider has a
plain-English description, the plots update in real time, and the
"physical intuition" panel under each plot translates the numerical
result into a one-sentence engineering takeaway.

Run with::

    streamlit run app.py

Then open http://localhost:8501 in a browser.
"""

from __future__ import annotations

import os
import sys

# Streamlit doesn't always sit at the project root; add the parent dir.
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.flit import UCIE_FLIT_FORMATS
from src.analytical import undetected_error_bound
from src.lane_repair import link_survival_prob
from src.multi_hop import (
    HopParams, MultiHopPath, sweep_hop_count, sweep_e2e_width,
)
from src.replay_buffer import (
    BufferConfig, ErrorProcess, sweep_depth_vs_stall,
)
from src.correlated_defects import (
    LaneGrid, survival_probability,
    repair_global_pool, repair_adjacent_only,
)
from src.fec_pipeline import RSCode, sweep_ber_pipeline, compare_ucie_vs_pcie
from src.ber_to_compliance import (
    ber_from_margin, ThermalProfile, thermal_ber_trace,
)


# =============================================================================
# Page setup + styling
# =============================================================================

st.set_page_config(
    page_title="UCIe Reliability Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .takeaway-box {
        background-color: #f0f4f8;
        padding: 0.8em 1.2em;
        border-left: 4px solid #1f4e79;
        margin-top: 0.5em;
        margin-bottom: 1em;
        font-style: italic;
        color: #000000;
        border-radius: 4px;
    }
    .metric-good {
        color: #2e7d32;
        font-weight: 600;
    }
    .metric-warning {
        color: #ed6c02;
        font-weight: 600;
    }
    .metric-bad {
        color: #d32f2f;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def takeaway(text: str) -> None:
    """Render the plain-English engineering takeaway under a plot."""
    st.markdown(f'<div class="takeaway-box">💡 <b>Takeaway:</b> {text}</div>',
                unsafe_allow_html=True)


def classify_residual(value: float, target: float = 1e-15) -> str:
    """Return a colour class based on how the residual compares to target."""
    if value < target * 1e-3:
        return "metric-good"
    if value < target:
        return "metric-warning"
    return "metric-bad"


# =============================================================================
# Sidebar: lab selector + headline metrics
# =============================================================================

st.sidebar.title("🔬 UCIe Reliability Lab")
st.sidebar.markdown(
    "Companion to the IEEE Access survey *Error Detection and Correction in "
    "UCIe Chiplet Interconnects.* Each lab is one slider away from "
    "reproducing the corresponding paper figure."
)
st.sidebar.divider()

LAB = st.sidebar.radio(
    "Choose a lab:",
    [
        "🏠 Overview",
        "1️⃣ Single-link CRC sizing",
        "2️⃣ Multi-hop residual (CXL.mem)",
        "3️⃣ Replay-buffer dynamics",
        "4️⃣ Lane repair under defects",
        "5️⃣ FEC-vs-CRC trade",
        "6️⃣ Thermal drift",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Paper:** Iyar, Nayak, Jatti (IEEE Access, 2026)\n\n"
    "**Code:** "
    "[github.com/harineee/ucie_reliability_sim](https://github.com/harineee/ucie_reliability_sim)"
)


# =============================================================================
# Lab: Overview
# =============================================================================

if LAB == "🏠 Overview":
    st.title("UCIe Reliability Lab")
    st.markdown(
        """
        Welcome.  This dashboard lets you tune the parameters of a
        UCIe chiplet link interactively and see how the reliability
        budget responds.  Six labs, each one click away in the
        left sidebar:

        1. **Single-link CRC sizing.**  Pick a flit format and a raw
           bit-error rate; see the residual undetected-error rate
           the protocol layer will observe.

        2. **Multi-hop residual.**  Chain 2–6 UCIe hops (e.g.
           compute → retimer → memory-expander) and watch the
           silent-data-corruption risk accumulate.  Add an
           end-to-end CRC and see it collapse.

        3. **Replay-buffer dynamics.**  Run a Monte Carlo of the
           transmit replay buffer under three channel models;
           see when the head-of-line blocking actually matters.

        4. **Lane repair under defects.**  Compare the published
           paper's binomial-CDF model to a more realistic
           clustered-defect model with adjacency-constrained
           repair, on a 2D lane grid.

        5. **FEC-vs-CRC trade.**  See PCIe 6.0's FEC-then-CRC
           pipeline decomposed layer by layer.  Identify the BER
           crossover where FEC becomes worthwhile.

        6. **Thermal drift.**  Drive the link with a margin-domain
           thermal trace (the quantity the spec actually measures)
           and watch BER drift across recalibration intervals.

        ---

        ### Why this exists

        The companion paper is a *survey* — it consolidates the
        existing UCIe error-control literature into a single
        peer-reviewed treatment.  But surveys are often hard to
        absorb without playing with the numbers.  This dashboard
        lets readers (especially newcomers to chiplet design) put
        the paper's headline claims under their own thumbs.

        Every plot you see is generated by the same Python module
        the paper uses to make its figures.  Click into any lab
        and start exploring.
        """
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Modules", 13, help="Python modules under src/")
    with col2:
        st.metric("Figures reproduced", 10,
                  help="Paper figures + 5 dashboard-only labs")
    with col3:
        st.metric("Unit tests", 54, help="All passing")


# =============================================================================
# Lab 1: Single-link CRC sizing
# =============================================================================

elif LAB == "1️⃣ Single-link CRC sizing":
    st.title("Single-link CRC sizing")
    st.markdown(
        "Pick a UCIe flit format and a raw bit-error rate (BER) at the "
        "AFE output.  The dashboard computes the per-flit undetected-error "
        "bound — the probability that a corrupted flit passes the CRC and "
        "is accepted as valid by the protocol layer."
    )

    col_l, col_r = st.columns([1, 2])
    with col_l:
        flit_name = st.selectbox(
            "Flit format",
            list(UCIE_FLIT_FORMATS.keys()),
            index=2,
            format_func=lambda k: f"{k}  (w = {UCIE_FLIT_FORMATS[k].crc_bits_effective} b)",
        )
        flit = UCIE_FLIT_FORMATS[flit_name]
        st.caption(flit.description)
        log_ber = st.slider("log10(raw BER)", -27.0, -3.0, -12.0, 0.5)
        ber = 10 ** log_ber

    with col_r:
        # Plot residual vs BER across a sweep
        log_bers = np.linspace(-27, -3, 60)
        bers = 10 ** log_bers
        residuals = np.array([
            undetected_error_bound(flit.total_bits, b,
                                   flit.crc_bits_effective)
            for b in bers
        ])

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=bers, y=np.clip(residuals, 1e-60, None),
            mode="lines", name="Residual (P_ue)",
            line=dict(color="#1f4e79", width=3),
        ))
        # Mark the chosen operating point
        current_res = undetected_error_bound(flit.total_bits, ber,
                                              flit.crc_bits_effective)
        fig.add_trace(go.Scatter(
            x=[ber], y=[max(current_res, 1e-60)],
            mode="markers",
            marker=dict(size=14, color="#d32f2f", symbol="diamond"),
            name="Operating point",
        ))
        # Reference lines
        for tgt, lbl, color in [
            (1e-12, "UCIe 3.0 64GT/s BER", "green"),
            (1e-15, "Protocol residual target", "gray"),
            (1e-30, "Deep-RAS floor", "blue"),
        ]:
            fig.add_hline(y=tgt, line_dash="dot", line_color=color,
                          annotation_text=lbl,
                          annotation_position="bottom right")
        fig.update_xaxes(type="log", title="Raw BER")
        fig.update_yaxes(type="log", title="Undetected-error rate per flit")
        fig.update_layout(
            height=450, hovermode="closest",
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flit length", f"{flit.total_bits} b")
    c2.metric("CRC width", f"{flit.crc_bits_effective} b")
    c3.metric("Raw BER", f"{ber:.2e}")
    cls = classify_residual(current_res)
    c4.markdown(f"**Residual P_ue**<br><span class='{cls}'>"
                f"{current_res:.2e}</span>",
                unsafe_allow_html=True)

    if current_res < 1e-30:
        msg = ("At this CRC width and BER, the residual is so far below the "
               "protocol's $10^{-15}$ target that other failure modes "
               "(sideband corruption, latent logic faults) dominate.")
    elif current_res < 1e-15:
        msg = ("The residual sits below the protocol's $10^{-15}$ target "
               "with comfortable margin — this is a healthy operating "
               "point.")
    else:
        msg = ("⚠️ The residual exceeds the protocol's $10^{-15}$ target. "
               "Widen the CRC (pick a different flit format) or tighten "
               "the channel to reduce BER.")
    takeaway(msg)


# =============================================================================
# Lab 2: Multi-hop residual (CXL.mem)
# =============================================================================

elif LAB == "2️⃣ Multi-hop residual (CXL.mem)":
    st.title("Multi-hop residual error")
    st.markdown(
        "Disaggregated CXL.mem traffic crosses **multiple UCIe hops in "
        "series** — for example compute → retimer → memory expander.  "
        "Each hop is protected by its own CRC, but residual errors "
        "accumulate across hops.  This lab shows how badly, and how "
        "much an **end-to-end** (E2E) CRC layer helps."
    )

    col_l, col_r = st.columns([1, 2])
    with col_l:
        max_hops = st.slider("Max hop count to plot", 2, 8, 6)
        log_ber = st.slider("Per-hop raw BER (log10)", -15.0, -6.0,
                            -12.0, 0.5)
        ber = 10 ** log_ber
        w_per_hop = st.select_slider("Per-hop CRC width (bits)",
                                     options=[16, 32, 48, 64], value=32)
        w_e2e_choices = st.multiselect(
            "End-to-end CRC widths to compare",
            options=[0, 8, 16, 24, 32, 48, 64],
            default=[0, 16, 32, 48],
        )

    with col_r:
        sw = sweep_hop_count(
            max_hops=max_hops, ber=ber, w_per_hop=w_per_hop,
            w_e2e_options=tuple(w_e2e_choices),
        )
        fig = go.Figure()
        colors = ["#d32f2f", "#ed6c02", "#1f4e79", "#2e7d32", "#7b1fa2",
                  "#0288d1", "#5d4037"]
        for i, w_e2e in enumerate(w_e2e_choices):
            key = "residual_no_e2e" if w_e2e == 0 \
                else f"residual_w_e2e_{w_e2e}b"
            label = "No E2E CRC" if w_e2e == 0 \
                else f"{w_e2e}-bit E2E CRC"
            fig.add_trace(go.Scatter(
                x=sw["hop_counts"], y=np.clip(sw[key], 1e-60, None),
                mode="lines+markers", name=label,
                line=dict(width=2.5, color=colors[i % len(colors)]),
                marker=dict(size=8),
            ))
        fig.add_hline(y=1e-15, line_dash="dot", line_color="gray",
                      annotation_text="$10^{-15}$ protocol target")
        fig.update_xaxes(title="Hop count $N$ (UCIe links in series)")
        fig.update_yaxes(type="log", title="End-to-end residual error")
        fig.update_layout(height=450,
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # Worked example for the chosen parameters at N=3
    path = MultiHopPath(
        hops=[HopParams(ber=ber, w_crc_bits=w_per_hop) for _ in range(3)],
        w_e2e_crc_bits=32,
    )
    res_no = path.end_to_end_residual_no_e2e_crc()
    res_with = path.end_to_end_residual_with_e2e_crc()
    improvement = res_no / max(res_with, 1e-300)

    c1, c2, c3 = st.columns(3)
    c1.metric("3-hop residual (no E2E)", f"{res_no:.2e}")
    c2.metric("3-hop residual (32b E2E)", f"{res_with:.2e}")
    c3.metric("Improvement factor", f"{improvement:.2e}×")

    takeaway(
        "End-to-end CRC stitching attenuates the multi-hop residual by "
        f"a factor of about **2^w_e2e** (here ~{improvement:.1e}×). "
        "For a CXL.mem fabric that crosses 2–3 hops, even a 32-bit E2E "
        "CRC pushes the SDC probability deep into the noise floor — "
        "this is the quantitative case for end-to-end CRC stitching "
        "in chiplet products."
    )


# =============================================================================
# Lab 3: Replay-buffer dynamics
# =============================================================================

elif LAB == "3️⃣ Replay-buffer dynamics":
    st.title("Replay-buffer occupancy and stalls")
    st.markdown(
        "The paper sizes the replay buffer with the worst-case "
        "bandwidth-latency product $R_{flit}\\!\\cdot\\!t_{rt}$.  This lab "
        "runs a Monte Carlo of the actual buffer dynamics under three "
        "channel models and reports the steady-state stall fraction "
        "and occupancy."
    )

    col_l, col_r = st.columns([1, 2])
    with col_l:
        depth = st.slider("Buffer depth (flits)", 2, 32, 8)
        t_rt = st.slider("Round-trip time (flit-cycles)", 1, 16, 8)
        mode = st.radio("Channel model",
                        ["Uniform", "Gilbert-Elliott (bursty)"],
                        horizontal=False)
        log_p = st.slider("Per-flit error probability (log10)",
                          -7.0, -1.0, -3.0, 0.5)
        n_cycles = st.select_slider(
            "Cycles to simulate",
            options=[5_000, 20_000, 50_000, 100_000],
            value=20_000,
        )

    if mode == "Uniform":
        proc = ErrorProcess(mode="uniform", p_flit=10 ** log_p)
    else:
        proc = ErrorProcess(
            mode="gilbert_elliott",
            p_g=1e-7, p_b=0.3,
            alpha=10 ** log_p, beta=0.3,
        )

    with col_r:
        # Sweep over depths for the plot
        depths = [2, 4, 6, 8, 12, 16, 24, 32]
        sw = sweep_depth_vs_stall(proc, depths=depths,
                                  t_rt_cycles=t_rt,
                                  n_cycles=n_cycles)
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=("Stall fraction",
                                            "P99 occupancy"))
        fig.add_trace(go.Scatter(
            x=sw["depth"], y=np.clip(sw["stall_fraction"], 1e-7, None),
            mode="lines+markers", name="stall",
            line=dict(color="#d32f2f", width=2.5), marker=dict(size=8),
        ), row=1, col=1)
        fig.update_yaxes(type="log", row=1, col=1,
                         title="P(stall)")
        fig.update_xaxes(title="Buffer depth", row=1, col=1)

        fig.add_trace(go.Scatter(
            x=sw["depth"], y=sw["occupancy_p99"],
            mode="lines+markers", name="P99 occ",
            line=dict(color="#1f4e79", width=2.5), marker=dict(size=8),
            showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=sw["depth"], y=sw["depth"],
            mode="lines", line=dict(color="gray", dash="dash"),
            name="y = depth", showlegend=False,
        ), row=1, col=2)
        fig.update_xaxes(title="Buffer depth", row=1, col=2)
        fig.update_yaxes(title="P99 occupancy (flits)", row=1, col=2)
        # Annotate current operating point
        idx = min(range(len(depths)), key=lambda i: abs(depths[i] - depth))
        fig.add_vline(x=depths[idx], line_dash="dot",
                      line_color="green", row=1, col=1)
        fig.add_vline(x=depths[idx], line_dash="dot",
                      line_color="green", row=1, col=2)
        fig.update_layout(height=420,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # Compute the chosen operating point
    cfg = BufferConfig(depth=depth, t_rt_cycles=t_rt,
                       n_cycles=n_cycles, seed=42)
    from src.replay_buffer import simulate_replay_buffer
    res = simulate_replay_buffer(cfg, proc)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Effective throughput",
              f"{res.throughput_eff:.3f} flits/cycle")
    c2.metric("Stall fraction", f"{res.stall_fraction:.2e}")
    c3.metric("P99 occupancy", f"{res.occupancy_p99:.1f}")
    c4.metric("Retries / delivered", f"{res.retry_rate:.2e}")

    if depth >= t_rt:
        msg = (f"At depth ≥ t_rt={t_rt}, the buffer is large enough to hide "
               "the round-trip — stall fraction is negligible.")
    else:
        msg = (f"At depth < t_rt={t_rt}, the transmitter stalls waiting for "
               "ACKs and effective throughput drops below 1.")
    takeaway(msg)


# =============================================================================
# Lab 4: Lane repair under correlated defects
# =============================================================================

elif LAB == "4️⃣ Lane repair under defects":
    st.title("Lane repair under correlated defects")
    st.markdown(
        "The paper's Eq.~(5) assumes per-lane defects are **independent** "
        "and that any spare can replace any failing lane.  This lab "
        "compares that baseline to two more realistic models: spatial "
        "clustering of defects (substrate warpage) and adjacency-only "
        "repair (geometrically constrained spare assignment)."
    )

    col_l, col_r = st.columns([1, 2])
    with col_l:
        model = st.radio("Defect distribution",
                         ["independent", "edge_bias", "cluster"])
        policy = st.radio("Repair policy",
                          ["Global pool (Eq. 5 baseline)",
                           "Adjacent only (realistic)"])
        p_def = st.slider("Per-lane defect rate", 0.0001, 0.10,
                           0.01, step=0.0005, format="%.4f")
        n_spare_y = st.slider("Spare rows", 0, 4, 2)
        n_trials = st.select_slider("Monte Carlo trials",
                                     options=[200, 500, 1000, 2000, 5000],
                                     value=1000)

    grid = LaneGrid(n_data_x=8, n_data_y=8, n_spare_y=n_spare_y)
    repair_fn = (repair_global_pool
                 if policy.startswith("Global")
                 else repair_adjacent_only)

    # Sweep across defect rates
    p_vals = np.logspace(-4, -1, 12)
    sweeps: dict[str, np.ndarray] = {}
    for m in ("independent", "edge_bias", "cluster"):
        arr = np.zeros(len(p_vals))
        for i, p in enumerate(p_vals):
            phat, _ = survival_probability(
                grid, m, float(p), repair_fn=repair_fn, n_trials=500,
            )
            arr[i] = phat
        sweeps[m] = arr

    with col_r:
        fig = go.Figure()
        colors = {"independent": "#1f4e79",
                  "edge_bias": "#ed6c02",
                  "cluster": "#d32f2f"}
        for m in ("independent", "edge_bias", "cluster"):
            fig.add_trace(go.Scatter(
                x=p_vals, y=np.clip(1.0 - sweeps[m], 1e-4, None),
                mode="lines+markers",
                name=m.replace("_", " "),
                line=dict(color=colors[m], width=2.5),
            ))
        fig.add_vline(x=p_def, line_dash="dot", line_color="green")
        fig.update_xaxes(type="log",
                         title="Per-lane defect rate $p_{def}$")
        fig.update_yaxes(type="log",
                         title="1 − P(link survives)")
        fig.update_layout(height=420,
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # Operating-point Monte Carlo
    p_hat, se = survival_probability(grid, model, p_def,
                                      repair_fn=repair_fn,
                                      n_trials=n_trials,
                                      mu_cluster=3.0)
    c1, c2, c3 = st.columns(3)
    c1.metric("Survival probability",
              f"{p_hat:.3f}", delta=f"± {se:.3f} (1σ)")
    c2.metric("Spare lanes",
              f"{grid.n_spare} (over {grid.n_data} data lanes)")
    c3.metric("Selected model + policy",
              f"{model} + {'pool' if policy.startswith('Global') else 'adj'}")

    takeaway(
        "Under the **global-pool** policy (paper's Eq. 5) the defect "
        "*distribution* barely matters — only the count.  Under the "
        "**adjacent-only** policy the picture flips: clustered defects "
        "are much harder to repair because adjacent spares are also "
        "more likely to be defective.  The published Eq. 5 should be "
        "read as an *upper bound* on link-survival probability."
    )


# =============================================================================
# Lab 5: FEC-vs-CRC trade
# =============================================================================

elif LAB == "5️⃣ FEC-vs-CRC trade":
    st.title("FEC + CRC pipeline (PCIe-6.0-style)")
    st.markdown(
        "Visualises PCIe 6.0's FEC-then-CRC pipeline layer by layer, and "
        "compares the side-by-side residual error at the UCIe and PCIe "
        "operating points."
    )

    col_l, col_r = st.columns([1, 2])
    with col_l:
        rs_n = st.select_slider("RS codeword length (symbols)",
                                options=[127, 255, 511], value=255)
        rs_k = st.select_slider("RS message length (symbols)",
                                options=[123, 247, 250, 252, 255],
                                value=252)
        if rs_k >= rs_n:
            rs_k = rs_n - 3       # ensure t >= 1
        interleave = st.slider("Interleave depth", 1, 5, 3)
        w_crc = st.select_slider("CRC width after FEC (bits)",
                                  options=[32, 48, 64, 96], value=64)

    rs = RSCode(m=8, n=rs_n, k=rs_k, interleave=interleave)
    bers = np.logspace(-12, -3, 30)
    cols = sweep_ber_pipeline(list(bers), rs=rs, w_crc_bits=w_crc)

    with col_r:
        fig = go.Figure()
        for key, name, color in [
            ("p_sym", "P(symbol error)", "#5d4037"),
            ("p_fec_fail", "P(FEC fail → retry)", "#ed6c02"),
            ("p_fec_miscorrect", "P(FEC miscorrect, no CRC)", "#d32f2f"),
            ("p_silent", "P(silent: FEC mc ∩ CRC miss)", "#1f4e79"),
        ]:
            fig.add_trace(go.Scatter(
                x=cols["ber"],
                y=np.clip(cols[key], 1e-50, None),
                mode="lines", name=name,
                line=dict(color=color, width=2.5),
            ))
        fig.add_vline(x=1e-6, line_dash="dot", line_color="purple",
                      annotation_text="PCIe 6.0 BER")
        fig.add_vline(x=1e-12, line_dash="dot", line_color="green",
                      annotation_text="UCIe 3.0 BER")
        fig.add_hline(y=1e-15, line_dash="dash", line_color="gray",
                      annotation_text="$10^{-15}$ residual target")
        fig.update_xaxes(type="log", title="Raw BER")
        fig.update_yaxes(type="log",
                         title="Probability per flit",
                         range=[-40, 0])
        fig.update_layout(height=450, hovermode="x unified",
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # Headline comparison
    cmp = compare_ucie_vs_pcie(
        ber_ucie=1e-12, ber_pcie=1e-6,
        w_crc_ucie=64, w_crc_pcie=w_crc, rs=rs,
    )
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("UCIe (CRC only, clean channel)")
        st.metric("Raw BER", f"{cmp['ucie']['ber_input']:.0e}")
        st.metric("Silent corruption", f"{cmp['ucie']['p_silent']:.2e}")
    with c2:
        st.subheader("PCIe 6.0 (FEC + CRC, dirty channel)")
        st.metric("Raw BER", f"{cmp['pcie']['ber_input']:.0e}")
        st.metric("Silent corruption", f"{cmp['pcie']['p_silent']:.2e}")

    takeaway(
        "Both standards land safely below the $10^{-15}$ residual target, "
        "but they get there along opposite paths: UCIe invests in a clean "
        "channel and uses only CRC; PCIe invests in coding gain (FEC) to "
        "tolerate a dirtier channel.  This is the *reliability accounting "
        "identity* the paper highlights — clean channel + modest code ≡ "
        "dirty channel + powerful code, at fixed residual target."
    )


# =============================================================================
# Lab 6: Thermal drift
# =============================================================================

elif LAB == "6️⃣ Thermal drift":
    st.title("Thermal drift and recalibration")
    st.markdown(
        "Drives the link with a **margin-domain** thermal trace — the "
        "compliance margin (in dB) erodes as the package warms, and the "
        "effective BER follows through the Q-function.  This is the "
        "spec-grounded replacement for the paper's earlier hand-tuned "
        "exponential drift model."
    )

    col_l, col_r = st.columns([1, 2])
    with col_l:
        margin0 = st.slider("Initial compliance margin (dB)",
                            0.5, 6.0, 1.5, 0.1)
        drift_dB_per_K = st.slider("Margin loss per Kelvin",
                                    0.05, 1.0, 0.30, 0.05)
        dTdt = st.slider("Warm-up rate (K/s)", 0.5, 10.0, 2.0, 0.5)
        recal_s = st.select_slider("Recalibration interval (s)",
                                    options=[0.01, 0.05, 0.1, 0.5,
                                              1.0, 5.0, 1e9],
                                    value=1.0,
                                    format_func=lambda x:
                                        "Never" if x > 100 else f"{x} s")

    with col_r:
        traces = []
        for interval, name, color in [
            (1e9, "No recal", "#d32f2f"),
            (1.0, "1 s recal (UCIe 3.0)", "#1f4e79"),
            (0.1, "100 ms recal", "#2e7d32"),
            (recal_s, f"Chosen ({recal_s}s)", "#ed6c02"),
        ]:
            prof = ThermalProfile(
                margin_dB_initial=margin0,
                drift_dB_per_K=drift_dB_per_K,
                dT_dt_K_per_s=dTdt,
                duration_s=5.0, n_samples=400,
                recal_interval_s=interval,
                ber_compliance=1e-12,
            )
            t, ber = thermal_ber_trace(prof)
            traces.append((t, ber, name, color))

        fig = go.Figure()
        for t, ber, name, color in traces:
            fig.add_trace(go.Scatter(
                x=t, y=np.clip(ber, 1e-30, None),
                mode="lines", name=name,
                line=dict(color=color, width=2),
            ))
        fig.add_hline(y=1e-12, line_dash="dot", line_color="gray",
                      annotation_text="$10^{-12}$ target")
        fig.update_xaxes(title="Time since cold-start (s)")
        fig.update_yaxes(type="log", title="Effective BER",
                         range=[-18, -3])
        fig.update_layout(height=450, hovermode="x unified",
                          margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    if recal_s > 100:
        msg = ("**Without recalibration**, the BER drifts past the "
               "$10^{-12}$ target after only a few seconds of operation. "
               "This is why UCIe 3.0 mandates periodic recalibration.")
    elif recal_s <= 0.1:
        msg = ("**Aggressive recalibration** keeps the BER glued to the "
               "cold-start point at the cost of a few percent of "
               "data-carrying time (dead time during retune).")
    else:
        msg = ("**The UCIe 3.0 default** (~1 s recalibration) keeps the "
               "mean BER within roughly 2× of the cold-start target — "
               "good enough for the $10^{-12}$ engineering target.")
    takeaway(msg)
