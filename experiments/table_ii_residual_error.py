"""
Table II - Per-flit undetected-error bound by UCIe flit format and BER.

Emits both a CSV and a ready-to-paste LaTeX ``booktabs`` table that
upgrades Table II of the survey-paper draft with simulator-validated
numbers.
"""

from __future__ import annotations
import os
import csv
import sys
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT)

from src.flit import UCIE_FLIT_FORMATS
from src.analytical import retry_probability, undetected_error_bound


def run() -> None:
    bers = [1e-12, 1e-15, 1e-27]
    fmt_names = list(UCIE_FLIT_FORMATS.keys())

    # ---- CSV -------------------------------------------------------------
    csv_path = os.path.join(ROOT, "results", "tables", "table_ii_residual_error.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["format", "payload_B", "total_B", "L_flit_bits", "w_crc_effective"]
                   + [f"P_retry_BER_{b:g}" for b in bers]
                   + [f"P_ue_bound_BER_{b:g}" for b in bers])
        for name in fmt_names:
            fmt = UCIE_FLIT_FORMATS[name]
            row = [name, fmt.payload_bytes, fmt.total_bytes,
                   fmt.total_bits, fmt.crc_bits_effective]
            row += [float(retry_probability(fmt.total_bits, b)) for b in bers]
            row += [float(undetected_error_bound(fmt.total_bits, b, fmt.crc_bits_effective)) for b in bers]
            w.writerow(row)
    print(f"wrote {csv_path}")

    # ---- LaTeX -----------------------------------------------------------
    tex_path = os.path.join(ROOT, "results", "tables", "table_ii_residual_error.tex")

    def fmt_sci(x: float, digits: int = 1) -> str:
        """Format ``x`` in scientific notation for LaTeX."""
        if x == 0.0:
            return r"$0$"
        exp = int(np.floor(np.log10(abs(x))))
        mant = x / 10 ** exp
        if abs(mant - 1.0) < 0.05:
            return rf"$10^{{{exp}}}$"
        return rf"${mant:.{digits}f}\!\times\!10^{{{exp}}}$"

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-flit undetected-error bound per UCIe flit format, "
                 r"derived from equation~(4) of the survey paper. "
                 r"Effective CRC widths are upper bounds (Table~\ref{tab:flit_formats}); "
                 r"true CRC widths from the UCIe specification should replace these "
                 r"once the per-format header/CRC split is confirmed.}")
    lines.append(r"\label{tab:residual_error}")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\begin{tabular}{lrrrrcc}")
    lines.append(r"\toprule")
    lines.append(r"Format & Payload & Total & $L_{\rm flit}$ & $w_{\rm CRC}$ & "
                 r"$P_{\rm ue}$@$10^{-12}$ & $P_{\rm ue}$@$10^{-15}$ \\")
    lines.append(r"       & (B)     & (B)   & (b)             & (b)             &                       &                       \\")
    lines.append(r"\midrule")
    for name in fmt_names:
        fmt = UCIE_FLIT_FORMATS[name]
        p_ue_12 = undetected_error_bound(fmt.total_bits, 1e-12, fmt.crc_bits_effective)
        p_ue_15 = undetected_error_bound(fmt.total_bits, 1e-15, fmt.crc_bits_effective)
        display_name = name.replace("_", r"\_")
        if fmt.crc_bits_effective == 0:
            wcrc_str = "0 (raw)"
            p12_str = "n/a"
            p15_str = "n/a"
        else:
            wcrc_str = f"{fmt.crc_bits_effective}"
            p12_str = fmt_sci(p_ue_12)
            p15_str = fmt_sci(p_ue_15)
        lines.append(rf"{display_name} & {fmt.payload_bytes} & {fmt.total_bytes} & "
                     rf"{fmt.total_bits} & {wcrc_str} & {p12_str} & {p15_str} \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {tex_path}")


if __name__ == "__main__":
    run()
