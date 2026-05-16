"""
Publication-quality plotting utilities.

All experiment scripts in ``experiments/`` import ``apply_style`` to apply
a consistent IEEE-style matplotlib rcParams set, and use ``save_fig`` to
emit both PNG (for paper preview) and PDF (for submission).
"""

from __future__ import annotations
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# IEEE single-column width is ~3.5 inches; double-column ~7.16 inches.
IEEE_COL_WIDTH_IN = 3.5
IEEE_TWO_COL_WIDTH_IN = 7.16


def apply_style() -> None:
    """Apply a consistent publication style to matplotlib."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "axes.grid": True,
        "grid.linewidth": 0.4,
        "grid.alpha": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig, base_path: str) -> tuple[str, str]:
    """Save ``fig`` as both PNG and PDF, returning (png_path, pdf_path)."""
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    png_path = base_path + ".png"
    pdf_path = base_path + ".pdf"
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path
