"""
Optional Reed-Solomon forward-error-correction overlay.

The PCIe 6.0 / CXL 3.0 FEC is a three-way interleaved RS code over GF(2^8)
with t = 1 correctable symbol per interleave (3 symbols per flit total).
This module exposes a parameterised version of that scheme so that the
simulator can explore hypothetical UCIe FEC options of varying strength,
as discussed in Section V.B/C of the survey paper.

The block makes one simplifying assumption: symbol-level errors are
independent within an interleave conditional on the bit-error rate.  For
true burst channels this overstates the FEC benefit; the simulator
therefore accepts an explicit ``burst_amplification`` factor that lets
the user inflate the symbol-error rate above its independent-bit-error
value to model a worst-case burst.

Implementation note
-------------------
We do not decode actual RS codewords.  We compute the probability that
an interleave contains more than ``t_correct`` symbol errors and treat
that as the per-codeword failure probability.  ``rs_residual_flit_error``
is the probability that any of the interleaves fails to correct, which
the receive adapter would then escalate to a CRC failure and retry.
"""

from __future__ import annotations
import numpy as np
from math import comb
from typing import Union

ArrayLike = Union[float, np.ndarray]


def rs_correction_capability(n_minus_k: int) -> int:
    """Maximum correctable symbols per codeword for an RS code with
    ``n - k`` parity symbols.

    RS(n, k) has minimum distance ``n - k + 1`` and corrects
    ``t = (n - k) // 2`` symbol errors.
    """
    return n_minus_k // 2


def _codeword_failure_prob(
    n_per_interleave: int,
    p_sym: float,
    t_correct: int,
) -> float:
    """Probability that a single RS codeword fails to correct, i.e., that
    it contains more than ``t_correct`` symbol errors.
    """
    if n_per_interleave <= 0:
        return 0.0
    # 1 - P(<=t errors) using a small-loop CDF.  ``n_per_interleave`` is in the
    # 80-100 range for the PCIe-6 parameters we use, so this is cheap.
    p_ok = 0.0
    for j in range(0, t_correct + 1):
        if j > n_per_interleave:
            break
        p_ok += comb(n_per_interleave, j) * (p_sym ** j) * ((1.0 - p_sym) ** (n_per_interleave - j))
    p_fail = 1.0 - p_ok
    return float(min(max(p_fail, 0.0), 1.0))


def rs_residual_flit_error(
    L_flit_bits: int,
    ber: ArrayLike,
    symbol_bits: int = 8,
    interleave: int = 3,
    t_correct: int = 1,
    burst_amplification: float = 1.0,
) -> ArrayLike:
    """Residual flit-error probability after RS-FEC decoding.

    Parameters
    ----------
    L_flit_bits : int
        Total flit length in bits (e.g., 2048 for a 256 B UCIe flit).
    ber : float or numpy array
        Per-bit error rate at the AFE output.
    symbol_bits : int, default 8
        Bits per RS symbol.  PCIe/CXL FEC uses GF(2^8).
    interleave : int, default 3
        Number of interleaved codewords across the flit.  PCIe 6.0 uses 3.
    t_correct : int, default 1
        Correctable symbols per codeword.  PCIe 6.0 uses 1.
    burst_amplification : float, default 1.0
        Multiplicative inflation applied to the symbol-error probability
        to model burst-error channels.  ``1.0`` corresponds to the
        independent-bit-error baseline; values >1 approximate the impact
        of bursts being concentrated within a single symbol.

    Returns
    -------
    float or numpy array
        Probability that at least one interleave fails to decode, i.e.,
        that the FEC layer hands a corrupted flit to the CRC checker.
    """
    ber = np.asarray(ber, dtype=np.float64)

    # Probability a single symbol contains at least one bit error.
    p_sym_base = -np.expm1(symbol_bits * np.log1p(-ber))
    p_sym = np.clip(p_sym_base * burst_amplification, 0.0, 1.0)

    # Number of symbols per interleave: flit is split symbol-wise across
    # ``interleave`` codewords.  Integer division models the practical
    # interleaver layout used in PCIe 6.0.
    total_symbols = L_flit_bits // symbol_bits
    n_per_int = max(1, total_symbols // interleave)

    # Vectorised codeword-failure probability
    if p_sym.ndim == 0:
        p_cw_fail = _codeword_failure_prob(n_per_int, float(p_sym), t_correct)
        p_flit_fail = 1.0 - (1.0 - p_cw_fail) ** interleave
        return float(p_flit_fail)
    out = np.empty_like(p_sym)
    for idx, ps in np.ndenumerate(p_sym):
        p_cw = _codeword_failure_prob(n_per_int, float(ps), t_correct)
        out[idx] = 1.0 - (1.0 - p_cw) ** interleave
    return out


def fec_overhead_bytes(
    payload_bytes: int = 236,
    parity_bytes_per_codeword: int = 2,
    interleave: int = 3,
) -> int:
    """Total FEC parity bytes per flit for the given configuration.

    PCIe 6.0 spends 6 bytes per 256 B flit (3 codewords x 2 parity bytes).
    """
    return parity_bytes_per_codeword * interleave
