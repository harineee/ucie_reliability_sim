"""
Closed-form analytical bounds for UCIe error control.

These bounds reproduce equations (3) and (4) of the survey paper this
simulator accompanies, and are derived directly from the standard
properties of fixed-width binary CRCs surveyed by Koopman and
Chakravarty (DSN 2004).

They are used both as a sanity check on the Monte Carlo simulator and as
the primary source for very-low-BER regimes (UCIe 1.0 / 2.0 raw-BER
target of 1e-27, etc.) where Monte Carlo is intractable.
"""

from __future__ import annotations
import numpy as np
from typing import Union

ArrayLike = Union[float, np.ndarray]


def retry_probability(L_flit_bits: int, ber: ArrayLike) -> ArrayLike:
    """Probability that a flit needs retry, i.e., that it contains >= 1 bit error.

    Implements equation (3) of the survey:

        P_retry = 1 - (1 - BER)**L_flit  ~=  L_flit * BER  for L_flit * BER << 1.

    Parameters
    ----------
    L_flit_bits : int
        Flit length in bits.
    ber : float or numpy array
        Per-bit error rate.  Broadcasts over arrays.

    Returns
    -------
    float or numpy array
        Per-flit retry probability.
    """
    ber = np.asarray(ber, dtype=np.float64)
    # Use log/expm1 trick to avoid catastrophic cancellation for tiny BER
    # P_retry = 1 - exp(L * log(1 - BER)) = -expm1(L * log1p(-BER))
    out = -np.expm1(L_flit_bits * np.log1p(-ber))
    return float(out) if out.ndim == 0 else out


def undetected_error_bound(
    L_flit_bits: int,
    ber: ArrayLike,
    w_crc: int,
) -> ArrayLike:
    """Upper bound on per-flit undetected-error probability.

    Implements equation (4) of the survey:

        P_ue  <=  P_retry * 2**(-w_crc)
              =   (1 - (1 - BER)**L_flit) * 2**(-w_crc).

    The 2**(-w_crc) factor is the worst-case escape probability of a
    well-chosen binary CRC polynomial of width w_crc, applied to a
    random nonzero error pattern (Koopman & Chakravarty, DSN 2004).

    A ``w_crc == 0`` flit (UCIe Fmt1 raw streaming) has no D2D-adapter
    protection; the function returns the retry probability itself as the
    upper bound, signalling that the protocol layer must supply its own
    end-to-end check.

    Parameters
    ----------
    L_flit_bits : int
        Flit length in bits.
    ber : float or numpy array
        Per-bit error rate.
    w_crc : int
        Effective CRC width in bits.

    Returns
    -------
    float or numpy array
        Upper bound on per-flit undetected-error probability.
    """
    p_retry = retry_probability(L_flit_bits, ber)
    if w_crc <= 0:
        return p_retry
    return p_retry * (2.0 ** (-w_crc))


def burst_detection_certainty(w_crc: int, burst_length_bits: int) -> bool:
    """A well-chosen binary CRC of width ``w_crc`` detects every burst-error
    pattern of length at most ``w_crc`` with certainty.  Returns whether
    detection is guaranteed for a given burst length.
    """
    return burst_length_bits <= w_crc


def hamming_distance_lower_bound(w_crc: int) -> int:
    """A rough lower bound on the minimum Hamming distance of a CRC of
    width ``w_crc``.  Real polynomials achieve more; this is a
    monotonically-increasing-with-w_crc placeholder used only for
    illustrative figure annotations.  For exact values consult Koopman's
    polynomial tables.
    """
    if w_crc <= 0:
        return 1
    return max(4, int(np.floor(np.log2(w_crc)) + 2))


def effective_residual_ber(
    L_flit_bits: int,
    ber: ArrayLike,
    w_crc: int,
) -> ArrayLike:
    """Per-bit residual BER observed by the protocol layer, defined as

        BER_residual = P_ue / L_flit_bits.

    This is the metric reported in Table IV of the survey paper.
    """
    return undetected_error_bound(L_flit_bits, ber, w_crc) / L_flit_bits
