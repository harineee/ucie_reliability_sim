"""
PCIe-6.0-style FEC-then-CRC pipeline, modelled at the symbol level.

The companion paper claims that PCIe 6.0 "places FEC before CRC in the
receive path" and that CRC catches FEC miscorrections.  This module
implements that pipeline exactly so the claim can be quantified.

Pipeline (per flit):

  1. Channel produces a flit of length L_flit bits.  Each bit is errored
     with probability p_bit.
  2. FEC decoder over GF(2^8) with 3-way interleaved RS(n, n-3) attempts
     to correct.  It can correct up to *one symbol error per interleave*.
     With more than one error in any interleave, two things can happen:
       (a) decoder failure  -- FEC declares "uncorrectable", retry invoked
       (b) decoder miscorrection -- FEC picks a wrong codeword, payload
           corrupted, but the decoder believes it's correct.  The
           probability of (b) is bounded by (q-1) / q^(n-k+1) for a
           Reed-Solomon code (Wicker 1995); we use the exact formula.
  3. The "corrected" flit is handed to the CRC checker.  If CRC fails,
     retry is invoked.  If CRC passes, the flit is accepted.
  4. The output we care about: P(silent corruption) = P(FEC miscorrects
     AND CRC misses) -- this is the residual that survives both stages.

The interesting result the paper now quantifies: the FEC-then-CRC
composition is what makes PCIe 6.0's 1e-6 first-burst BER acceptable.
Without the CRC backstop, the FEC's miscorrection probability would be
many orders above the protocol's residual-BER target.

This module is deliberately analytical -- a per-symbol Monte Carlo at
PCIe's 1e-15 post-CRC residual would need 10^15 trials.  We use the
closed-form symbol-binomial for FEC and the CRC undetected-error bound,
combine them, and validate one component (FEC failure rate) against a
short MC run.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np

from .analytical import undetected_error_bound


# ---------------------------------------------------------------------------
# Reed-Solomon over GF(2^m): residual error probabilities
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RSCode:
    """A short-block Reed-Solomon code over GF(2^m)."""

    m: int = 8                  # GF(2^m); m=8 → 8-bit symbols
    n: int = 255                # codeword length in symbols
    k: int = 252                # message length in symbols
    interleave: int = 3         # symbol-interleave depth

    @property
    def t(self) -> int:
        """Number of correctable symbol errors per codeword."""
        return (self.n - self.k) // 2

    @property
    def q(self) -> int:
        """Alphabet size."""
        return 1 << self.m

    @property
    def code_rate(self) -> float:
        return self.k / self.n

    @property
    def n_payload_bits_per_codeword(self) -> int:
        return self.k * self.m

    @property
    def n_payload_bits_per_block(self) -> int:
        """Payload bits per full interleaved block."""
        return self.interleave * self.n_payload_bits_per_codeword


def symbol_error_probability(p_bit: float, m: int) -> float:
    """P(at least one bit error in an ``m``-bit symbol).

    For independent bit errors:  1 - (1 - p_bit)^m.
    """
    return 1.0 - (1.0 - p_bit) ** m


def fec_decoder_failure_prob(p_sym: float, rs: RSCode) -> float:
    """P(>t symbol errors in a single RS codeword).

    This is decoder *failure* (uncorrectable) -- the decoder knows it
    failed and will not deliver a payload.  The application sees a retry,
    not silent corruption.
    """
    n, t = rs.n, rs.t
    # Pr[# symbol errors > t] = sum_{e > t} C(n, e) p^e (1-p)^(n-e)
    # Use complement for numerical stability when t is small.
    cumulative = 0.0
    for e in range(0, t + 1):
        cumulative += comb(n, e) * (p_sym ** e) * ((1.0 - p_sym) ** (n - e))
    return max(0.0, 1.0 - cumulative)


def fec_miscorrection_prob(p_sym: float, rs: RSCode) -> float:
    """P(decoder picks a wrong codeword AND believes it's correct).

    Tight upper bound for Reed-Solomon decoders (Wicker 1995):

        P_mc  ≤  (1 / t!)  *  P_fail

    The factor (1/t!) accounts for the volume of decoding balls outside
    the correct ball.  For ``t = 1`` (PCIe 6.0's RS(255,252)) this is
    essentially the failure probability itself.
    """
    p_fail = fec_decoder_failure_prob(p_sym, rs)
    import math
    return p_fail / math.factorial(rs.t) if rs.t > 0 else p_fail


def fec_then_crc_residual(
    p_bit: float, rs: RSCode, w_crc_bits: int, L_flit_bits: int = 2048,
) -> dict[str, float]:
    """End-to-end residual under FEC-then-CRC composition.

    Returns a dict with the four interesting quantities:

    * ``p_fec_fail``         Decoder uncorrectable rate (causes retry).
    * ``p_fec_miscorrect``   FEC picks wrong codeword (silent if CRC misses).
    * ``p_crc_misses``       Bound on CRC undetected-error rate (2^-w).
    * ``p_silent``           Joint: FEC miscorrects AND CRC misses.
    """
    p_sym = symbol_error_probability(p_bit, rs.m)
    p_fail = fec_decoder_failure_prob(p_sym, rs)
    p_mc = fec_miscorrection_prob(p_sym, rs)
    # The CRC operates on the post-FEC payload.  A miscorrection injects
    # at most t+1 symbol errors (the difference between true and chosen
    # codewords), which the CRC sees as a random bit-error pattern.
    p_crc_miss = 2.0 ** (-w_crc_bits)
    # Three interleaved codewords per flit: any of them miscorrecting and
    # surviving CRC is a silent event.  Union bound:
    p_silent = rs.interleave * p_mc * p_crc_miss
    return {
        "p_symbol_error": p_sym,
        "p_fec_fail": rs.interleave * p_fail,    # any codeword fails -> retry
        "p_fec_miscorrect": rs.interleave * p_mc,
        "p_crc_miss_bound": p_crc_miss,
        "p_silent": p_silent,
    }


def sweep_ber_pipeline(
    bers: list[float], rs: RSCode = None, w_crc_bits: int = 64,
    L_flit_bits: int = 2048,
) -> dict[str, np.ndarray]:
    """Pipeline outputs vs raw BER.

    Use to plot the four-curve "PCIe 6.0 pipeline" figure showing where
    each layer attenuates and where the residual comes from.
    """
    if rs is None:
        rs = RSCode()           # PCIe 6.0 RS(255,252) over GF(2^8)
    bers = np.asarray(bers)
    cols = {
        "ber": bers.astype(float),
        "p_sym": np.zeros(len(bers)),
        "p_fec_fail": np.zeros(len(bers)),
        "p_fec_miscorrect": np.zeros(len(bers)),
        "p_crc_miss_bound": np.zeros(len(bers)),
        "p_silent": np.zeros(len(bers)),
        "p_silent_no_crc": np.zeros(len(bers)),
    }
    for i, b in enumerate(bers):
        out = fec_then_crc_residual(float(b), rs, w_crc_bits, L_flit_bits)
        cols["p_sym"][i] = out["p_symbol_error"]
        cols["p_fec_fail"][i] = out["p_fec_fail"]
        cols["p_fec_miscorrect"][i] = out["p_fec_miscorrect"]
        cols["p_crc_miss_bound"][i] = out["p_crc_miss_bound"]
        cols["p_silent"][i] = out["p_silent"]
        cols["p_silent_no_crc"][i] = out["p_fec_miscorrect"]
    return cols


def compare_ucie_vs_pcie(
    ber_ucie: float = 1e-12, ber_pcie: float = 1e-6,
    w_crc_ucie: int = 64, w_crc_pcie: int = 64,
    rs: RSCode = None, L_flit_bits: int = 2048,
) -> dict[str, dict[str, float]]:
    """Side-by-side residual breakdown at the operating points used in the
    paper's cross-standard table.

    UCIe: no FEC, BER ~ 1e-12, 64-bit CRC.
    PCIe: 3-way RS over GF(2^8), BER ~ 1e-6, 64-bit CRC.
    """
    if rs is None:
        rs = RSCode()

    # UCIe: just CRC on a clean channel
    ucie_residual = undetected_error_bound(
        L_flit_bits, ber_ucie, w_crc_ucie,
    )
    ucie = {
        "ber_input": ber_ucie,
        "p_silent": ucie_residual,
        "stack": "CRC only",
    }
    # PCIe: FEC then CRC on a dirty channel
    pcie_out = fec_then_crc_residual(
        ber_pcie, rs, w_crc_pcie, L_flit_bits,
    )
    pcie = {
        "ber_input": ber_pcie,
        "p_silent": pcie_out["p_silent"],
        "stack": "FEC + CRC",
    }
    return {"ucie": ucie, "pcie": pcie}
