"""
Multi-hop end-to-end residual-error composition for UCIe-class topologies.

A growing class of chiplet products forward CXL.mem traffic across two or more
UCIe links in series:

    compute  --UCIe-->  retimer  --UCIe-->  memory expander  --UCIe-->  ...

Each hop runs its own per-link CRC + retry.  An undetected error at any hop
is propagated end-to-end and surfaces at the destination as a silent data
corruption (SDC) event.  The published paper claims this is an "open research
problem"; this module makes the question quantitative.

Two questions are answered:

1. **How does per-flit residual error grow with hop count?**
   Across ``N`` independent hops each with per-hop undetected-error probability
   ``p_per_hop``, the end-to-end residual is approximately ``N * p_per_hop``
   for small ``p_per_hop`` (the union bound).  We expose both the exact
   composition and the union-bound approximation.

2. **How much does an end-to-end CRC layer help?**
   A source-attached CRC of width ``w_e2e`` is computed before transmission
   and verified at the destination.  It catches every per-hop residual that
   the per-hop CRCs missed, up to its own ``2^(-w_e2e)`` undetected-error
   probability.  The end-to-end residual becomes::

       p_e2e  =  N * p_per_hop  *  2^(-w_e2e)         (with E2E CRC)
              \\approx N * p_per_hop                     (without E2E CRC)

   The improvement is ``2^(w_e2e)``-fold, which for a 32-bit end-to-end CRC
   is ~4e9x.  This is the central quantitative argument for end-to-end CRC
   stitching in multi-chiplet topologies and forms the basis of Section
   VIII-A in the companion paper.

The module also models a third variant where the per-hop CRCs are bypassed
(theoretical worst case where every per-hop bit error reaches the
destination) and only the end-to-end CRC operates.  This is included only
for sensitivity analysis -- no current UCIe deployment runs without per-hop
CRC.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .analytical import undetected_error_bound


@dataclass(frozen=True)
class HopParams:
    """Per-hop UCIe link parameters."""

    name: str = "hop"
    ber: float = 1e-12
    L_flit_bits: int = 2048
    w_crc_bits: int = 32          # realistic Fmt 3/4 width

    def per_hop_residual(self) -> float:
        """Per-flit undetected-error probability for this hop alone."""
        return undetected_error_bound(self.L_flit_bits, self.ber,
                                      self.w_crc_bits)


@dataclass
class MultiHopPath:
    """A chain of UCIe hops carrying a single end-to-end flit."""

    hops: list[HopParams] = field(default_factory=list)
    w_e2e_crc_bits: int = 0       # 0 disables end-to-end CRC

    @property
    def n_hops(self) -> int:
        return len(self.hops)

    def per_hop_residuals(self) -> list[float]:
        return [h.per_hop_residual() for h in self.hops]

    def end_to_end_residual_no_e2e_crc(self) -> float:
        """
        Probability the flit arrives at the destination corrupted but
        accepted as valid, *without* an end-to-end CRC.

        Numerically:  ``p = 1 - prod_i (1 - p_i)``  underflows to zero in
        float64 when ``p_i < 1e-16`` because ``1 - p_i`` rounds to ``1.0``.
        We therefore use the union-bound approximation that holds when
        all ``p_i`` are small, which is the regime of interest::

            p_e2e  ≈  sum_i p_i        when max_i p_i ≪ 1/N

        This is conservative (slightly above the true value) and avoids
        the float64 underflow.  For pedagogical completeness we still
        compute the exact composition when it doesn't underflow.
        """
        pis = self.per_hop_residuals()
        # Try exact composition first; fall back to union bound if any
        # factor is below machine epsilon for 1.0.
        if max(pis, default=0.0) < 1e-15:
            return float(sum(pis))
        p = 1.0
        for pi in pis:
            p *= (1.0 - pi)
        return 1.0 - p

    def end_to_end_residual_with_e2e_crc(self) -> float:
        """
        Probability the flit is accepted corrupted *with* an end-to-end CRC
        of width ``w_e2e_crc_bits``.

        Each per-hop residual is independently squashed by the e2e CRC's
        undetected-error factor ``2^(-w_e2e)``.  The exact composition is
        ``p_e2e = 1 - prod_i (1 - p_i * 2^(-w_e2e))``; we use the same
        union-bound fallback as above for numerical stability.
        """
        if self.w_e2e_crc_bits <= 0:
            return self.end_to_end_residual_no_e2e_crc()
        e2e_attenuation = 2.0 ** (-self.w_e2e_crc_bits)
        pis = [pi * e2e_attenuation for pi in self.per_hop_residuals()]
        if max(pis, default=0.0) < 1e-15:
            return float(sum(pis))
        p = 1.0
        for pi in pis:
            p *= (1.0 - pi)
        return 1.0 - p

    def end_to_end_residual_no_per_hop_crc(self) -> float:
        """
        Theoretical worst case: per-hop CRCs are disabled, only the
        end-to-end CRC operates.  Every per-hop bit error reaches the
        destination, where the e2e CRC tries to catch it.

        This is included for sensitivity analysis only.  Returns ``nan``
        if no end-to-end CRC is configured.
        """
        if self.w_e2e_crc_bits <= 0:
            return float("nan")
        # Aggregate raw-flit error probability across hops:
        # any bit error on any hop propagates.
        p_flit_corrupt = 1.0
        for h in self.hops:
            p_flit_corrupt *= (1.0 - h.ber) ** h.L_flit_bits
        p_flit_corrupt = 1.0 - p_flit_corrupt
        # Then squash by the e2e CRC.
        return p_flit_corrupt * 2.0 ** (-self.w_e2e_crc_bits)

    def summary(self) -> dict[str, float]:
        """One-line summary suitable for table emission."""
        return {
            "n_hops": float(self.n_hops),
            "per_hop_residual_max": max(self.per_hop_residuals()),
            "residual_no_e2e_crc": self.end_to_end_residual_no_e2e_crc(),
            "residual_with_e2e_crc": (
                self.end_to_end_residual_with_e2e_crc()
                if self.w_e2e_crc_bits > 0 else float("nan")
            ),
            "improvement_factor": (
                2.0 ** self.w_e2e_crc_bits
                if self.w_e2e_crc_bits > 0 else float("nan")
            ),
        }


# ---------------------------------------------------------------------------
# Convenience constructors for the chiplet topologies discussed in the paper.
# ---------------------------------------------------------------------------

def cxl_mem_2hop(ber: float = 1e-12, w_e2e: int = 0) -> MultiHopPath:
    """Compute --UCIe--> retimer --UCIe--> memory expander.

    Two hops; both UCIe 3.0 advanced-package at the specified BER.  Default
    is the UCIe 3.0 @ 64 GT/s operating point.
    """
    return MultiHopPath(
        hops=[
            HopParams(name="compute_to_retimer", ber=ber),
            HopParams(name="retimer_to_memory", ber=ber),
        ],
        w_e2e_crc_bits=w_e2e,
    )


def cxl_mem_3hop(ber: float = 1e-12, w_e2e: int = 0) -> MultiHopPath:
    """Compute --UCIe--> retimer --UCIe--> switch --UCIe--> memory.

    Three hops; representative of disaggregated-memory CXL.mem fabrics.
    """
    return MultiHopPath(
        hops=[
            HopParams(name="compute_to_retimer", ber=ber),
            HopParams(name="retimer_to_switch", ber=ber),
            HopParams(name="switch_to_memory", ber=ber),
        ],
        w_e2e_crc_bits=w_e2e,
    )


def hetero_path(
    bers: list[float], w_crc_bits: list[int] | None = None,
    w_e2e: int = 0,
) -> MultiHopPath:
    """A heterogeneous path with possibly-different BER and CRC per hop.

    Useful for modelling a mixed UCIe-S + UCIe-A + UCIe-3D path where each
    hop sits at a different point on the BER-versus-channel-quality curve.
    """
    if w_crc_bits is None:
        w_crc_bits = [32] * len(bers)
    if len(w_crc_bits) != len(bers):
        raise ValueError(
            "bers and w_crc_bits must have the same length; got "
            f"{len(bers)} vs {len(w_crc_bits)}"
        )
    hops = [
        HopParams(name=f"hop_{i}", ber=b, w_crc_bits=w)
        for i, (b, w) in enumerate(zip(bers, w_crc_bits))
    ]
    return MultiHopPath(hops=hops, w_e2e_crc_bits=w_e2e)


# ---------------------------------------------------------------------------
# Sweeps for the figure-generation experiments.
# ---------------------------------------------------------------------------

def sweep_hop_count(
    max_hops: int, ber: float = 1e-12,
    w_per_hop: int = 32, w_e2e_options: tuple[int, ...] = (0, 16, 32),
    L_flit: int = 2048,
) -> dict[str, np.ndarray]:
    """Residual error rate vs hop count for a list of e2e-CRC widths.

    Returns a dict with one numpy array per requested ``w_e2e`` value, all
    indexed by the same ``hop_counts`` array.
    """
    hop_counts = np.arange(1, max_hops + 1)
    out: dict[str, np.ndarray] = {
        "hop_counts": hop_counts.astype(float),
    }
    for w_e2e in w_e2e_options:
        residuals = np.zeros(len(hop_counts))
        for i, n in enumerate(hop_counts):
            path = MultiHopPath(
                hops=[HopParams(ber=ber, w_crc_bits=w_per_hop,
                                L_flit_bits=L_flit)
                      for _ in range(int(n))],
                w_e2e_crc_bits=w_e2e,
            )
            residuals[i] = path.end_to_end_residual_with_e2e_crc()
        key = f"residual_w_e2e_{w_e2e}b" if w_e2e > 0 else "residual_no_e2e"
        out[key] = residuals
    return out


def sweep_e2e_width(
    n_hops: int, ber: float = 1e-12, w_per_hop: int = 32,
    e2e_widths: tuple[int, ...] = (0, 8, 16, 24, 32, 48, 64),
    L_flit: int = 2048,
) -> dict[str, np.ndarray]:
    """Residual error rate vs end-to-end CRC width at fixed hop count.

    Shows that the marginal benefit of widening the e2e CRC drops sharply
    once it crosses the per-hop residual's exponent.
    """
    widths = np.array(e2e_widths)
    residuals = np.zeros(len(widths))
    for i, w in enumerate(widths):
        path = MultiHopPath(
            hops=[HopParams(ber=ber, w_crc_bits=w_per_hop,
                            L_flit_bits=L_flit)
                  for _ in range(n_hops)],
            w_e2e_crc_bits=int(w),
        )
        residuals[i] = path.end_to_end_residual_with_e2e_crc()
    return {
        "w_e2e_bits": widths.astype(float),
        "residual": residuals,
    }
