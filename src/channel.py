"""
Channel models for UCIe die-to-die links.

Three channel abstractions are provided:

1. ``UniformChannel`` - i.i.d. bit-error channel with constant BER.  This is the
   baseline used by the analytical bounds of Section IV of the survey paper.

2. ``GilbertElliottChannel`` - two-state Markov channel with a Good state
   (low BER) and a Bad state (high BER).  This captures burst-error behaviour
   observed on advanced-package channels under crosstalk or PSIJ excursions
   (Section III.B of the survey paper).

3. ``ThermalDriftChannel`` - BER grows exponentially with the temperature
   excess above the trained operating point until the runtime recalibration
   cycle resets it to zero.  This models the failure mode that motivates the
   recalibration feature added in UCIe 3.0 (Section III.C of the survey).

All channels expose a uniform interface:

    ``flit_error_prob(L_flit_bits, t=0.0) -> float``
        Probability that a flit of length L_flit_bits transmitted at time t
        contains at least one bit error.

    ``step(dt) -> ChannelState``
        Advance the channel state by ``dt`` seconds.  For stateless channels
        this is a no-op that returns the current state.

This event-level interface is the correct level of abstraction for UCIe BERs
of 1e-12 to 1e-15.  A bit-by-bit Monte Carlo would require sampling 1e15
Bernoulli trials before seeing a single error, which is intractable; the
event-level Bernoulli sample with parameter ``1 - (1 - BER)**L_flit`` is the
correct statistical reduction for an i.i.d. channel and an upper bound for a
bursty channel conditioned on its current state.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# -----------------------------------------------------------------------------
# Shared channel state
# -----------------------------------------------------------------------------

@dataclass
class ChannelState:
    """Snapshot of a channel's instantaneous BER and auxiliary state."""

    ber: float
    burst_state: Optional[str] = None      # "G" or "B" for Gilbert-Elliott
    temperature_excess_K: float = 0.0
    t_seconds: float = 0.0


# -----------------------------------------------------------------------------
# Model 1: uniform i.i.d. channel
# -----------------------------------------------------------------------------

class UniformChannel:
    """i.i.d. bit-error channel with constant BER."""

    def __init__(self, ber: float):
        if not (0.0 <= ber < 1.0):
            raise ValueError(f"BER must lie in [0, 1); got {ber}")
        self.ber = ber
        self._t = 0.0

    def flit_error_prob(self, L_flit_bits: int, t: float = 0.0) -> float:
        # 1 - (1 - p)^L. For tiny p we keep the exact form; numpy handles it.
        return 1.0 - (1.0 - self.ber) ** L_flit_bits

    def step(self, dt: float = 1.0) -> ChannelState:
        self._t += dt
        return ChannelState(ber=self.ber, t_seconds=self._t)

    def __repr__(self) -> str:
        return f"UniformChannel(ber={self.ber:.3e})"


# -----------------------------------------------------------------------------
# Model 2: Gilbert-Elliott two-state Markov channel
# -----------------------------------------------------------------------------

class GilbertElliottChannel:
    """
    Two-state Markov channel for burst-error modelling.

    States are "G" (Good, BER = ber_good) and "B" (Bad, BER = ber_bad).
    Transition probabilities are per-flit:

        P(G -> B) = p_GB
        P(B -> G) = p_BG

    The steady-state probability of the Bad state is

        P(B) = p_GB / (p_GB + p_BG)

    and the long-run mean BER is therefore

        BER_bar = (1 - P(B)) * ber_good + P(B) * ber_bad.

    Parameters
    ----------
    ber_good, ber_bad : float
        Per-bit error probabilities in each state.  Must satisfy
        0 <= ber_good <= ber_bad < 1.
    p_GB, p_BG : float
        Per-flit transition probabilities.  Smaller p_BG produces longer
        bursts; larger p_GB makes the channel enter the Bad state more often.
    rng : numpy.random.Generator, optional
        Random generator for reproducibility.
    """

    def __init__(
        self,
        ber_good: float,
        ber_bad: float,
        p_GB: float,
        p_BG: float,
        rng: Optional[np.random.Generator] = None,
    ):
        if not (0.0 <= ber_good <= ber_bad < 1.0):
            raise ValueError(
                f"Require 0 <= ber_good <= ber_bad < 1; got "
                f"ber_good={ber_good}, ber_bad={ber_bad}"
            )
        if not (0.0 <= p_GB <= 1.0) or not (0.0 <= p_BG <= 1.0):
            raise ValueError("Transition probabilities must lie in [0, 1]")
        self.ber_good = ber_good
        self.ber_bad = ber_bad
        self.p_GB = p_GB
        self.p_BG = p_BG
        self.state = "G"
        self.rng = rng if rng is not None else np.random.default_rng()
        self._t = 0.0

    # ---- state machine -----------------------------------------------------

    def step(self, dt: float = 1.0) -> ChannelState:
        """Advance the Markov chain by one flit period."""
        if self.state == "G":
            if self.rng.random() < self.p_GB:
                self.state = "B"
        else:  # "B"
            if self.rng.random() < self.p_BG:
                self.state = "G"
        self._t += dt
        return ChannelState(
            ber=self.current_ber(),
            burst_state=self.state,
            t_seconds=self._t,
        )

    def current_ber(self) -> float:
        return self.ber_good if self.state == "G" else self.ber_bad

    def flit_error_prob(self, L_flit_bits: int, t: float = 0.0) -> float:
        """Conditional on the current state."""
        return 1.0 - (1.0 - self.current_ber()) ** L_flit_bits

    # ---- analytical descriptors --------------------------------------------

    def steady_state_p_bad(self) -> float:
        denom = self.p_GB + self.p_BG
        if denom == 0.0:
            return 0.0
        return self.p_GB / denom

    def steady_state_ber(self) -> float:
        pB = self.steady_state_p_bad()
        return (1.0 - pB) * self.ber_good + pB * self.ber_bad

    def mean_burst_length(self) -> float:
        """Expected number of consecutive flits spent in the Bad state."""
        if self.p_BG == 0.0:
            return float("inf")
        return 1.0 / self.p_BG

    def __repr__(self) -> str:
        return (
            f"GilbertElliottChannel(ber_good={self.ber_good:.3e}, "
            f"ber_bad={self.ber_bad:.3e}, p_GB={self.p_GB:.3e}, "
            f"p_BG={self.p_BG:.3e}, mean_BER={self.steady_state_ber():.3e})"
        )


# -----------------------------------------------------------------------------
# Model 3: thermal-drift channel with periodic recalibration
# -----------------------------------------------------------------------------

class ThermalDriftChannel:
    """
    BER grows exponentially with junction-temperature excess above the
    trained operating point.  Periodic recalibration resets the excess.

    Specifically,

        BER(t) = ber0 * exp(alpha_per_K * dT(t))

    where dT(t) grows linearly at rate ``dT_rate_K_per_s`` between
    recalibrations spaced ``t_recal_s`` apart.  The recalibration cycle
    consumes ``t_recal_dead_s`` of dead time during which no flits are sent;
    in this model we charge that dead time at the aggregator layer rather
    than freezing the channel.

    This model captures the failure mode described in Section III.C of the
    survey paper, where a UCIe link trained at cold start gradually drifts
    away from its trained operating point under steady-state workload.

    Parameters
    ----------
    ber0 : float
        BER at the trained operating point (i.e., immediately after the
        last recalibration).
    alpha_per_K : float
        Exponential coefficient mapping temperature excess to BER.
    dT_rate_K_per_s : float
        Rate at which the junction temperature drifts upward between
        recalibrations.
    t_recal_s : float
        Period of the recalibration cycle.
    """

    def __init__(
        self,
        ber0: float,
        alpha_per_K: float = 0.15,
        dT_rate_K_per_s: float = 5.0,
        t_recal_s: float = 1.0,
    ):
        if not (0.0 <= ber0 < 1.0):
            raise ValueError(f"ber0 must lie in [0, 1); got {ber0}")
        if t_recal_s <= 0.0:
            raise ValueError("t_recal_s must be positive")
        self.ber0 = ber0
        self.alpha = alpha_per_K
        self.dT_rate = dT_rate_K_per_s
        self.t_recal = t_recal_s
        self._t = 0.0

    def _ber_at(self, t: float) -> float:
        t_since = t % self.t_recal
        dT = self.dT_rate * t_since
        ber = self.ber0 * np.exp(self.alpha * dT)
        return float(min(ber, 0.5))   # clip at 0.5 just in case

    def flit_error_prob(self, L_flit_bits: int, t: float = 0.0) -> float:
        ber = self._ber_at(t)
        return 1.0 - (1.0 - ber) ** L_flit_bits

    def step(self, dt: float = 1.0) -> ChannelState:
        self._t += dt
        ber = self._ber_at(self._t)
        dT = self.dT_rate * (self._t % self.t_recal)
        return ChannelState(ber=ber, temperature_excess_K=dT, t_seconds=self._t)

    def __repr__(self) -> str:
        return (
            f"ThermalDriftChannel(ber0={self.ber0:.3e}, "
            f"alpha={self.alpha:.3f}/K, dT_rate={self.dT_rate}/s, "
            f"t_recal={self.t_recal}s)"
        )
