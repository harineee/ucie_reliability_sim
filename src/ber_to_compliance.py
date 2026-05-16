"""
Mapping between voltage-transfer-function (VTF) compliance margin and BER.

The companion paper's Eq. (1) gives the link BER as ``Q(V_eye / (2 sigma_n))``.
The published thermal-aware UCIe data (Park et al., ECTC 2024 -- ref [b13])
report results in *VTF compliance margin* (dB) rather than BER.  This
module makes the mapping explicit so thermal-drift figures can be derived
from compliance data rather than from a hand-tuned BER coefficient.

Definitions
-----------
``V_eye``        Vertical eye opening after equalization (V).
``sigma_n``      RMS noise at the slicer, including thermal, jitter,
                 crosstalk, and PSIJ contributions (V).
``SNR``          Signal-to-noise ratio at the slicer:  V_eye / sigma_n.
``Margin_dB``    Excess SNR above the compliance threshold, in decibels:
                 20*log10(SNR / SNR_thr).  The compliance threshold
                 SNR_thr is the SNR at which BER hits the compliance
                 target (commonly 1e-12 for UCIe 3.0).

BER from margin
---------------
For NRZ signalling (UCIe at every data rate):

    BER  =  Q(V_eye / (2 sigma_n))  =  Q(SNR / 2)

Combining,

    BER  =  Q( SNR_thr * 10^(Margin_dB / 20) / 2 )

so a tighter compliance margin translates to an *exponentially* lower
BER through the Q-function.  Thermal drift erodes ``V_eye`` (the eye
closes), which moves the operating point left along this curve.

This module exposes both directions:

* ``ber_from_margin(margin_dB)``  -- forward map
* ``margin_from_ber(ber)``        -- inverse map

and a thermal-drift trace generator that operates in the *margin*
domain (where the spec actually measures) and emits a BER trace.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erfc


def q_function(x: float | np.ndarray) -> float | np.ndarray:
    """Gaussian Q-function:  Q(x) = 0.5 * erfc(x / sqrt(2)).

    Numerically stable for x up to ~38 (below the float64 underflow).
    """
    return 0.5 * erfc(x / np.sqrt(2.0))


def snr_threshold_for_ber(ber_target: float, modulation: str = "nrz") -> float:
    """SNR (linear) at which the BER hits ``ber_target``.

    For NRZ this inverts Q(SNR/2) = BER, giving SNR = 2 * Q^{-1}(BER).
    Implemented numerically via a monotone search over Q.
    """
    if modulation != "nrz":
        raise NotImplementedError(
            "Only NRZ is implemented; PAM-4 mapping is provided in the "
            "ber_pam4 helper."
        )
    # Bisection over Q(SNR/2) is decreasing in SNR.
    lo, hi = 0.0, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if q_function(mid / 2.0) > ber_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ber_from_snr(snr_linear: float | np.ndarray) -> float | np.ndarray:
    """BER given a linear SNR for NRZ."""
    return q_function(np.asarray(snr_linear) / 2.0)


def ber_from_margin(
    margin_dB: float | np.ndarray, ber_compliance: float = 1e-12,
) -> float | np.ndarray:
    """BER given compliance margin in dB.

    ``ber_compliance`` is the BER at which compliance is declared (1e-12
    for UCIe 3.0 @ 64 GT/s).  At ``margin_dB = 0`` the link sits exactly
    at compliance; positive margin means cleaner.
    """
    snr_thr = snr_threshold_for_ber(ber_compliance)
    snr = snr_thr * 10.0 ** (np.asarray(margin_dB) / 20.0)
    return ber_from_snr(snr)


def margin_from_ber(
    ber: float | np.ndarray, ber_compliance: float = 1e-12,
) -> float | np.ndarray:
    """Inverse map: compliance margin (dB) given a current BER."""
    snr_thr = snr_threshold_for_ber(ber_compliance)
    # SNR_eff so that Q(SNR_eff / 2) = ber
    ber_arr = np.asarray(ber)
    if ber_arr.ndim == 0:
        snr_eff = 2.0 * np.sqrt(2.0) * inv_erfc(2.0 * float(ber_arr))
    else:
        snr_eff = np.array([
            2.0 * np.sqrt(2.0) * inv_erfc(2.0 * float(b))
            for b in ber_arr
        ])
    return 20.0 * np.log10(snr_eff / snr_thr)


def inv_erfc(y: float) -> float:
    """Inverse complementary error function via bisection.

    ``erfc`` is decreasing on [0, inf); inverse maps y in (0, 2] to x in
    [0, ~38].  Sufficient for our floating-point range.
    """
    from scipy.special import erfcinv
    return float(erfcinv(y))


# ---------------------------------------------------------------------------
# Thermal-drift trace generator working in the margin domain
# ---------------------------------------------------------------------------

@dataclass
class ThermalProfile:
    """Parameters of a thermal-drift trace.

    Used by the fig_e / fig_j scripts.  All times in seconds.
    """

    margin_dB_initial: float = 5.0
    drift_dB_per_K: float = 0.20    # how much compliance margin loses per K
    dT_dt_K_per_s: float = 3.0      # warm-up rate
    duration_s: float = 5.0
    n_samples: int = 500
    recal_interval_s: float = 1.0
    ber_compliance: float = 1e-12


def thermal_margin_trace(profile: ThermalProfile) -> tuple[np.ndarray,
                                                            np.ndarray]:
    """Margin (dB) vs time, with recalibration events.

    At each recalibration event the margin snaps back to its initial value
    (representing a tap retune).  Between events, it decays linearly with
    junction temperature.  Returns (t, margin_dB).
    """
    t = np.linspace(0.0, profile.duration_s, profile.n_samples)
    margin = np.zeros_like(t)
    for i, ti in enumerate(t):
        if profile.recal_interval_s > 0:
            t_since_recal = ti % profile.recal_interval_s
        else:
            t_since_recal = ti
        dT = profile.dT_dt_K_per_s * t_since_recal
        margin[i] = (profile.margin_dB_initial
                     - profile.drift_dB_per_K * dT)
    return t, margin


def thermal_ber_trace(profile: ThermalProfile) -> tuple[np.ndarray,
                                                         np.ndarray]:
    """BER vs time, derived from the margin trace above.

    This is the spec-grounded replacement for the earlier hand-tuned
    exponential drift in ``src/channel.py``.
    """
    t, margin_dB = thermal_margin_trace(profile)
    ber = ber_from_margin(margin_dB,
                          ber_compliance=profile.ber_compliance)
    return t, ber
