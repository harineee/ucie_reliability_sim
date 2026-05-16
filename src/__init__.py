"""
ucie_reliability_sim
====================

Event-level reliability simulator for UCIe die-to-die interconnects.

Five composable blocks:

    channel.py        - uniform / Gilbert-Elliott / thermal-drift channel models
    flit.py           - UCIe flit formats (Fmt1..Fmt6) and CRC widths
    crc / analytical  - closed-form retry and undetected-error bounds
    lane_repair.py    - permanent-defect injection and spare-lane remapping
    fec.py            - optional Reed-Solomon overlay
    retry.py          - event-level retry/replay loop
    aggregator.py     - sweep drivers and metric collection

The package is intentionally NOT bit-level. At UCIe BERs of 1e-12 to 1e-15,
bit-by-bit Monte Carlo is intractable. We instead sample a Bernoulli
flit-error event per flit using p_err = 1 - (1 - BER)**L_flit, which is the
correct event-level reduction for an i.i.d. channel and an upper bound for
bursty channels conditioned on the current channel state.
"""

from .flit import UCIE_FLIT_FORMATS, FlitFormat
from .channel import (
    UniformChannel,
    GilbertElliottChannel,
    ThermalDriftChannel,
    ChannelState,
)
from .analytical import (
    retry_probability,
    undetected_error_bound,
    burst_detection_certainty,
)
from .lane_repair import link_survival_prob, mc_link_survival
from .fec import rs_residual_flit_error, rs_correction_capability
from .retry import SimConfig, SimResult, simulate
from .aggregator import sweep_ber, sweep_spare_lanes, sweep_crc_widths

__version__ = "1.0.0"
__all__ = [
    "UCIE_FLIT_FORMATS",
    "FlitFormat",
    "UniformChannel",
    "GilbertElliottChannel",
    "ThermalDriftChannel",
    "ChannelState",
    "retry_probability",
    "undetected_error_bound",
    "burst_detection_certainty",
    "link_survival_prob",
    "mc_link_survival",
    "rs_residual_flit_error",
    "rs_correction_capability",
    "SimConfig",
    "SimResult",
    "simulate",
    "sweep_ber",
    "sweep_spare_lanes",
    "sweep_crc_widths",
]
