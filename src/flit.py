"""
UCIe flit format definitions.

The six flit formats are taken from UCIe revisions 1.0 - 3.0 [UCIe spec, Sec.
on D2D adapter]. The ``crc_bits_effective`` column gives the realistic CRC
width that protects each flit, after the spec's "combined CRC-and-header
block" has been allocated between sequence/header metadata and the actual CRC
codeword. These widths match Table II of the companion survey paper. The exact
polynomial widths are normative in the UCIe specification.

References
----------
- UCIe Consortium, Universal Chiplet Interconnect Express Specification,
  Rev. 1.0 - 3.0, 2022 - 2025.
- Das Sharma et al., IEEE Trans. Compon. Packag. Manuf. Technol., 12(9), 2022.
- UCIe Consortium, UCIe Protocol Stack Tutorial, Hot Chips 2023.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class FlitFormat:
    """A single UCIe flit format.

    Attributes
    ----------
    name : str
        Short identifier (used as a column key in result tables).
    payload_bytes : int
        Bytes of upper-protocol payload that the flit carries.
    total_bytes : int
        Total flit length on the wire, including header and CRC.
    crc_bits_effective : int
        Realistic CRC width that protects the flit, after the spec's
        combined CRC-and-header block has been allocated between header
        metadata (sequence number, flit-type fields) and the actual CRC
        codeword. The header bytes are NOT part of the CRC codeword.
    description : str
        Human-readable explanation.
    """

    name: str
    payload_bytes: int
    total_bytes: int
    crc_bits_effective: int
    description: str

    @property
    def total_bits(self) -> int:
        return self.total_bytes * 8

    @property
    def payload_bits(self) -> int:
        return self.payload_bytes * 8

    @property
    def header_plus_crc_bytes(self) -> int:
        return self.total_bytes - self.payload_bytes


UCIE_FLIT_FORMATS: dict[str, FlitFormat] = {
    "Fmt1_Raw64B": FlitFormat(
        name="Fmt1_Raw64B",
        payload_bytes=64,
        total_bytes=64,
        crc_bits_effective=0,
        description="Raw 64 B streaming; protocol layer supplies its own protection",
    ),
    "Fmt2_68B": FlitFormat(
        name="Fmt2_68B",
        payload_bytes=64,
        total_bytes=68,
        crc_bits_effective=16,
        description="PCIe non-flit-mode legacy: 64 B payload + 2 B CRC + 2 B header",
    ),
    "Fmt3_256B_EH": FlitFormat(
        name="Fmt3_256B_EH",
        payload_bytes=240,
        total_bytes=256,
        crc_bits_effective=32,
        description="256 B end-header: ~4 B CRC + ~12 B header trails the payload",
    ),
    "Fmt4_256B_SH": FlitFormat(
        name="Fmt4_256B_SH",
        payload_bytes=240,
        total_bytes=256,
        crc_bits_effective=32,
        description="256 B start-header: ~4 B CRC + ~12 B header leads the payload",
    ),
    "Fmt5_256B_LO": FlitFormat(
        name="Fmt5_256B_LO",
        payload_bytes=236,
        total_bytes=256,
        crc_bits_effective=64,
        description="256 B latency-optimized: wider ~8 B CRC inside the 20 B CRC+header block",
    ),
    "Fmt6_256B_LOO": FlitFormat(
        name="Fmt6_256B_LOO",
        payload_bytes=250,
        total_bytes=256,
        crc_bits_effective=16,
        description="256 B latency-optimized + optional bytes: narrow CRC; protocol layer protects",
    ),
}


def get_format(name: str) -> FlitFormat:
    """Look up a flit format by its short identifier."""
    if name not in UCIE_FLIT_FORMATS:
        raise KeyError(
            f"Unknown UCIe flit format: {name!r}. "
            f"Valid names: {sorted(UCIE_FLIT_FORMATS)}"
        )
    return UCIE_FLIT_FORMATS[name]
