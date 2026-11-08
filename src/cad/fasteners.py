"""Metric fastener sizes a hole can be made for, M2 to M12.

Clearance holes are ISO 273 (fine / medium / coarse series, here ``close`` /
``normal`` / ``loose``), and tap drills are the usual ones for ISO coarse
threads. Counterbores seat an ISO 4762 socket head cap screw (diameters after
DIN 974-1, depth the head height plus 0.4 mm); countersinks are 90 degrees,
sized to the ISO 10642 head. The counterbore and countersink values are
defaults, not a substitute for the screw's data sheet: every one can be
overridden on the hole.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Size = Literal["M2", "M2.5", "M3", "M4", "M5", "M6", "M8", "M10", "M12"]
Fit = Literal["close", "normal", "loose", "tap"]


@dataclass(frozen=True)
class Fastener:
    nominal: float  # thread diameter, mm
    clearance: dict[str, float]  # ISO 273, by fit
    tap_drill: float
    cbore_diameter: float
    head_height: float  # ISO 4762 k = d
    csk_diameter: float  # head diameter at the surface, 90 degrees


FASTENERS: dict[str, Fastener] = {
    "M2": Fastener(
        2.0, {"close": 2.2, "normal": 2.4, "loose": 2.6}, 1.6, 4.4, 2.0, 4.4
    ),
    "M2.5": Fastener(
        2.5, {"close": 2.7, "normal": 2.9, "loose": 3.1}, 2.05, 5.5, 2.5, 5.5
    ),
    "M3": Fastener(
        3.0, {"close": 3.2, "normal": 3.4, "loose": 3.6}, 2.5, 6.5, 3.0, 6.72
    ),
    "M4": Fastener(
        4.0, {"close": 4.3, "normal": 4.5, "loose": 4.8}, 3.3, 8.0, 4.0, 8.96
    ),
    "M5": Fastener(
        5.0, {"close": 5.3, "normal": 5.5, "loose": 5.8}, 4.2, 10.0, 5.0, 11.2
    ),
    "M6": Fastener(
        6.0, {"close": 6.4, "normal": 6.6, "loose": 7.0}, 5.0, 11.0, 6.0, 13.44
    ),
    "M8": Fastener(
        8.0, {"close": 8.4, "normal": 9.0, "loose": 10.0}, 6.8, 15.0, 8.0, 17.92
    ),
    "M10": Fastener(
        10.0, {"close": 10.5, "normal": 11.0, "loose": 12.0}, 8.5, 18.0, 10.0, 22.4
    ),
    "M12": Fastener(
        12.0, {"close": 13.0, "normal": 13.5, "loose": 14.5}, 10.2, 20.0, 12.0, 26.88
    ),
}
SIZES: tuple[str, ...] = tuple(FASTENERS)

CBORE_ALLOWANCE = 0.4  # mm below the surface beyond the head height


def hole_diameter(size: str, fit: str) -> float:
    """The drilled diameter for a screw size and fit."""
    fastener = FASTENERS[size]
    return fastener.tap_drill if fit == "tap" else fastener.clearance[fit]


def counterbore(size: str) -> tuple[float, float]:
    """Default counterbore (diameter, depth) for an ISO 4762 screw of this size."""
    fastener = FASTENERS[size]
    return fastener.cbore_diameter, fastener.head_height + CBORE_ALLOWANCE


def countersink_diameter(size: str) -> float:
    """Default 90-degree countersink diameter at the surface."""
    return FASTENERS[size].csk_diameter
