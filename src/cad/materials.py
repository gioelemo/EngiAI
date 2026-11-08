"""Materials a part can be made of: density for its mass, stiffness for later checks.

Typical values, for an estimate; the supplier's data sheet decides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MaterialName = Literal[
    "PLA", "PETG", "ABS", "PA12", "Al6061", "steel", "SS304", "Ti6Al4V"
]


@dataclass(frozen=True)
class Material:
    label: str
    density_g_cm3: float
    youngs_modulus_mpa: float


MATERIALS: dict[str, Material] = {
    "PLA": Material("PLA", 1.24, 3500),
    "PETG": Material("PETG", 1.27, 2100),
    "ABS": Material("ABS", 1.04, 2300),
    "PA12": Material("Nylon PA12", 1.01, 1700),
    "Al6061": Material("Aluminium 6061", 2.70, 69000),
    "steel": Material("Structural steel", 7.85, 210000),
    "SS304": Material("Stainless steel 304", 8.00, 193000),
    "Ti6Al4V": Material("Titanium Ti-6Al-4V", 4.43, 114000),
}


def mass_g(volume_mm3: float, material: str) -> float:
    """Mass in grams of ``volume_mm3`` of this material."""
    return volume_mm3 / 1000.0 * MATERIALS[material].density_g_cm3
