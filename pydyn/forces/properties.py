"""Canonical force property names.
规范力场 property 名称。
"""

FORCES = "forces"
VIRIAL = "virial"
POTENTIAL_ENERGY = "potential_energy"
SPIN_TORQUES = "spin_torques"
MAGNETIC_FORCES = "magnetic_forces"
MAGNETIC_ENERGY = "magnetic_energy"

DYNAMIC_PROPERTIES = (FORCES, VIRIAL, SPIN_TORQUES, MAGNETIC_FORCES)
ENERGY_PROPERTIES = (POTENTIAL_ENERGY, MAGNETIC_ENERGY)
