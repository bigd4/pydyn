"""Compatibility imports for ring-polymer math and estimators."""

from .pimd.estimators import kinetic_cv, kinetic_primitive, kinetic_virial, stress_cv
from .pimd.ringpolymer import (
    _array_module,
    _broadcast_mass,
    _validate_modes,
    _validate_temperature,
    bead_to_mode,
    build_mode_matrix,
    mode_frequencies,
    mode_kinetic_energy,
    mode_lambdas,
    mode_to_bead,
    sample_modes,
    spring_energy,
    spring_forces,
    validate_bead_count,
    validate_mass,
)
from .pimd.ringpolymer import __all__ as __all__
