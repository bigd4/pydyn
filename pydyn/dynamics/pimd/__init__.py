"""Path-integral molecular dynamics ensembles, operators and estimators."""

from importlib import import_module

#: Scalar estimator names returned by PIMDBase.get_estimators.
ESTIMATOR_KEYS = ("K_cv", "K_prim", "K_vir", "p_cv", "p_prim", "V_spring")

_LAZY_EXPORTS = {
    "RingPolymerExtension": "...state",
    "RingPolymerInitializer": ".initializer",
    "BeadView": ".beadforce",
    "BeadForcePacket": ".beadforce",
    "BeadForceEvaluator": ".beadforce",
    "PIMDBase": ".ensembles",
    "PIMDNVE": ".ensembles",
    "PIMDNVT": ".ensembles",
    "PIMDMTKNPH": ".mtk",
    "PIMDMTKNPT": ".mtk",
    "CentroidDriftOp": ".operators",
    "BeadKickOp": ".operators",
    "ModePropagationOp": ".operators",
    "PILELangevinOp": ".operators",
    "build_mode_matrix": ".ringpolymer",
    "mode_lambdas": ".ringpolymer",
    "mode_frequencies": ".ringpolymer",
    "bead_to_mode": ".ringpolymer",
    "mode_to_bead": ".ringpolymer",
    "spring_energy": ".ringpolymer",
    "spring_forces": ".ringpolymer",
    "mode_kinetic_energy": ".ringpolymer",
    "sample_modes": ".ringpolymer",
    "validate_bead_count": ".ringpolymer",
    "validate_mass": ".ringpolymer",
    "kinetic_cv": ".estimators",
    "kinetic_virial": ".estimators",
    "kinetic_primitive": ".estimators",
    "stress_cv": ".estimators",
}

__all__ = [*_LAZY_EXPORTS, "ESTIMATOR_KEYS"]


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
