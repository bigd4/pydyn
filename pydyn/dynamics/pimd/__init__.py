"""Path-integral molecular dynamics ensembles, operators and restart tools."""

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
    "PIMDNPT": ".ensembles",
    "PIMDMTKNPT": ".mtk",
    "PIMDMTKNPH": ".mtk",
    "CentroidDriftOp": ".operators",
    "BeadKickOp": ".operators",
    "ModePropagationOp": ".operators",
    "PILELangevinOp": ".operators",
    "BZPBarostatOUOp": ".operators",
    "BZPBarostatKickOp": ".operators",
    "BZPCentroidCellOp": ".operators",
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
    "ScalarRecorder": ".record",
    "RECORDABLE": ".record",
    "DEFAULT_FIELDS": ".record",
    "compare_trajectories": ".verify",
    "relative_gap": ".verify",
    "capture": ".checkpoint",
    "capture_checkpoint": ".checkpoint",
    "capture_simulation": ".checkpoint",
    "capture_simulation_checkpoint": ".checkpoint",
    "compare_bias_signature": ".checkpoint",
    "load": ".checkpoint",
    "load_checkpoint": ".checkpoint",
    "require_signature": ".checkpoint",
    "restore": ".checkpoint",
    "restore_checkpoint": ".checkpoint",
    "restore_simulation": ".checkpoint",
    "restore_simulation_checkpoint": ".checkpoint",
    "save": ".checkpoint",
    "save_checkpoint": ".checkpoint",
    "validate": ".checkpoint",
    "build_signature": ".signature",
    "matching_signature": ".signature",
    "operator_identity": ".signature",
    "operator_identities": ".signature",
    "provider_fingerprint": ".signature",
    "provider_routes": ".signature",
    "require_supported_components": ".signature",
}

__all__ = [*_LAZY_EXPORTS, "ESTIMATOR_KEYS"]


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
