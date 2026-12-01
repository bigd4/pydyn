"""Dynamics drivers, initializers, ensembles, and operators."""

from importlib import import_module

from .ensembles import __all__ as _ensemble_exports
from .pimd import ESTIMATOR_KEYS as ESTIMATOR_KEYS

_LAZY_EXPORTS = {name: ".ensembles" for name in _ensemble_exports}
_LAZY_EXPORTS.update({
    "Simulation": ".driver",
    "SimulationHook": ".hooks",
    "VelocityInitializer": ".initializer",
    "MaxwellBoltzmannDistribution": ".initializer",
    "TSPINMaxwellBoltzmannDistribution": ".initializer",
    "RingPolymerInitializer": ".pimd",
    "BeadForceEvaluator": ".pimd",
    "PIMDBase": ".pimd",
    "PIMDNVE": ".pimd",
    "PIMDNVT": ".pimd",
    "PIMDNPT": ".pimd",
    "PIMDMTKNPT": ".pimd",
    "PIMDMTKNPH": ".pimd",
    "MTTKNPH": ".ensembles.nph",
    "PILELangevinOp": ".pimd",
    "CentroidDriftOp": ".pimd",
    "BeadKickOp": ".pimd",
    "ModePropagationOp": ".pimd",
    "BZPBarostatOUOp": ".pimd",
    "BZPBarostatKickOp": ".pimd",
    "BZPCentroidCellOp": ".pimd",
    "ScalarRecorder": ".pimd",
    "capture_checkpoint": ".pimd",
    "capture_simulation": ".pimd",
    "capture_simulation_checkpoint": ".pimd",
    "require_signature": ".pimd",
    "matching_signature": ".pimd",
    "build_signature": ".pimd",
    "restore_checkpoint": ".pimd",
    "restore_simulation_checkpoint": ".pimd",
    "save_checkpoint": ".pimd",
    "load_checkpoint": ".pimd",
})

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
