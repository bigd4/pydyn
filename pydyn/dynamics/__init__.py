"""Dynamics drivers, initializers, ensembles, and operators."""

from importlib import import_module

from ..forces.planning import operator_effects
from .ensembles import __all__ as _ensemble_exports

_LAZY_EXPORTS = {name: ".ensembles" for name in _ensemble_exports}
_LAZY_EXPORTS.update({
    "Simulation": ".driver",
    "SimulationHook": ".hooks",
    "StepCandidate": ".hooks",
    "VelocityInitializer": ".initializer",
    "MaxwellBoltzmannDistribution": ".initializer",
    "TSPINMaxwellBoltzmannDistribution": ".initializer",
    "RingPolymerInitializer": ".pimd",
    "BeadForceEvaluator": ".pimd",
    "PIMDBase": ".pimd",
    "PIMDNVE": ".pimd",
    "PIMDNVT": ".pimd",
    "PIMDMTKNPH": ".pimd",
    "PIMDMTKNPT": ".pimd",
    "BeadKickOp": ".pimd",
    "CentroidDriftOp": ".pimd",
    "ModePropagationOp": ".pimd",
    "PILELangevinOp": ".pimd",
    "ESTIMATOR_KEYS": ".pimd",
})

__all__ = [*_LAZY_EXPORTS, "operator_effects"]


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
