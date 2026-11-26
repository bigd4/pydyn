"""Dynamics drivers, initializers, ensembles, and operators."""

from importlib import import_module

from .ensembles import __all__ as _ensemble_exports

_LAZY_EXPORTS = {name: ".ensembles" for name in _ensemble_exports}
_LAZY_EXPORTS.update({
    "Simulation": ".driver",
    "SimulationHook": ".hooks",
    "VelocityInitializer": ".initializer",
    "MaxwellBoltzmannDistribution": ".initializer",
    "TSPINMaxwellBoltzmannDistribution": ".initializer",
    # Path-integral molecular dynamics.  Exported here so a user never has to
    # reach into pydyn.dynamics.ensembles.pimd or construct operators by hand.
    # 路径积分分子动力学。在此导出，使用户不必深入 ensembles.pimd 或手工拼装算子。
    "RingPolymerInitializer": ".initializer",
    "BeadForceEvaluator": ".beadforce",
    "PIMDBase": ".ensembles.pimd",
    "PIMDNVE": ".ensembles.pimd",
    "PIMDNVT": ".ensembles.pimd",
    "PIMDNPT": ".ensembles.pimd",
    "PIMDMTKNPT": ".ensembles.pimd_mtk",
    "PIMDMTKNPH": ".ensembles.pimd_mtk",
    "MTTKNPH": ".ensembles.nph",
    "PILELangevinOp": ".ensembles.pimd",
    "CentroidDriftOp": ".ensembles.pimd",
    "BeadKickOp": ".ensembles.pimd",
    "ModePropagationOp": ".ensembles.pimd",
    "BZPBarostatOUOp": ".ensembles.pimd",
    "BZPBarostatKickOp": ".ensembles.pimd",
    "BZPCentroidCellOp": ".ensembles.pimd",
    "ScalarRecorder": ".pimd_record",
    "capture_checkpoint": ".pimd_checkpoint",
    "capture_simulation": ".pimd_checkpoint",
    "capture_simulation_checkpoint": ".pimd_checkpoint",
    "require_signature": ".pimd_checkpoint",
    "matching_signature": ".pimd_signature",
    "build_signature": ".pimd_signature",
    "restore_checkpoint": ".pimd_checkpoint",
    "restore_simulation_checkpoint": ".pimd_checkpoint",
    "save_checkpoint": ".pimd_checkpoint",
    "load_checkpoint": ".pimd_checkpoint",
})

#: Estimator names returned by ``PIMDBase.get_estimators``.
#: ``PIMDBase.get_estimators`` 返回的估计量名称。
ESTIMATOR_KEYS = (
    "K_cv", "K_prim", "K_vir", "p_cv", "p_prim", "V_spring",
)

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
