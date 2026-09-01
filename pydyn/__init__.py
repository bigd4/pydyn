"""PyDyn - Molecular Dynamics Simulation Package.

PyDyn is a high-performance molecular dynamics simulation package built with
CuPy for GPU acceleration. It provides various ensemble methods, force models,
and analysis tools for simulating molecular systems.

PyDyn - 分子动力学模拟软件包。

PyDyn 是一个基于 CuPy 的高性能分子动力学模拟软件包，支持 GPU 加速。
它提供了多种系综方法、力场模型和分析工具，用于模拟分子系统。
"""

from importlib import import_module

__version__ = "0.1.0"

_LAZY_EXPORTS = {
    # Core classes
    "Simulation": ".simulation",
    "State": ".state",
    "SimulationContext": ".context",
    "ResolvedSimulationContext": ".context",
    "TargetStress": ".context",
    "Constant": ".schedules",
    "LinearRamp": ".schedules",
    "PiecewiseConstant": ".schedules",
    # Ensemble classes
    "Ensemble": ".ensembles.base",
    "Operator": ".ensembles.base",
    "PositionOp": ".ensembles.base",
    "MomentumOp": ".ensembles.base",
    "NVTBerendsen": ".ensembles.nvt",
    "NVTNoseHoover": ".ensembles.nvt",
    "MTTKNPT": ".ensembles.npt",
    "BarostatConfig": ".ensembles.barostat",
    "NoseHooverChainThermostatOp": ".ensembles.nhc",
    "MTTKNPTBarostatOp": ".ensembles.nhc",
    "SpinLLG": ".ensembles.spin",
    "SpinNVTNoseHoover": ".ensembles.spin_nvt",
    "SpinMTTKNPT": ".ensembles.spin_npt",
    "VelocityVerlet": ".ensembles.verlet",
    # Force routing and model classes
    "ForceModel": ".forces.base",
    "TorchMLForceModel": ".forces.ml",
    "ForceEvaluator": ".forces.evaluator",
    "ForceRegistry": ".forces.evaluator",
    "FORCES": ".forces.properties",
    "VIRIAL": ".forces.properties",
    "POTENTIAL_ENERGY": ".forces.properties",
    "SPIN_TORQUES": ".forces.properties",
    "MAGNETIC_ENERGY": ".forces.properties",
    "DYNAMIC_PROPERTIES": ".forces.properties",
    "ENERGY_PROPERTIES": ".forces.properties",
    "EMTForceModel": ".forces.emt_force",
    "MiaoForceModel": ".forces.hotpp_force",
    # Observer classes
    "Observer": ".observers",
    "TableLogger": ".observers",
    "ConsoleLogger": ".observers",
    "HistoryRecorder": ".observers",
    "StateValidator": ".observers",
    "TrajectoryWriter": ".observers",
    "CheckpointWriter": ".observers",
    # Minimization classes
    "DOFAdapter": ".minimize",
    "AtomDOF": ".minimize",
    "CellDOF": ".minimize",
    "SpinDOF": ".minimize",
    "CompositeDOF": ".minimize",
    "FIRE": ".minimize",
    "Minimization": ".minimize",
}


def __getattr__(name):
    """Load public API objects only when they are requested."""
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Simulation",
    "State",
    "SimulationContext",
    "ResolvedSimulationContext",
    "TargetStress",
    "Constant",
    "LinearRamp",
    "PiecewiseConstant",
    "Ensemble",
    "Operator",
    "PositionOp",
    "MomentumOp",
    "NVTBerendsen",
    "NVTNoseHoover",
    "MTTKNPT",
    "BarostatConfig",
    "NoseHooverChainThermostatOp",
    "MTTKNPTBarostatOp",
    "SpinLLG",
    "SpinNVTNoseHoover",
    "SpinMTTKNPT",
    "VelocityVerlet",
    "ForceModel",
    "TorchMLForceModel",
    "ForceEvaluator",
    "ForceRegistry",
    "FORCES",
    "VIRIAL",
    "POTENTIAL_ENERGY",
    "SPIN_TORQUES",
    "MAGNETIC_ENERGY",
    "DYNAMIC_PROPERTIES",
    "ENERGY_PROPERTIES",
    "EMTForceModel",
    "MiaoForceModel",
    "Observer",
    "TableLogger",
    "ConsoleLogger",
    "HistoryRecorder",
    "StateValidator",
    "TrajectoryWriter",
    "CheckpointWriter",
    "DOFAdapter",
    "AtomDOF",
    "CellDOF",
    "SpinDOF",
    "CompositeDOF",
    "FIRE",
    "Minimization",
]
