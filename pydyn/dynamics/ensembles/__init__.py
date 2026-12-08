"""Ensemble classes for molecular dynamics simulations.

The base operator/ensemble classes are lightweight and exported eagerly.
Concrete ensemble implementations are loaded on demand to avoid importing
CuPy-backed state and thermostat modules during lightweight package imports.

系综类模块。

基础 operator/ensemble 类是轻量的，会立即导出。具体系综实现按需加载，
避免轻量导入时加载依赖 CuPy 的状态和恒温器模块。
"""

from importlib import import_module

from .base import Ensemble, Operator, PositionOp, MomentumOp

_LAZY_EXPORTS = {
    "NVTBerendsen": ".nvt",
    "NVTNoseHoover": ".nvt",
    "BerendsenTemperatureOp": ".nvt",
    "MTTKNPH": ".nph",
    "MTTKNPT": ".npt",
    "BarostatConfig": ".barostat",
    "BoxOp": ".npt",
    "BoxMomentumOp": ".npt",
    "NoseHooverChainThermostatOp": ".nhc",
    "TSPINNoseHooverChainThermostatOp": ".nhc",
    "MTTKNPTBarostatOp": ".nhc",
    "SpinLLG": ".spin",
    "SIBSpinOp": ".spin",
    "SpinNVTNoseHoover": ".spin_nvt",
    "SpinMTTKNPT": ".spin_npt",
    "TSPINKickOp": ".tspin",
    "TSPINDriftOp": ".tspin",
    "TSPINNVE": ".tspin",
    "TSPINNVT": ".tspin",
    "VelocityVerlet": ".verlet",
    "OptimizedVelocityVerlet": ".optimized_verlet",
}


def __getattr__(name):
    """Load concrete ensemble implementations only when requested."""
    if name in _LAZY_EXPORTS:
        module = import_module(_LAZY_EXPORTS[name], __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "Ensemble",
    "Operator",
    "PositionOp",
    "MomentumOp",
    "NVTBerendsen",
    "NVTNoseHoover",
    "BerendsenTemperatureOp",
    "MTTKNPH",
    "MTTKNPT",
    "BarostatConfig",
    "BoxOp",
    "BoxMomentumOp",
    "NoseHooverChainThermostatOp",
    "TSPINNoseHooverChainThermostatOp",
    "MTTKNPTBarostatOp",
    "SpinLLG",
    "SIBSpinOp",
    "SpinNVTNoseHoover",
    "SpinMTTKNPT",
    "TSPINKickOp",
    "TSPINDriftOp",
    "TSPINNVE",
    "TSPINNVT",
    "VelocityVerlet",
    "OptimizedVelocityVerlet",
]
