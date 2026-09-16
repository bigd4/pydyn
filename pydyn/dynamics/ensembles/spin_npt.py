"""Spin dynamics with NPT (isothermal-isobaric) ensemble.
自旋动力学与NPT（等温等压）系综。
"""
from .base import Ensemble
import cupy as cp
from ...constants import Constants
from .nhc import (
    NoseHooverChainThermostatOp,
    MTTKNPTBarostatOp,
)
from .npt import BoxMomentumOp, MomentumOp, PositionOp, BoxOp
from .spin import SIBSpinOp
from ...context import pressure_from_eVA3
from ...forces.properties import SPIN_TORQUES, VIRIAL


class SpinMTTKNPT(Ensemble):
    """NPT ensemble for magnetic systems with MTTK barostat.
    用于磁性系统的MTTK气压调节器NPT系综。
    """
    def __init__(self, t_tau, barostat, force_evaluator):
        self.force_evaluator = force_evaluator
        self.t_tau = t_tau
        self.barostat = barostat
        self.op_list = [
            (MTTKNPTBarostatOp(barostat), 0.5),
            (NoseHooverChainThermostatOp(t_tau), 0.5),
            (BoxMomentumOp(force_evaluator, barostat), 0.5),
            (MomentumOp(force_evaluator, barostat), 0.5),
            (SIBSpinOp(force_evaluator), 0.5),
            (PositionOp(barostat), 1.0),
            (BoxOp(barostat), 1.0),
            (SIBSpinOp(force_evaluator), 0.5),
            (MomentumOp(force_evaluator, barostat), 0.5),
            (BoxMomentumOp(force_evaluator, barostat), 0.5),
            (NoseHooverChainThermostatOp(t_tau), 0.5),
            (MTTKNPTBarostatOp(barostat), 0.5),
        ]

    def validate_context(self, context):
        """Validate schedule-level barostat requirements."""
        self.barostat.validate_specification(context)

    def get_pressure(self, state, context):
        """Calculate instantaneous pressure from virial.
        从维里定理计算瞬时压力。

        Returns pressure in GPa for reporting.
        / 返回 GPa 单位的压力用于输出。
        """
        stress = self.get_stress(state, context, unit="GPa")
        return float(cp.trace(stress) / 3)

    def get_stress(self, state, context, unit="GPa"):
        """Return the full pressure tensor, positive in compression."""
        results = self.force_evaluator.compute(state, context, properties=[VIRIAL])
        total_virial = results[VIRIAL] + state.kinetic_virial
        conversion = pressure_from_eVA3(1.0, unit)
        return total_virial / state.volume * conversion

    def get_spin_temperature(self, state, context):
        """Calculate effective temperature from spin dynamics.
        从自旋动力学计算有效温度。
        """
        results = self.force_evaluator.compute(
            state, context, properties=[SPIN_TORQUES]
        )
        spin = state.get_extension("spin", required=True)
        B_eff = results[SPIN_TORQUES]
        spin_temp = (
            cp.sum(cp.linalg.norm(cp.cross(spin.spins, B_eff), axis=1) ** 2)
            / cp.sum(spin.spins * B_eff)
            / (2 * Constants.kB)
        )
        return spin_temp
