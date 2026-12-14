"""Coupled spin-lattice dynamics in the NVT ensemble."""

from .base import Ensemble, MomentumOp, PositionOp
from .nhc import NoseHooverChainThermostatOp
from .spin import SIBSpinOp


class SpinNVTNoseHoover(Ensemble):
    """Nose-Hoover-chain lattice dynamics coupled to stochastic LLG spins."""

    def __init__(self, t_tau, force_evaluator, alpha_t=0.1):
        self.t_tau = t_tau
        self.alpha_t = alpha_t
        self.force_evaluator = force_evaluator
        self.op_list = [
            (NoseHooverChainThermostatOp(t_tau), 0.5),
            (MomentumOp(force_evaluator), 0.5),
            (SIBSpinOp(force_evaluator, alpha_t), 0.5),
            (PositionOp(), 1.0),
            (SIBSpinOp(force_evaluator, alpha_t), 0.5),
            (MomentumOp(force_evaluator), 0.5),
            (NoseHooverChainThermostatOp(t_tau), 0.5),
        ]
