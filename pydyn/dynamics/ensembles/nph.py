"""Classical MTK constant-pressure dynamics with a thermostatted piston."""

import math

import cupy as cp

from ..._validation import _validate_positive_real
from ...constants import Constants
from ...forces.properties import POTENTIAL_ENERGY
from .barostat import active_stress_is_static
from .barostat_work import external_work_energy, validate_pressure_binding
from .base import _CONTRACT
from .nhc import MTTKNPTBarostatOp
from .npt import (
    BoxMomentumOp,
    BoxOp,
    MomentumOp,
    PositionOp,
    _MTTKPressureEnsemble,
)

__all__ = ["MTTKNPH"]


class _NPHBarostatOp(MTTKNPTBarostatOp):
    reads = ("system.periodicity", "system.cell", "mttk_barostat")

    def check_entry(self, state, context, *, allow_new_piston=False, previous=None):
        self.config.validate_specification(context, defer_custom=True)
        self.config.validate_coupled_targets(context.target_stress)
        self.config.validate(state, context)

        piston = state.get_extension("mttk_barostat", required=not allow_new_piston)
        if piston is None:
            reference = getattr(context, "reference_target_temp", None)
            _validate_positive_real(
                context.target_temp if reference is None else reference, "piston reference temperature"
            )
        else:
            self._check_piston_metadata(piston)
            validate_pressure_binding(piston, context if previous is None else previous,
                                      self.config.components)
        if (context.target_temp is None or not math.isfinite(context.target_temp)
                or context.target_temp < 0):
            raise ValueError("Live piston temperature must be finite and nonnegative")

    def extend_state(self, state, context):
        self.check_entry(state, context, allow_new_piston=True)
        super().extend_state(state, context)

    def apply(self, state, context, dt):
        self.check_entry(state, context)
        super().apply(state, context, dt)


# Inspect the NPH chain without registering it for native NPT lowering.
_NPH_BOUNDARY_ORIGINALS = {
    name: getattr(_NPHBarostatOp, name)
    for name in (*_CONTRACT, "check_entry", "_integrate_step", "_integrate_p_xi_j")
}


class MTTKNPH(_MTTKPressureEnsemble):
    """Classical NPH with an MTK piston and its Nosé–Hoover chain.

    The reference temperature sets the inertia of a new piston. Particle
    momenta evolve without a thermostat, including when initially at rest.
    """

    def __init__(self, barostat, force_evaluator):
        self.force_evaluator = force_evaluator
        self.barostat = barostat
        self.barostat_op = _NPHBarostatOp(barostat)
        box_momentum = BoxMomentumOp(force_evaluator, barostat)
        momentum = MomentumOp(force_evaluator, barostat)
        self.op_list = [
            (self.barostat_op, 0.5),
            (box_momentum, 0.5),
            (momentum, 0.5),
            (PositionOp(barostat), 1.0),
            (BoxOp(barostat), 1.0),
            (momentum, 0.5),
            (box_momentum, 0.5),
            (self.barostat_op, 0.5),
        ]

    def check_initial_entry(self, state, context):
        """Validate a copied piston or the conditions for creating one."""
        self.barostat_op.check_entry(state, context, allow_new_piston=True)

    def check_step_entry(self, state, context, *, previous=None):
        """Require a compatible bound piston before the first write of each step."""
        self.barostat_op.check_entry(state, context, previous=previous)

    def get_conserved_energy(self, state, context):
        """Return the static extended enthalpy in eV, relative to reference-cell work."""
        if (not context.target_temp_is_static
                or not active_stress_is_static(context, self.barostat.components)):
            return None
        self.check_step_entry(state, context)
        piston = state.get_extension("mttk_barostat", required=True)
        kT = Constants.kB * context.target_temp
        packet = self.force_evaluator.compute(state, context, properties=[POTENTIAL_ENERGY])
        return float(
            packet[POTENTIAL_ENERGY] + state.kinetic_energy
            + cp.sum(piston.p_xi**2 / piston.R) / 2
            + piston.pressure_dof * kT * piston.xi[0]
            + kT * cp.sum(piston.xi[1:])
            + cp.sum(piston.box_p**2 / piston.W) / 2
            + external_work_energy(piston.static_external_work(), state.box)
        )
