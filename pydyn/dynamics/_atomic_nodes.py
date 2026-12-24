"""Capture-safe numerical nodes for built-in atomic operators."""
from inspect import getattr_static
from numbers import Real
from typing import NamedTuple

import cupy as cp
from ..constants import Constants
from .._validation import _validate_positive_real


def berendsen(state, parameters, dof, dt, tau):
    """Preserve the reference power/sum/units and clip-before-sqrt order.

    parameters[1] is the runtime kT uploaded by the native instruction loop.
    A safe denominator prevents invalid arithmetic in the inactive zero-T arm.
    """
    kinetic = .5 * cp.sum(state.local.p**2 / state.local.m[:, None]) * Constants.mv2_to_e
    temperature = 2 * kinetic / (dof * Constants.kB) if dof > 0 else cp.asarray(0.)
    positive = temperature > 0
    denominator = cp.where(positive, temperature, 1.)
    target = parameters[1] / Constants.kB
    squared = 1 + dt / tau * (target / denominator - 1)
    scale = cp.where(positive, cp.sqrt(cp.clip(squared, .9**2, 1.1**2)), 1.)
    state.local.p *= scale
    return kinetic, temperature, positive, denominator, target, squared, scale


def thermal_methods_supported(sim):
    from ..context import _RESIDENT_THERMAL_METHODS
    from ._execution import function
    for context in (sim.context,sim.conditions):
        originals = _RESIDENT_THERMAL_METHODS.get(type(context))
        if originals is None or (function(context.get_temperature),function(context.particle_dof)) != originals:
            return False
    return True


class _ThermalInputs(NamedTuple):
    # Zero is an unused parameter slot for programs without an atomic bath.
    dof: int = 0
    reference: float | None = None
    fallback: str | None = None


def _reference_temperature(source):
    """Use the resolver's zero clock only for an original built-in schedule."""
    from ..schedules import _BUILTIN_SCHEDULE_VALUES
    from ..state import _UNRESOLVED

    method = _BUILTIN_SCHEDULE_VALUES.get(type(source))
    if method is not None and getattr_static(source, 'value_at') is method:
        return method(source, step=0, time=0.)
    return _UNRESOLVED


def thermal_inputs(sim, program):
    """Bind only inputs shared by all original atomic thermostat occurrences."""
    from ..constraints import RemoveCOMMomentum, _RESIDENT_COM_APPLY, _RESIDENT_COM_DOF
    from ..context import _RESIDENT_RESOLVERS
    from ..state import NHThermostatExtension, _UNRESOLVED
    from .ensembles import base, nhc, nvt
    from ._execution import function

    if not thermal_methods_supported(sim):
        return _ThermalInputs(fallback="Custom temperature/DOF semantics retain original execution")
    context = sim.context
    if 'resolve' in vars(context) or function(context.resolve) is not _RESIDENT_RESOLVERS[0]:
        return _ThermalInputs(fallback="Custom context resolution requires Python execution of resolved constraints")

    chains = []
    berendsen_used = False
    for item in program:
        op = item.operator
        if type(op) is nhc.NoseHooverChainThermostatOp and base.original_effects(op):
            if nhc._original_chain_methods(op):
                chains.append(item)
        elif type(op) is nvt.BerendsenTemperatureOp and base.original_effects(op):
            if (op._MIN_SCALE, op._MAX_SCALE) == nvt._COMPILER_BERENDSEN:
                berendsen_used = True
    if not chains and not berendsen_used:
        return _ThermalInputs()
    source = context.target_temp
    if source is None:
        raise ValueError("Atomic thermostat requires target_temp")
    reference = None
    if isinstance(source, Real) and getattr_static(source, 'value_at', None) is None:
        target = _validate_positive_real(source, 'target_temp')
        if chains:
            reference = target
    elif chains:
        reference = _reference_temperature(source)

    fixed = all(type(c) is RemoveCOMMomentum and getattr_static(c, 'apply') is _RESIDENT_COM_APPLY
                and getattr_static(c, 'removed_dof') is _RESIDENT_COM_DOF for c in context.constraints)
    dof = context.particle_dof(sim.state) if fixed else _UNRESOLVED
    # A dynamic field must not hide a conflict in another known field.
    for item in chains:
        op = item.operator
        chain = sim.state.get_extension(op.thermostat_descriptor)
        label = f"Operator {item.source_index}: existing thermostat"
        if type(chain) is not NHThermostatExtension:
            raise ValueError(f"{label} missing or incompatible")
        mismatch = chain._configuration_mismatch(op.t_tau, op.tchain, reference, dof)
        if mismatch:
            raise ValueError(f"{label} configuration mismatch ({mismatch})")
        op._validate_chain_structure(chain)
    if not fixed:
        return _ThermalInputs(fallback="Dynamic particle DOF requires Python thermostat execution")
    if reference is _UNRESOLVED:
        return _ThermalInputs(fallback="Custom reference temperature requires Python thermostat execution")
    return _ThermalInputs(dof, reference)
