"""Capture-safe numerical nodes for built-in atomic operators."""
from inspect import getattr_static
from numbers import Real
from typing import NamedTuple

import cupy as cp
from ..constants import Constants
from ..state import NHThermostatExtension, _UNRESOLVED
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


def _mass_reference(sim, needs_reference):
    """Validate the coming target independently of the zero-clock mass reference."""
    from ..schedules import _BUILTIN_SCHEDULE_VALUES

    source = getattr_static(sim.context, 'target_temp', _UNRESOLVED)
    if source is None:
        raise ValueError("Atomic thermostat requires target_temp")
    method = _BUILTIN_SCHEDULE_VALUES.get(type(source))
    if method is not None and getattr_static(source, 'value_at') is method:
        current = method(source, step=sim.step_count, time=sim.time)
        _validate_positive_real(current, 'target_temp')
        return method(source, step=0, time=0.) if needs_reference else None
    if isinstance(source, Real) and getattr_static(source, 'value_at', None) is None:
        current = _validate_positive_real(source, 'target_temp')
        return current if needs_reference else None
    return _UNRESOLVED if needs_reference else None


def _fixed_dof(sim):
    from ..constraints import RemoveCOMMomentum, _RESIDENT_COM_APPLY, _RESIDENT_COM_DOF
    from ..context import particle_dof

    constraints = getattr_static(sim.context, 'constraints', None)
    if type(constraints) in (list, tuple) and all(
        type(c) is RemoveCOMMomentum and getattr_static(c, 'apply') is _RESIDENT_COM_APPLY
        and getattr_static(c, 'removed_dof') is _RESIDENT_COM_DOF for c in constraints
    ):
        return particle_dof(sim.state, constraints)
    return _UNRESOLVED


def thermal_inputs(sim, program):
    """Check known inputs first, then decide whether device capture is safe."""
    from ..context import _RESIDENT_RESOLVERS, _RESIDENT_THERMAL_METHODS, ResolvedSimulationContext
    from .ensembles import base, nhc, nvt

    context = sim.context
    original = (getattr_static(context, 'resolve') is _RESIDENT_RESOLVERS[0]
                and type(context).__getattribute__ is object.__getattribute__)
    fallback = None
    if not original:
        fallback = "Custom context resolution requires Python execution of resolved constraints"
    elif not thermal_methods_supported(sim):
        fallback = "Custom temperature/DOF semantics retain original execution"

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
        return _ThermalInputs(fallback=fallback)

    dof = reference = _UNRESOLVED
    if original:
        reference = _mass_reference(sim, bool(chains))
        if ResolvedSimulationContext.particle_dof is _RESIDENT_THERMAL_METHODS[ResolvedSimulationContext][1]:
            dof = _fixed_dof(sim)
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
    if fallback:
        return _ThermalInputs(fallback=fallback)
    if dof is _UNRESOLVED:
        return _ThermalInputs(fallback="Dynamic particle DOF requires Python thermostat execution")
    if reference is _UNRESOLVED:
        return _ThermalInputs(fallback="Custom reference temperature requires Python thermostat execution")
    return _ThermalInputs(dof, reference)
