"""Capture-safe numerical nodes for built-in atomic operators."""
import cupy as cp
from ..constants import Constants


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


def thermal_preparation_reason(sim):
    """Only the original resolver binds the configured constraints directly."""
    from ..context import _RESIDENT_RESOLVERS
    from ._execution import function
    if not thermal_methods_supported(sim):
        return "Custom temperature/DOF semantics retain original execution"
    if 'resolve' in vars(sim.context) or function(sim.context.resolve) is not _RESIDENT_RESOLVERS[0]:
        return "Custom context resolution requires Python execution of resolved constraints"
    return None


def prepared_atomic_chain(sim, op, dof):
    """Check the existing chain against current DOF and its reference temperature."""
    op._validate_target_temperature(sim.conditions)
    op._validate_runtime_domain(sim.state)
    chain = sim.state.get_extension(op.thermostat_descriptor, required=True)
    expected = op._make_extension(Q=None, eta=None, p_eta=None, context=sim.conditions, dof=dof)
    if type(chain) is not type(expected) or not chain.configure_same_as(expected):
        return None
    op._validate_chain_structure(chain)
    return chain
