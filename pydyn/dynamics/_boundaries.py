"""Read-only physical boundaries of the configured MD trajectory.

Describe a fresh start and one successful step. These records never drive
dispatch. A logical force need may be served from a previous request, and an
opaque call has no inferred internal ordering or reduction count.
"""
from inspect import getattr_static
from typing import NamedTuple

from ..constraints import RemoveCOMMomentum, _RESIDENT_COM_APPLY
from ..context import (
    ResolvedSimulationContext, SimulationContext, _RESIDENT_RESOLVERS, _RESIDENT_THERMAL_METHODS,
)
from ..forces.planning import operator_effects
from ..forces.properties import VIRIAL
from ..observers import scheduled_interval
from ._execution import function, trusted_operator
from .compiler.operators import PointwiseOp, PointwiseProgram
from .ensembles import barostat, base, nhc, nph, npt, nvt, spin, tspin
from .initializer import MaxwellBoltzmannDistribution, _MAXWELL_INITIALIZE


class ExecutionBoundary(NamedTuple):
    """One source occurrence. Repeat the entire substep, including reductions.

    The index refers to op_list or the corresponding registration sequence.
    Geometry uses hook keys. A missing observer interval means opaque per-step
    dispatch. Initialization marks apply only to a fresh start, never restore.
    """

    phase: str
    event: str
    source_index: int | None = None
    reductions: tuple[str, ...] = ()
    repeats: int = 1
    properties: tuple[str, ...] = ()
    geometry: tuple[str, ...] = ()
    interval: int | None = None


def _hooks(sim, phase, event, geometry=()):
    for i, hook in enumerate(sim.hooks):
        if getattr_static(hook, event, None) is not None:
            yield ExecutionBoundary(phase, event, i, geometry=geometry)


def _constraints(sim, phase):
    # Only the standard resolver guarantees that the declared sequence is used.
    # Inspecting a custom resolver must not sample a schedule or call user code.
    if getattr_static(sim.context, "resolve", None) is not _RESIDENT_RESOLVERS[0]:
        yield ExecutionBoundary(phase, "opaque_constraints")
        return
    for i, constraint in enumerate(sim.context.constraints):
        if type(constraint) is RemoveCOMMomentum and function(constraint.apply) is _RESIDENT_COM_APPLY:
            yield ExecutionBoundary(phase, "constraint", i, ("total_momentum", "total_mass"))
        else:
            yield ExecutionBoundary(phase, "opaque_constraint", i)


def _startup(sim):
    yield from _hooks(sim, "initialize", "validate")
    for i, init in enumerate(sim.initializer):
        if type(init) is MaxwellBoltzmannDistribution and function(init.initialize) is _MAXWELL_INITIALIZE:
            yield ExecutionBoundary("initialize", "maxwell", i, ("kinetic_energy",))
        else:
            yield ExecutionBoundary("initialize", "opaque_initializer", i)
    for i, (op, _) in enumerate(sim.ensemble.op_list):
        if getattr_static(op, "extend_state", None) is not None:
            yield ExecutionBoundary("initialize", "extend_state", i)
    yield from _constraints(sim, "initialize")
    for i in range(len(sim.updaters)):
        yield ExecutionBoundary("initialize", "initialize_updater", i)
    yield from _hooks(sim, "initialize", "on_initialize")
    for i, observer in enumerate(sim.observers):
        if getattr_static(observer, "initialize", None) is not None:
            yield ExecutionBoundary("initialize", "initialize_observer", i)


def _known(op, context):
    """Reuse definition-time guards without probing devices or force providers."""
    cls = type(op)
    if cls in (*npt._COMPILER_ORIGINALS, nhc.MTTKNPTBarostatOp, nph._NPHBarostatOp):
        if type(op.config) is not barostat.BarostatConfig or any(
            function(getattr(op.config, name)) is not method
            for name, method in barostat._COMPILER_METHODS.items()
        ):
            return False
    if cls is nph._NPHBarostatOp:
        parent = nhc.MTTKNPTBarostatOp
        return parent.apply is nhc._NATIVE_CHAIN_ORIGINALS[parent]["apply"] and all(
            name not in vars(op) and getattr(cls, name) is original
            for name, original in nph._NPH_BOUNDARY_ORIGINALS.items()
        )
    if trusted_operator(op):
        return True
    if not base.original_effects(op):
        return False
    if cls is PointwiseOp:
        return type(op.program) is PointwiseProgram and "force" not in op.program.reads
    if cls is nhc.TSPINNoseHooverChainThermostatOp:
        return all(function(getattr(op, name, None)) is method
                   for name, method in nhc._NATIVE_CHAIN_ORIGINALS[cls].items())
    if cls is nvt.BerendsenTemperatureOp:
        temperature = _RESIDENT_THERMAL_METHODS[ResolvedSimulationContext][0]
        return (type(context) is SimulationContext
                and function(context.resolve) is _RESIDENT_RESOLVERS[0]
                and ResolvedSimulationContext.get_temperature is temperature
                and (op._MIN_SCALE, op._MAX_SCALE) == nvt._COMPILER_BERENDSEN)
    if cls is spin.SIBSpinOp:
        return (function(op.calc_omega) is spin._COMPILER_SIB_OMEGA
                and function(op.draw_noise) is spin._ORIGINAL_SIB_NOISE
                and spin.sib_transform is spin._COMPILER_SIB_TRANSFORM)
    return cls in (tspin.TSPINKickOp, tspin.TSPINDriftOp)


def _operators(sim):
    for i, (op, _) in enumerate(sim.ensemble.op_list):
        effects = operator_effects(op)
        props = effects.required_properties
        cls = type(op)
        if not _known(op, sim.context):
            yield ExecutionBoundary("step", "opaque_operator", i, properties=props)
        elif cls in (nhc.NoseHooverChainThermostatOp, nhc.TSPINNoseHooverChainThermostatOp):
            # The second half uses the scaled value inside the same substep.
            # The next substep always reduces the newly rounded momenta.
            energy = "kinetic_energy" if cls is nhc.NoseHooverChainThermostatOp else "spin_kinetic_energy"
            yield ExecutionBoundary("step", "thermostat", i, (energy,),
                                    op.tloop * len(nhc.FOURTH_ORDER_COEFFS))
        elif cls in (nhc.MTTKNPTBarostatOp, nph._NPHBarostatOp):
            # The piston is replicated. Count it once on each side of scaling.
            yield ExecutionBoundary("step", "pressure_chain", i,
                                    ("piston_kinetic_before_scale", "piston_kinetic_after_scale"),
                                    op.ploop * len(nhc.FOURTH_ORDER_COEFFS))
        elif cls is npt.BoxMomentumOp:
            yield ExecutionBoundary("step", "pressure_drive", i,
                                    (VIRIAL, "kinetic_virial"), properties=props)
        elif cls is nvt.BerendsenTemperatureOp:
            yield ExecutionBoundary("step", "berendsen", i, ("kinetic_energy_if_positive_dof",))
        elif cls is spin.SIBSpinOp:
            yield ExecutionBoundary("step", "noise_draw", i)
            yield ExecutionBoundary("step", "force_request", i, properties=props)
            yield ExecutionBoundary("step", "predictor_request", i, properties=props)
        elif props:
            yield ExecutionBoundary("step", "force_request", i, properties=props)
        else:
            yield ExecutionBoundary("step", "operator", i)
        geometry = tuple(sorted(base.geometry_changes(effects.writes)))
        if geometry:
            yield ExecutionBoundary("step", "geometry", i, geometry=geometry)
            yield from _hooks(sim, "step", "geometry_changed", geometry)


def _step(sim):
    yield ExecutionBoundary("step", "enter")
    yield from _hooks(sim, "step", "before_step")
    if function(sim.ensemble.step) is base._ORIGINAL_STEP:
        yield from _operators(sim)
        yield from _constraints(sim, "step")
    else:
        yield ExecutionBoundary("step", "opaque_step")
    for i in range(len(sim.updaters)):
        yield ExecutionBoundary("step", "update", i)
        yield ExecutionBoundary("step", "invalidate", i)
    yield from _hooks(sim, "step", "after_step")
    yield ExecutionBoundary("step", "publish_clock")
    yield from _hooks(sim, "step", "on_output")
    for i, observer in enumerate(sim.observers):
        yield ExecutionBoundary("step", "observer", i, interval=scheduled_interval(observer))
    if sim._checkpoint_interval is not None:
        yield ExecutionBoundary("step", "checkpoint", interval=sim._checkpoint_interval)


def execution_boundaries(sim) -> tuple[ExecutionBoundary, ...]:
    """Inspect the current configuration without resolving targets or reading State."""
    return (*_startup(sim), *_step(sim))
