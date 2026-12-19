"""Known whole-system inputs at their physical use sites.

These private marks describe dependencies, never eligibility or a second
schedule. An unmarked call may be opaque. Never run a resolver, consume an
initializer iterator or query the State to discover a reduction.
"""
from inspect import getattr_static
from typing import NamedTuple

from ..constraints import RemoveCOMMomentum, _RESIDENT_COM_APPLY
from ..context import ResolvedSimulationContext, _RESIDENT_RESOLVERS, _RESIDENT_THERMAL_METHODS
from ._execution import function
from .ensembles import base, nhc, nph, npt, nvt
from .initializer import MaxwellBoltzmannDistribution, _MAXWELL_INITIALIZE


def component_reductions(component):
    """At fresh initialization or at each application of a resolved constraint."""
    if (type(component) is MaxwellBoltzmannDistribution
            and getattr_static(component, "initialize") is _MAXWELL_INITIALIZE):
        return ("kinetic_energy",)
    if (type(component) is RemoveCOMMomentum
            and getattr_static(component, "apply") is _RESIDENT_COM_APPLY):
        return ("total_momentum", "total_mass")
    return ()


class Reduction(NamedTuple):
    source_index: int
    quantities: tuple[str, ...]
    substeps: int = 1


def operator_reductions(ensemble, context, *, program=None):
    """Repeat all listed inputs at every substep, even for a reused operator."""
    if getattr_static(ensemble, "step", None) is not base._ORIGINAL_STEP:
        return
    if program is None:
        source = ((i, op) for i, (op, _) in enumerate(ensemble.op_list))
    else:
        source = ((item.source_index, item.operator) for item in program)
    for i, op in source:
        cls = type(op)
        if cls is nph._NPHBarostatOp:
            parent = nhc.MTTKNPTBarostatOp
            if (parent.apply is nhc._NATIVE_CHAIN_ORIGINALS[parent]["apply"]
                    and all(getattr_static(op, name) is method
                            for name, method in nph._NPH_BOUNDARY_ORIGINALS.items())):
                yield Reduction(i, cls._substep_reductions, op.ploop * len(nhc.FOURTH_ORDER_COEFFS))
        elif not base.original_effects(op):
            continue
        elif cls in nhc._NATIVE_CHAIN_ORIGINALS:
            if all(function(getattr(op, name, None)) is method
                   for name, method in nhc._NATIVE_CHAIN_ORIGINALS[cls].items()):
                loops = op.ploop if cls is nhc.MTTKNPTBarostatOp else op.tloop
                yield Reduction(i, cls._substep_reductions, loops * len(nhc.FOURTH_ORDER_COEFFS))
        elif cls is npt.BoxMomentumOp:
            yield Reduction(i, cls._substep_reductions)
        elif cls is nvt.BerendsenTemperatureOp:
            temperature = _RESIDENT_THERMAL_METHODS[ResolvedSimulationContext][0]
            if (getattr_static(context, "resolve", None) is _RESIDENT_RESOLVERS[0]
                    and ResolvedSimulationContext.get_temperature is temperature):
                yield Reduction(i, cls._substep_reductions)
