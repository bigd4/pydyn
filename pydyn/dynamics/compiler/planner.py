"""Partition the ordered program at its force, geometry and reduction boundaries."""
from ..ensembles.base import PositionOp, MomentumOp, _POINTWISE_ORIGINALS, original_effects
from .operators import PointwiseOp
from .ir import Expr, PointwiseProgram, Store, field, timestep, fma

_MOMENTUM_FORCES = _POINTWISE_ORIGINALS[2]


def configuration_key(op):
    from .registry import registration
    entry = registration(op)
    if entry is not None:
        from .registry import registered_program
        return id(entry), entry.program, registered_program(op) is not None
    # Inspect immutable data only; do not invoke user lowering code every step.
    original = original_effects(op)
    if type(op) is PointwiseOp:
        return op.program, op.label, original
    from ..ensembles.spin import SIBSpinOp
    if type(op) is SIBSpinOp:
        from ..ensembles import spin
        from .._execution import function
        return op.alpha_t, op.drift_base, id(function(op.calc_omega)), id(spin.sib_transform), original
    from ..ensembles.nvt import BerendsenTemperatureOp
    if type(op) is BerendsenTemperatureOp:
        return op._MIN_SCALE, op._MAX_SCALE, original
    return original


def lower(op, *, checked_force=False):
    """Hybrid supplies the force through a separate checked Python request."""
    from .._execution import function, trusted_evaluator
    from .registry import registration, registered_program
    if registration(op) is not None:
        program = registered_program(op)
        return program, None if program is not None else "Registered implementation/effects changed"
    if type(op) in (PositionOp, MomentumOp, PointwiseOp) and not original_effects(op):
        return None, 'Overridden built-in implementation or effect metadata: Python boundary'
    if type(op) is PositionOp:
        return PointwiseProgram((Store('r', field('r') + timestep()*field('p')/field('m')),)), None
    if type(op) is MomentumOp and function(op._apply_forces) is _MOMENTUM_FORCES:
        if not checked_force and not trusted_evaluator(op.force_evaluator):
            return None, 'Unknown force provider: original checked Python boundary'
        # Match the original FP64 ElementwiseKernel contraction and host scale.
        return PointwiseProgram((Store('p', fma(Expr('parameter', ('kick',)), field('force'), field('p'))),)), None
    if type(op) is PointwiseOp:
        if type(op.program) is not PointwiseProgram or 'force' in op.program.reads:
            raise ValueError('Invalid PointwiseOp program')
        return op.program, None
    return None, 'No pointwise lowering: preserve original operator/requests/notifications'


def compile_regions(sim, operations, reductions):
    from .codegen import CompiledRegion, supported
    from ...forces.properties import FORCES
    barriers = {mark.source_index for mark in reductions}
    lowered = [(None, 'Reduction boundary') if item.source_index in barriers
               else lower(item.operator) for item in operations]
    regions, report = {}, []
    index = 0
    while index < len(lowered):
        program, reason = lowered[index]
        item = operations[index]
        if program is None or not supported(sim.state):
            report.append({'operator_indices': [item.source_index], 'operators': [type(item.operator).__name__],
                           'kind': 'boundary', 'reason': reason or 'Unsupported current layout/aliasing'})
            index += 1
            continue
        start = index
        programs = [program]
        reason = 'End of operator list'
        while index + 1 < len(lowered):
            next_program, _ = lowered[index + 1]
            # Every geometry notification remains at its original boundary,
            # including trusted hooks. Opaque force requests are never hoisted.
            if sim.hooks and operations[index].geometry:
                reason = 'Geometry notification boundary'; break
            if next_program is None:
                reason = 'External/opaque operator boundary'; break
            if operations[index + 1].requests or 'force' in next_program.reads:
                reason = 'Force/property request boundary'; break
            if len(programs) >= 8 or sum(p.operation_count for p in programs) + next_program.operation_count > 96:
                reason = 'Conservative code-size budget'; break
            programs.append(next_program)
            index += 1
        entries = operations[start:index + 1]
        times = tuple(sim.dt * entry.scale for entry in entries)
        compiled = CompiledRegion(programs)
        compiled.warmup()

        def bind(entries, times, compiled):
            evaluator = entries[0].effects.force_evaluator
            needs_force = compiled.needs_force
            def apply(state, context, unused_dt):
                force = None
                if needs_force:
                    force = evaluator.compute(state, context, properties=[FORCES])[FORCES]
                if not supported(state, force):
                    # Only before any region write; consume an existing force
                    # exactly once instead of replaying its provider call.
                    for offset, (entry, dt) in enumerate(zip(entries, times)):
                        operator = entry.operator
                        if offset == 0 and needs_force:
                            operator._apply_forces(state, context, dt, force)
                        else:
                            operator.apply(state, context, dt)
                    return
                compiled.launch(state, times, force)
            apply.compiled_region = compiled
            return apply

        apply = bind(entries, times, compiled)
        writes = frozenset().union(*(p.writes for p in programs))
        regions[start] = (apply, len(programs), writes)
        report.append({
            'operator_indices': [item.source_index for item in entries],
            'operators': [getattr(item.operator, 'label', type(item.operator).__name__) for item in entries],
            'kind': 'fused_kernel' if len(programs) > 1 else 'standalone_kernel',
            'reads': sorted(set().union(*(p.reads for p in programs))),
            'writes': sorted(writes), 'reason': reason,
            'precision': 'FP64 explicit round-to-nearest; FMA only where declared',
            'kernel_hash': compiled.digest, 'cuda_source': compiled.source,
        })
        index += 1
    return regions, report
