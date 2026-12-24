"""Compile property lookahead for explicitly declared linear operators.

Plans expand requests, never move operations or decide that cached data is valid.
Actual input equality remains the provider's responsibility.
"""
from dataclasses import dataclass

from .._state_fields import effect_ids
from ._identity import IdentityMap
from .cache import fields_intersect


@dataclass(frozen=True, slots=True, eq=False)
class OperatorEffects:
    """Direct State access and the actual indirect force request of one op."""

    reads: tuple[str, ...] | None
    writes: tuple[str, ...] | None
    force_evaluator: object | None
    required_properties: tuple[str, ...]


def operator_effects(op) -> OperatorEffects:
    """Inspect one operator without evaluating forces or accessing live arrays.

    Direct reads do not include the inputs of a selected provider. Its own
    dependencies govern reuse. A missing route is never inferred from another
    operator, an ownership declaration or the last evaluator called.
    """
    return OperatorEffects(
        effect_ids(getattr(op, "reads", None)),
        effect_ids(getattr(op, "modifies", None)),
        getattr(op, "force_evaluator", None),
        tuple(getattr(op, "required_properties", ())),
    )


@dataclass(frozen=True)
class PlannedStep:
    requests: object


def _declared(op):
    # Inheriting an apply method does not prove a subclass preserves its effects.
    return (type(op).__dict__.get('planning_mode') == 'read_then_write'
            and 'apply' not in getattr(op, '__dict__', {}))


def _routed(op, effects):
    if not _declared(op) or effects.reads is None or effects.writes is None:
        return None
    properties = effects.required_properties
    if not properties:
        return ()
    evaluator = effects.force_evaluator
    if not callable(getattr(evaluator, 'planned_requests', None)):
        return None
    # Only stable routes may contribute cache dependencies to the plan.
    # A dynamic route still owns its original request and its runtime cache.
    stable = getattr(evaluator, '_stable_request_source', None)
    return tuple((evaluator, model, tuple(props), stable is None or stable(model))
                 for model, props in evaluator.registry.group_by_model(properties).items())


def _fields(value):
    return None if value is None else tuple(sorted(value))


def plan_signature(op_list):
    """Cheap Python-only signature; edits to routes or declarations rebuild plans."""
    signature = []
    for op, scale in op_list:
        effects = operator_effects(op)
        routes = _routed(op, effects)
        signature.append((id(op), scale, effects.reads, effects.writes,
                          id(effects.force_evaluator), effects.required_properties,
                          None if routes is None else tuple(
                              (id(e), id(p), props,
                               (_fields(getattr(p, 'cache_state_fields', None)),
                                _fields(getattr(p, 'cache_context_fields', None)))
                               if stable else None)
                              for e, p, props, stable in routes)))
    return tuple(signature)


def compile_force_plan(op_list, *, effects=None):
    """Union reads up to the next dependency write, using known effects if supplied."""
    return _plan_requests(tuple(
        (op, operator_effects(op) if effects is None else effects[i])
        for i, (op, _) in enumerate(op_list)
    ))


def _plan_requests(operations, *, barriers=()):
    """Scan (operator, effects) pairs, stopping at any extra execution boundaries."""
    pending = {}
    steps = [{} for _ in operations]
    for index in reversed(range(len(operations))):
        op, effect = operations[index]
        routes = None if index in barriers else _routed(op, effect)
        if routes is None:
            pending.clear()
            continue
        # All reads of a declared atomic op precede all its writes.
        for key, (provider, _) in list(pending.items()):
            if fields_intersect(effect.writes,
                                getattr(provider, 'cache_state_fields', None)):
                del pending[key]
        for evaluator, provider, props, stable in routes:
            key = (id(evaluator), id(provider))
            if not stable or not getattr(provider, 'has_exact_cache', False):
                pending.pop(key, None)
                continue
            _, later = pending.get(key, (provider, ()))
            requested = tuple(dict.fromkeys((*props, *later)))
            pending[key] = provider, requested
            _, requests = steps[index].setdefault(id(evaluator), (evaluator, []))
            requests.append((provider, requested))
    return tuple(
        PlannedStep(IdentityMap((e, IdentityMap(p)) for e, p in step.values()))
        for step in steps
    )
