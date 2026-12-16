"""Compile property lookahead for explicitly declared linear operators.

Plans expand requests, never move operations or decide that cached data is valid.
Actual input equality remains the provider's responsibility.
"""
from dataclasses import dataclass

from ._identity import IdentityMap
from .cache import fields_intersect


@dataclass(frozen=True)
class PlannedStep:
    requests: object


def _declared(op):
    # Inheriting an apply method does not prove a subclass preserves its effects.
    return (type(op).__dict__.get('planning_mode') == 'read_then_write'
            and 'apply' not in getattr(op, '__dict__', {}))


def _routed(op):
    properties = tuple(getattr(op, 'required_properties', ()))
    if not properties:
        return ()
    evaluator = getattr(op, 'force_evaluator', None)
    if not callable(getattr(evaluator, 'planned_requests', None)):
        return None
    return tuple((evaluator, model, tuple(props))
                 for model, props in evaluator.registry.group_by_model(properties).items())


def _fields(value):
    return None if value is None else tuple(sorted(value))


def plan_signature(op_list):
    """Cheap Python-only signature; edits to routes or declarations rebuild plans."""
    signature = []
    for op, scale in op_list:
        routes = _routed(op) if _declared(op) else None
        signature.append((id(op), scale, _declared(op),
                          _fields(getattr(op, 'modifies', None)),
                          tuple(getattr(op, 'required_properties', ())),
                          None if routes is None else tuple(
                              (id(e), id(p), props,
                               _fields(getattr(p, 'cache_state_fields', None)),
                               _fields(getattr(p, 'cache_context_fields', None)))
                              for e, p, props in routes)))
    return tuple(signature)


def compile_force_plan(op_list):
    """Union reads until the next dependency write, independently per provider."""
    pending = {}
    steps = [{} for _ in op_list]
    for index in reversed(range(len(op_list))):
        op, _ = op_list[index]
        routes = _routed(op) if _declared(op) else None
        if routes is None:
            pending.clear()
            continue
        # All reads of a declared atomic op precede all its writes.
        for key, (provider, _) in list(pending.items()):
            if fields_intersect(getattr(op, 'modifies', None),
                                getattr(provider, 'cache_state_fields', None)):
                del pending[key]
        for evaluator, provider, props in routes:
            key = (id(evaluator), id(provider))
            if not getattr(provider, 'has_exact_cache', False):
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
