"""Operator-owned dynamics routes and conservative legacy compatibility checks."""

from ..forces.ownership import distinct_evaluators
from ..forces.planning import operator_effects
from ..forces.properties import FORCES


def operator_evaluators(ensemble):
    """Actual force routes, in first-use operator order."""
    return distinct_evaluators(operator_effects(op).force_evaluator for op, _ in ensemble.op_list)


def result_evaluator(ensemble, prop, route):
    """Prefer the actual property consumers. Verlet also permits E/V reads."""
    operators = getattr(ensemble, "op_list", ())
    effects = [operator_effects(op) for op, _ in operators] or [operator_effects(ensemble)]

    def requesting(name):
        return distinct_evaluators(item.force_evaluator for item in effects
                                   if name in item.required_properties)

    routes = requesting(prop)
    if not routes and prop != FORCES:
        routes = requesting(FORCES)
        if route is None and len(routes) > 1:
            # Discard only declared misses. Unknown capabilities still need
            # explicit selection when more than one model might provide them.
            candidates = []
            for evaluator in routes:
                validate = getattr(evaluator, "_validate_result_properties",
                                   evaluator.validate_properties)
                try:
                    validate((prop,))
                except (KeyError, ValueError):
                    continue
                candidates.append(evaluator)
            routes = candidates
    if not routes:
        raise ValueError(f"No dynamics route for {prop!r}")
    if route is None:
        if len(routes) != 1:
            raise ValueError(f"Ambiguous dynamics routes for {prop!r}, specify route=evaluator")
        return routes[0]
    if not any(route is evaluator for evaluator in routes):
        raise ValueError(f"Unknown or inapplicable dynamics route for {prop!r}")
    return route


def device_evaluators(ensemble):
    """Check/invalidate actual routes, then the optional legacy ensemble route."""
    return distinct_evaluators((*operator_evaluators(ensemble),
                                getattr(ensemble, 'force_evaluator', None)))


def resident_evaluator(program):
    """Resident execution binds exactly one actual operator force route."""
    evaluators = distinct_evaluators(item.effects.force_evaluator for item in program)
    if not evaluators:
        return None, 'Resident execution: no operator force evaluator'
    if len(evaluators) != 1:
        return None, ('Resident execution: different force routing '
                      '(multiple evaluators); use hybrid or Python execution')
    return evaluators[0], None
