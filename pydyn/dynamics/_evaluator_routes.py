"""Operator-owned device routes and conservative legacy compatibility checks."""

from ..forces.ownership import distinct_evaluators
from ..forces.planning import operator_effects


def operator_evaluators(ensemble):
    """Actual force routes, in first-use operator order."""
    return distinct_evaluators(operator_effects(op).force_evaluator for op, _ in ensemble.op_list)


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
