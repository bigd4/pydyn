"""Explicit static pointwise contracts; registration never compiles user text."""
from dataclasses import dataclass
from ..._state_fields import effect_names
from .ir import PointwiseProgram


@dataclass(frozen=True)
class OperatorRegistration:
    operator_type: type
    program: PointwiseProgram
    apply: object


_REGISTRY = {}


def _effects_match(cls, program):
    """Check declared physical fields against the state-only IR alphabet."""
    from ..ensembles.base import Operator
    writes = effect_names(cls.modifies)
    if (writes is None or set(writes) != set(program.writes)
            or cls.required_properties != () or cls.required_extensions != ()
            or cls.planning_mode != 'read_then_write'):
        return False
    # Existing registrations may predate reads. In that case the immutable
    # program supplies them for compilation only. Explicit unknowns stay opaque.
    if next(base for base in cls.__mro__ if 'reads' in vars(base)) is Operator:
        return True
    reads = effect_names(cls.reads)
    return reads is not None and set(reads) == program.reads


def register_pointwise(operator_type, program):
    """Register an exact class with a static state-only numerical definition.

    The caller guarantees equivalence to apply for every instance. Instance
    parameters are deliberately unsupported: encode constants in the immutable
    program or use PointwiseOp. Subclasses do not inherit registrations.
    Re-registering invalidates prepared plans for this class.
    """
    from ..ensembles.base import Operator
    if not isinstance(operator_type, type) or not issubclass(operator_type, Operator):
        raise TypeError('Expected an Operator class')
    if type(program) is not PointwiseProgram or 'force' in program.reads:
        raise ValueError('Registration requires a state-only PointwiseProgram')
    if not _effects_match(operator_type, program):
        raise ValueError('Operator effects must match the registered program')
    entry = OperatorRegistration(operator_type, program, operator_type.apply)
    _REGISTRY[operator_type] = entry
    return entry


def registration(op):
    return _REGISTRY.get(type(op))


def registered_program(op):
    entry = registration(op)
    if entry is None:
        return None
    if (getattr(op.apply, '__func__', op.apply) is not entry.apply
            or any(k in vars(op) for k in ('apply', 'reads', 'modifies', 'required_properties',
                                           'required_extensions', 'planning_mode'))
            or not _effects_match(type(op), entry.program)):
        return None
    return entry.program
