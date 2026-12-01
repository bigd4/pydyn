"""Periodic geometry shared by centroid bias callbacks and composed CVs."""

from contextvars import ContextVar
from inspect import Parameter, signature

import numpy as np


_PeriodicAxes = tuple[bool, bool, bool]
_active_pbc: ContextVar[_PeriodicAxes | None] = ContextVar("centroid_pbc", default=None)


def _normalize_pbc(pbc):
    """Own the three periodic flags without retaining a mutable State array."""
    if pbc is None:
        return None
    flags = np.asarray(pbc.tolist() if hasattr(pbc, "tolist") else pbc)
    if flags.shape != (3,):
        raise ValueError("pbc must have shape (3,)")
    return tuple(map(bool, flags))


def _accepts_pbc(callback, args):
    try:
        spec = signature(callback)
    except (TypeError, ValueError):
        # Loaded TorchScript callables expose a schema instead of a Python signature.
        schema = getattr(callback, "schema", None)
        if (type(schema).__module__, type(schema).__name__) != ("torch", "FunctionSchema"):
            return False
        arguments = schema.arguments
        if arguments and arguments[0].name == "self" and type(callback).__name__ == "ScriptMethod":
            arguments = arguments[1:]
        return any(
            arg.name == "pbc" and (arg.kwarg_only or index >= len(args))
            for index, arg in enumerate(arguments)
        )
    parameter = spec.parameters.get("pbc")
    if parameter is None or parameter.kind not in (
        Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY
    ):
        return False
    try:
        spec.bind_partial(*args, pbc=None)
    except TypeError:
        return False
    return True


def _call_with_pbc(callback, args, pbc, *, signature_of=None):
    """Pass the keyword to callbacks that explicitly declare it."""
    if _accepts_pbc(callback if signature_of is None else signature_of, args):
        return callback(*args, pbc=pbc)
    return callback(*args)
