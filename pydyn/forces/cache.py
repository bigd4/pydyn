"""Exact, provider-local input snapshots and state modification domains."""
from contextlib import suppress
from functools import lru_cache
from typing import FrozenSet, Optional

from .._state_fields import CACHE_ALIASES, CACHE_FIELDS, CACHE_ROOTS, GEOMETRY_FIELDS, model_atoms

ChangedFields = Optional[FrozenSet[str]]
_STATE_ROOTS = CACHE_ROOTS | {'spin', 'mttk_barostat', 'nh_thermostat', 'tspin_nh_thermostat'}
_SPIN_INPUTS = {'spin.vector', 'spin.spins', 'spin.magnitude', 'spin.inv_magnitude'}


def normalize_fields(fields):
    """Unknown paths are conservative; an explicit empty iterable is a no-op."""
    if fields is None or isinstance(fields, str):
        return None
    try:
        fields = frozenset(fields)
    except TypeError:
        return None
    normalized = set()
    for path in fields:
        if not isinstance(path, str):
            return None
        name = CACHE_ALIASES.get(path, path)
        if name.split('.', 1)[0] not in _STATE_ROOTS:
            return None
        normalized.add('spin.configuration' if name in _SPIN_INPUTS else name)
    return frozenset(normalized)


def fields_intersect(changed, dependencies):
    changed, dependencies = normalize_fields(changed), normalize_fields(dependencies)
    if changed == frozenset() or dependencies == frozenset():
        return False
    if changed is None or dependencies is None:
        return True
    return any(a == b or a.startswith(b + '.') or b.startswith(a + '.')
               for a in changed for b in dependencies)


def _invalidate_providers(providers, *, fields=None, state=None, context=None):
    """Discard selected results in order. Only a provider can reset its private caches."""
    first_error = None
    for provider in providers:
        if fields is not None:
            try:
                if not fields_intersect(fields, getattr(provider, "cache_state_fields", None)):
                    continue
                # A committed MC trial may already have results for the final state.
                matches = getattr(provider, "cache_matches", None)
                if state is not None and callable(matches) and matches(state, context):
                    continue
            except BaseException as exc:
                # A failed parameter lookup cannot establish a cache hit.
                # Invalidate this provider too, then continue with the others.
                if first_error is None:
                    first_error = exc
        try:
            invalidate = getattr(provider, "invalidate_results", None)
            if callable(invalidate):
                invalidate()
            else:
                results = getattr(provider, "results", None)
                if results is not None:
                    results.clear()
        except BaseException as exc:
            # A backend release can fail before it removes the public packet.
            if first_error is None:
                first_error = exc
            with suppress(BaseException):
                provider.results.clear()
    if first_error is not None:
        raise first_error


def copy_key(value):
    import cupy as cp
    import numpy as np

    if isinstance(value, (cp.ndarray, np.ndarray)):
        return value.copy()
    if isinstance(value, list):
        return [copy_key(v) for v in value]
    if isinstance(value, tuple):
        return tuple(copy_key(v) for v in value)
    if isinstance(value, dict):
        return {k: copy_key(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, bool, int, float, np.generic, type)):
        return value
    raise TypeError('Cache keys must contain scalars, arrays, types, or containers of them')


def exact_equal(left, right):
    import cupy as cp
    import numpy as np

    if isinstance(left, (cp.ndarray, np.ndarray)):
        if type(left) is not type(right) or left.shape != right.shape or left.dtype != right.dtype:
            return False
        if isinstance(left, cp.ndarray):
            return left.device.id == right.device.id and bool(cp.array_equal(left, right))
        return bool(np.array_equal(left, right))
    if type(left) is not type(right):
        return False
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(exact_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(exact_equal(left[k], right[k]) for k in left)
    return bool(left == right)


@lru_cache(maxsize=256)
def _snapshot_fields(fields):
    """Resolve immutable core names once per declaration, keeping extension paths exact."""
    return frozenset(CACHE_ALIASES.get(path, path) for path in fields)


def _state_values(state, fields):
    # Flat model inputs (e.g. a single bead) still supply their own rows.
    # On State, resolve only requested fields on the current layout.
    atoms, count = model_atoms(state)
    values = {'N': count}
    for path in sorted(fields):
        field = CACHE_FIELDS.get(path)
        if field is not None:
            # Flat providers have no LocalAtoms owner. Use their own row layout
            # even when the dependency was declared using a physical field ID.
            values[path] = (field.read(state) if atoms is not state
                            else getattr(atoms, field.name))
            continue
        root, *parts = path.split('.')
        if getattr(state, 'has_extension', lambda name: False)(root):
            value = state.get_extension(root, required=True)
            values['type:' + root] = type(value)
        else:
            value = getattr(state, root)
        for part in parts:
            value = getattr(value, part)
        values[path] = value
    return values


class InputSnapshot:
    """Only declared inputs are copied, including metadata and parameters."""
    def __init__(self, state, context, state_fields, context_fields, parameters):
        self.state_fields = _snapshot_fields(frozenset(state_fields))
        self.context_fields = frozenset(context_fields)
        self.values = copy_key(self._values(state, context, parameters))

    def _values(self, state, context, parameters):
        return (_state_values(state, self.state_fields),
                {f: getattr(context, f) for f in sorted(self.context_fields)}, parameters)

    def matches(self, state, context, state_fields, context_fields, parameters):
        if (self.state_fields != _snapshot_fields(frozenset(state_fields))
                or self.context_fields != frozenset(context_fields)):
            return False
        if self.state_fields == GEOMETRY_FIELDS and not self.context_fields:
            old, _, old_parameters = self.values
            if not exact_equal(old_parameters, parameters) or not exact_equal(old['pbc'], state.pbc):
                return False
            from ._geometry_cache import geometry_equal
            equal = geometry_equal(old, state)
            if equal is not None:
                return equal
        return exact_equal(self.values, self._values(state, context, parameters))


def neighbor_parameter_key(neighbor):
    return (id(neighbor), getattr(neighbor, 'cutoff', getattr(neighbor, 'rc', None)),
            getattr(neighbor, 'list_type', None), getattr(neighbor, 'image_mode', None))
