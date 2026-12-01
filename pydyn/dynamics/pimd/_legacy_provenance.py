"""Verify the provider labels actually written by v2 and early v3.

These unversioned signatures used short digests, class names, and repr for
declared parameters. Use this encoding only to compare existing records.
"""
import hashlib
import math

import numpy as np


def _legacy_weights_digest(node):
    state = getattr(node, 'state_dict', None)
    if not callable(state):
        return ''
    try:
        tensors = state()
    except Exception:
        return ''
    if not isinstance(tensors, dict) or not tensors:
        return ''
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name]
        array = getattr(tensor, 'detach', None)
        if callable(array):
            tensor = tensor.detach()
        to_cpu = getattr(tensor, 'cpu', None)
        if callable(to_cpu):
            tensor = tensor.cpu()
        try:
            array = tensor.numpy() if hasattr(tensor, 'numpy') else np.asarray(tensor)
        except Exception:
            return ''
        if array.dtype.kind not in 'biufc':
            return ''
        try:
            digest.update(name.encode('utf-8'))
            digest.update(str(array.dtype).encode('utf-8'))
            digest.update(str(array.shape).encode('utf-8'))
            digest.update(memoryview(np.ascontiguousarray(array).tobytes()))
        except Exception:
            return ''
    return 'w:' + digest.hexdigest()[:16]


def _legacy_parameters_digest(node):
    declare = getattr(node, 'parameters', None)
    if not callable(declare):
        return ''
    try:
        declared = declare()
    except Exception:
        return ''
    if not isinstance(declared, dict) or not declared:
        return ''
    digest = hashlib.sha256()
    for key in sorted(declared, key=str):
        value = declared[key]
        if isinstance(value, float) and not math.isfinite(value):
            return ''
        digest.update(f'{key}={value!r};'.encode('utf-8'))
    return 'p:' + digest.hexdigest()[:16]


def _deep_weights(node, depth=0):
    if node is None or depth > 3:
        return ''
    digest = _legacy_weights_digest(node)
    if digest:
        return digest
    for attribute in ('model', '_model', '_evaluator', 'evaluator'):
        child = getattr(node, attribute, None)
        if child is not None and id(child) != id(node):
            digest = _deep_weights(child, depth + 1)
            if digest:
                return digest
    return ''


def _node_identity(node):
    name = type(node).__name__
    weights = _deep_weights(node)
    if weights:
        return f'{name}[{weights}]'
    parameters = _legacy_parameters_digest(node)
    if parameters:
        return f'{name}[{parameters}]'
    return name


def _routes_of(evaluator, prefix):
    centre = _node_identity(evaluator)
    registry = getattr(evaluator, 'registry', None)
    providers = getattr(registry, '_providers', None) if registry is not None else None
    default = getattr(registry, 'default_model', None) if registry is not None else None
    edges = []
    if isinstance(providers, dict):
        for prop in sorted(providers, key=str):
            edges.append(f'{prefix}:{prop}->{_node_identity(providers[prop])}')
        if default is not None:
            edges.append(f'{prefix}:<default>->{_node_identity(default)}')
    if not edges:
        edges.append(f'{prefix}:all->{centre}')
    inner = getattr(evaluator, '_evaluator', None) or getattr(evaluator, 'evaluator', None)
    if inner is not None and id(inner) != id(evaluator):
        edges.extend(_routes_of(inner, f'{prefix}/{type(inner).__name__}'))
    return edges


def _ensemble_evaluators(ensemble):
    found = []
    ensemble_evaluator = getattr(ensemble, 'force_evaluator', None)
    if ensemble_evaluator is not None:
        found.append(('ensemble', ensemble_evaluator))
    seen = {id(ensemble_evaluator)} if ensemble_evaluator is not None else set()
    for index, entry in enumerate(getattr(ensemble, 'op_list', ())):
        operator = entry[0] if isinstance(entry, (tuple, list)) and len(entry) == 2 else entry
        evaluator = getattr(operator, 'force_evaluator', None)
        if evaluator is None or id(evaluator) in seen:
            continue
        seen.add(id(evaluator))
        found.append((f'{type(operator).__name__}#{index}', evaluator))
    return found


def provider_routes(ensemble):
    return sorted(edge for path, evaluator in _ensemble_evaluators(ensemble)
                  for edge in _routes_of(evaluator, path))
