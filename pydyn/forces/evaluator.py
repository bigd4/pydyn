"""Force property routing and evaluation helpers.
力属性路由和评估辅助工具。
"""

import sys
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from numbers import Number
from typing import Any, Dict, Iterable, List, Optional

from ..protocols import ForceProviderLike
from ._identity import IdentityMap
from ._validation import declared_properties, refresh_force_properties, validate_provider_neighbors
from .cache import fields_intersect, normalize_fields


def _reject_nested_evaluator(model):
    if isinstance(model, ForceEvaluator):
        raise TypeError(
            "ForceEvaluator cannot be used as a model. "
            "Pass a physical provider or an explicit model adapter."
        )


def _group_routes(registry, properties):
    """Group direct selections in first-use order for dispatch and preflight."""
    routes = {}
    for prop in properties:
        model = registry.model_for(prop)
        _, requested = routes.setdefault(id(model), (model, []))
        requested.append(prop)
    return routes.values()


def _order_workspace_reuse(cp, device, *, torch_reader):
    """Let the other framework reuse the source only after the retained copy."""
    cuda = sys.modules.get("torch.cuda")
    if cp is None or cuda is None or not cuda.is_initialized():
        return
    cupy_stream = cp.cuda.get_current_stream(device)
    ptr = cuda.current_stream(device).cuda_stream
    if ptr == cupy_stream.ptr:
        return
    with cp.cuda.Device(device):
        torch_stream = cp.cuda.ExternalStream(ptr)
        reader, writer = torch_stream, cupy_stream
        if not torch_reader:
            reader, writer = writer, reader
        done = cp.cuda.Event(disable_timing=True)
        done.record(reader)
        writer.wait_event(done)


def _clone_tensor(torch, value):
    """Preserve gradients enabled by a provider inside an inference loop."""
    if not value.requires_grad:
        return value.clone()
    with torch.inference_mode(False), torch.enable_grad():
        return value.clone()


def _retain_group(results, packet, properties):
    """Keep aliases within this group, even if later groups reuse the same buffer."""
    memo = {}
    cp = sys.modules.get("cupy")
    array_type = getattr(cp, "ndarray", ())
    torch = sys.modules.get("torch")
    tensor_type = getattr(torch, "Tensor", ())
    torch_device = cupy_device = None
    try:
        for prop in properties:
            value = packet[prop]
            key = id(value)
            if key in memo:
                results[prop] = memo[key]
            elif isinstance(value, array_type):
                cupy_device = value.device.id
                results[prop] = memo[key] = value.copy()
            elif isinstance(value, tensor_type):
                if value.is_cuda:
                    torch_device = value.device.index
                results[prop] = memo[key] = _clone_tensor(torch, value)
            elif isinstance(value, Number):
                results[prop] = value
            else:
                results[prop] = deepcopy(value, memo)
    finally:
        # One trajectory device. Order all reads on each stream together, even
        # if a later copy fails. DLPack only ordered the original handoff.
        if torch_device is not None:
            _order_workspace_reuse(cp, torch_device, torch_reader=True)
        if cupy_device is not None:
            _order_workspace_reuse(cp, cupy_device, torch_reader=False)


class ForceRegistry:
    """Map requested force properties to provider models.
    将请求的力属性映射到提供这些属性的模型。

    A registry allows one dynamics ensemble to use different providers for
    different quantities, for example atomic forces from an ML potential and
    spin torques from a spin Hamiltonian.
    / registry 允许一个动力学系综为不同物理量使用不同模型，例如原子力来自
    ML 势，自旋力矩来自自旋哈密顿量。
    """

    def __init__(
        self,
        mapping: Optional[Dict[str, ForceProviderLike]] = None,
        default_model: Optional[ForceProviderLike] = None,
    ) -> None:
        self._providers: Dict[str, Any] = {}
        self.default_model = default_model
        if mapping:
            for prop, model in mapping.items():
                self.register(prop, model)

    @property
    def default_model(self) -> Optional[ForceProviderLike]:
        return self._default_model

    @default_model.setter
    def default_model(self, model: Optional[ForceProviderLike]) -> None:
        _reject_nested_evaluator(model)
        refresh_force_properties(model)
        self._default_model = model

    @classmethod
    def from_model(cls, model: ForceProviderLike) -> "ForceRegistry":
        """Create a registry that routes all properties to one model."""
        return cls(default_model=model)

    def register(self, properties, model: ForceProviderLike) -> None:
        """Register one model for one property or an iterable of properties."""
        _reject_nested_evaluator(model)
        refresh_force_properties(model)
        if isinstance(properties, str):
            properties = [properties]
        for prop in properties:
            self._providers[prop] = model

    def model_for(self, prop: str) -> ForceProviderLike:
        """Return the model responsible for a property."""
        if prop in self._providers:
            return self._providers[prop]
        if self.default_model is not None:
            return self.default_model
        known = sorted(self._providers)
        raise KeyError(
            f"No force provider registered for property '{prop}'. "
            f"Registered properties: {known}"
        )

    def validate_properties(self, properties: Iterable[str]) -> None:
        """Validate that requested properties can be routed to providers."""
        missing = []
        for prop in properties:
            model = self.model_for(prop)
            if prop in self._providers:
                continue
            implemented = self._declared_properties(model)
            if implemented is not None and prop not in implemented:
                missing.append((prop, model, implemented))
        if missing:
            parts = []
            for prop, model, implemented in missing:
                model_name = model.__class__.__name__
                parts.append(
                    f"'{prop}' from {model_name} "
                    f"(implemented_properties={sorted(implemented)})"
                )
            raise ValueError(
                "Force provider cannot provide required properties: "
                + "; ".join(parts)
            )

    _declared_properties = staticmethod(declared_properties)

    def group_by_model(
        self, properties: Iterable[str]
    ) -> Mapping[ForceProviderLike, List[str]]:
        """Group by provider identity, preserving first-use and property order.
        按提供器实例分组，保留首次使用顺序和各组内的属性顺序。
        """
        return IdentityMap(_group_routes(self, properties))


class ForceEvaluator:
    """Evaluate requested properties through a ForceRegistry.
    通过 ForceRegistry 评估请求的属性。
    """

    def __init__(self, registry: ForceRegistry) -> None:
        self.registry = registry
        self._request_scope = None
        self.results: Dict[str, Any] = {}

    @classmethod
    def from_model(cls, model: ForceProviderLike) -> "ForceEvaluator":
        """Create an evaluator that routes all properties to one model."""
        return cls(ForceRegistry.from_model(model))

    def validate_properties(self, properties: Iterable[str]) -> None:
        """Validate that this evaluator can provide all requested properties."""
        self.registry.validate_properties(properties)

    def _prepare_force_routes(self):
        for model in self.providers():
            refresh_force_properties(model)

    def _validate_result_properties(self, properties, *, groups_only=False):
        """Probe provider declarations without evaluating or updating them."""
        for model, requested in self.registry.group_by_model(properties).items():
            probe = getattr(model, "_validate_result_properties", None)
            if probe is not None:
                probe(requested)
            elif not groups_only:
                self.validate_properties(requested)

    def validate_neighbor_binding(self, properties: Iterable[str], *, state=None) -> None:
        """Check just the providers selected by ordinary property routing."""
        # Preflight spans multiple operators. Equal providers may have different
        # neighbor bindings even when the operators make separate requests.
        for provider, requested in _group_routes(self.registry, properties):
            validate_provider_neighbors(provider, requested, state=state)

    def compute(
        self,
        state: Any,
        context: Any,
        properties: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Compute requested properties and return a merged result dict."""
        return self._compute(state, context, properties, fresh=False)

    def compute_fresh(
        self,
        state: Any,
        context: Any,
        properties: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate after a caller-controlled geometry update.

        Providers may expose ``compute_fresh`` to bypass their general
        state-cache comparison.  This is only safe when the caller owns the
        state transition and has already established the provider's static
        contract.  Providers without that optional capability must expose reliable
        ``invalidate_results`` before their ordinary ``compute`` can be used.
        """
        return self._compute(state, context, properties, fresh=True)

    def _compute(self, state, context, properties, *, fresh):
        """Share routing and result validation for cached and fresh calls."""
        method_name = "compute_fresh" if fresh else "compute"
        if properties is None:
            if self.registry.default_model is None:
                raise ValueError(
                    f"ForceEvaluator.{method_name}(properties=None) requires a "
                    "default force model"
                )
            model = self.registry.default_model
            self._evaluate_model(model, state, context, None, fresh)
            self.results = dict(model.results)
            return self.results

        self.validate_properties(properties)
        grouped = self.registry.group_by_model(properties)
        results: Dict[str, Any] = {}
        last = len(grouped) - 1
        for index, (model, props) in enumerate(grouped.items()):
            requested = props
            if self._request_scope is not None and self._request_scope[0] is state:
                planned = self._request_scope[1].get(model, ())
                requested = list(dict.fromkeys((*props, *planned)))
            self._evaluate_model(model, state, context, requested, fresh)
            if index == last:
                for prop in props:
                    results[prop] = model.results[prop]
            else:
                # Even distinct providers can borrow the same scratch. Retain
                # only caller-visible values, never the lookahead properties.
                try:
                    _retain_group(results, model.results, props)
                except BaseException:
                    self.results.clear()
                    raise
        self.results = results
        return self.results

    @contextmanager
    def planned_requests(self, state, requests_by_provider):
        """Expand reads only within one declared op and for this exact State."""
        if not isinstance(requests_by_provider, IdentityMap):
            requests_by_provider = IdentityMap(requests_by_provider.items())
        previous = self._request_scope
        self._request_scope = (state, requests_by_provider)
        try:
            yield
        finally:
            self._request_scope = previous

    def _evaluate_model(self, model, state, context, props, fresh):
        try:
            self._compute_method(model, fresh)(state, context, properties=props)
            if props is not None:
                self._validate_results(model, props)
        except BaseException as error:
            self.results.clear()
            try:
                invalidate = getattr(model, "invalidate_results", None)
                if callable(invalidate):
                    invalidate()
                else:
                    model.results.clear()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    @staticmethod
    def _compute_method(model, fresh):
        if not fresh:
            return model.compute
        method = getattr(model, "compute_fresh", None)
        if callable(method):
            return method
        invalidate = getattr(model, "invalidate_results", None)
        if not callable(invalidate):
            raise TypeError("Fresh evaluation requires compute_fresh or invalidate_results")
        invalidate()
        return model.compute

    def providers(self):
        """Unique providers, including the default, in stable order."""
        seen = set()
        for model in (self.registry.default_model, *self.registry._providers.values()):
            if model is not None and id(model) not in seen:
                seen.add(id(model))
                yield model

    def invalidate(self, fields=None, *, state=None, context=None):
        """Discard affected physical results without rebuilding neighbor graphs."""
        fields = normalize_fields(fields)
        if fields == frozenset():
            return
        self.results.clear()
        for model in self.providers():
            # Full invalidation also covers parameters outside declared State inputs.
            if fields is not None and not fields_intersect(
                fields, getattr(model, "cache_state_fields", None)
            ):
                continue
            # A committed MC trial may already have results for the final state.
            matches = getattr(model, "cache_matches", None)
            if fields is not None and state is not None and callable(matches) and matches(state, context):
                continue
            invalidate = getattr(model, "invalidate_results", None)
            if callable(invalidate):
                invalidate()
            else:
                model.results.clear()
                if hasattr(model, "state"):
                    model.state = None

    def begin_batch(self) -> None:
        """Notify unique providers that a multi-step evaluation batch starts."""
        self._notify_batch("begin_batch")

    def end_batch(self) -> None:
        """Flush deferred provider checks at a multi-step batch boundary."""
        self._notify_batch("end_batch")

    def _notify_batch(self, method_name):
        seen = set()
        models = [self.registry.default_model, *self.registry._providers.values()]
        for model in models:
            if model is None or id(model) in seen:
                continue
            seen.add(id(model))
            callback = getattr(model, method_name, None)
            if callback is not None:
                callback()

    @staticmethod
    def _validate_results(model: ForceProviderLike, properties: Iterable[str]) -> None:
        """Validate that a provider returned all explicitly requested results."""
        missing = [prop for prop in properties if prop not in model.results]
        if missing:
            model_name = model.__class__.__name__
            available = sorted(model.results)
            raise ValueError(
                f"{model_name} missing requested results: {missing}. "
                f"Available results: {available}"
            )


# Preserve original evaluator behavior when optional execution bypasses Python.
_EXECUTION_ORIGINALS = {name: getattr(ForceEvaluator, name) for name in
    ('compute', 'compute_fresh', '_compute', 'planned_requests', 'invalidate', '_prepare_force_routes',
     'validate_properties', 'validate_neighbor_binding', 'begin_batch', 'end_batch', '_evaluate_model',
     '_compute_method', '_validate_results', 'providers', '_notify_batch')}

_FRESH_ROUTING_METHODS = tuple(
    (name, vars(ForceEvaluator)[name])
    for name in ('compute', 'compute_fresh', '_compute', 'validate_properties',
                 '_evaluate_model', '_compute_method', '_validate_results')
)
_REGISTRY_ROUTING_METHODS = tuple(
    (name, vars(ForceRegistry)[name])
    for name in ('model_for', 'group_by_model', 'validate_properties',
                 '_declared_properties')
)


def _uses_original_methods(obj, methods):
    cls = type(obj)
    attributes = vars(obj)
    definitions = vars(cls)
    return cls.__getattribute__ is object.__getattribute__ and all(
        name not in attributes and definitions.get(name) is original
        for name, original in methods
    )


def _checked_force_registry(evaluator: Any) -> Optional[ForceRegistry]:
    """Identify built-in fresh routing before bypassing scalar dispatch."""
    if type(evaluator) is not ForceEvaluator or not _uses_original_methods(
        evaluator, _FRESH_ROUTING_METHODS
    ):
        return None
    registry = evaluator.registry
    if (type(registry) is not ForceRegistry or type(registry._providers) is not dict
            or not _uses_original_methods(registry, _REGISTRY_ROUTING_METHODS)):
        return None
    return registry


def _force_routes_match(evaluator, registry, properties, routes):
    """Confirm the saved property routes after querying provider metadata."""
    if _checked_force_registry(evaluator) is not registry or len(routes) != len(properties):
        return False
    try:
        return all(registry.model_for(prop) is model for prop, model in zip(properties, routes))
    except KeyError:
        return False


def _batch_force_method(registry, properties, routes, bead_count):
    """Resolve the opt-in callable for the requested, homogeneous routes."""
    if not routes:
        return None
    provider = routes[0]
    if any(model is not provider for model in routes):
        return None
    method = getattr(provider, 'compute_batch', None)
    if not callable(method):
        return None
    declared = registry._declared_properties(provider)
    if declared is None or not declared.issuperset(properties):
        return None
    supports = getattr(provider, 'supports_bead_batch', None)
    if supports is not None and (not callable(supports) or not supports(bead_count, properties)):
        return None
    return method
