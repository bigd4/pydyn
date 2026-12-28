"""Linear composition of physical force providers."""
from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from numbers import Real
from types import MappingProxyType

import cupy as cp

from .base import ForceModel
from .checkpoint import model_identity
from .cache import InputSnapshot
from .evaluator import _reject_nested_evaluator
from ._validation import (
    declared_properties,
    evaluate_provider,
    refresh_force_properties,
    validate_physical_packet,
    validate_provider_neighbors,
    validate_result_read,
    validate_results,
)
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


_PROPERTIES = (POTENTIAL_ENERGY, FORCES, VIRIAL)


class LinearCombinationForceModel(ForceModel):
    """Weighted E/F/virial sum with synchronized component energies.

    Any nonempty number of components may be combined. Weights default to one;
    set_weights() replaces all weights atomically between completed steps.
    Every requested component property is retained as an unscaled owned
    snapshot, including zero-weight components. Extra component energy is
    opt-in through retain_component_energy=True.
    """

    implemented_properties = list(_PROPERTIES)
    geometry_only = True

    def __init__(self, components, weights=None, *, retain_component_energy=False):
        super().__init__()
        if not isinstance(components, Mapping) or not components:
            raise TypeError("components must be a nonempty mapping")
        if weights is None:
            weights = {name: 1.0 for name in components}
        if not isinstance(weights, Mapping):
            raise TypeError("weights must be a mapping")
        if not isinstance(retain_component_energy, bool):
            raise TypeError("retain_component_energy must be a bool")
        component_items = list(components.items())
        component_names = [name for name, _ in component_items]
        if set(component_names) != set(weights) or len(component_names) != len(weights):
            raise ValueError("weights must have exactly the component names")

        ordered = OrderedDict()
        fixed_weights = OrderedDict()
        provider_ids = set()
        for name, provider in component_items:
            if not isinstance(name, str) or not name or name.startswith("_"):
                raise ValueError("component names must be nonempty public strings")
            _reject_nested_evaluator(provider)
            if id(provider) in provider_ids:
                raise ValueError("each provider must be registered once")
            provider_ids.add(id(provider))
            if not callable(getattr(provider, "compute", None)):
                raise TypeError(f"component {name!r} must provide compute()")
            if not isinstance(getattr(provider, "results", None), dict):
                raise TypeError(f"component {name!r} must expose a results dictionary")
            weight = weights[name]
            if isinstance(weight, bool) or not isinstance(weight, Real):
                raise TypeError("component weights must be real numbers")
            weight = float(weight)
            if not math.isfinite(weight):
                raise ValueError("component weights must be finite")
            ordered[name] = provider
            fixed_weights[name] = weight

        self._components = MappingProxyType(ordered)
        self._weights = MappingProxyType(fixed_weights)
        self._retain_component_energy = retain_component_energy
        self._evaluating = False
        self._providers = tuple(ordered.values())
        self._component_results = {}
        self._refresh_force_properties()
        if not self.implemented_properties:
            if retain_component_energy:
                raise ValueError("all components must be able to retain potential energy")
            raise ValueError("components have no common supported physical properties")

    def _refresh_force_properties(self):
        for provider in self._providers:
            refresh_force_properties(provider)
        self._bind_components()

    def _bind_components(self):
        """Combine current direct declarations, without walking nested groups."""
        self.implemented_properties = self._common_properties()
        self.cache_state_fields = self._merge_dependencies("cache_state_fields")
        self.cache_context_fields = self._merge_dependencies("cache_context_fields")
        self.geometry_only = all(getattr(provider, "geometry_only", False)
                                 for provider in self._unique_components())

    def checkpoint_identity(self):
        return {
            "components": [[name, self.weights[name], model_identity(provider)]
                           for name, provider in self.components.items()],
            "retain_component_energy": self.retain_component_energy,
        }

    @property
    def components(self):
        """The fixed, named providers in evaluation order."""
        return self._components

    @property
    def weights(self):
        """Read-only current coefficients; replace them with set_weights()."""
        return self._weights

    @property
    def retain_component_energy(self):
        return self._retain_component_energy

    def set_weights(self, weights):
        """Atomically replace coefficients between completed integration steps.

        Finite signed weights are allowed and need not sum to one. Coefficient
        updates invalidate the wrapper and child result packets. Independently
        checked neighbor resources remain owned by their providers.
        The parameter key also invalidates saved OptimizedVelocityVerlet forces.
        Do not update weights during a provider evaluation or concurrently.
        """
        if self._evaluating:
            raise RuntimeError("cannot change weights during force evaluation")
        if not isinstance(weights, Mapping):
            raise TypeError("weights must be a mapping")
        if set(weights) != set(self.components) or len(weights) != len(self.components):
            raise ValueError("weights must have exactly the component names")
        replacement = OrderedDict()
        for name in self.components:
            value = weights[name]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("component weights must be real numbers")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("component weights must be finite")
            replacement[name] = value
        if tuple(replacement.items()) == tuple(self.weights.items()):
            return
        self.invalidate_components()
        self._weights = MappingProxyType(replacement)

    def _unique_components(self, *, fresh=False):
        # A sum visits the same components in ordinary and fresh evaluations.
        return iter(self._providers)

    def _common_properties(self):
        available = set(_PROPERTIES)
        for provider in self._providers:
            declared = declared_properties(provider)
            if declared is not None:
                available.intersection_update(declared)
                if self.retain_component_energy and POTENTIAL_ENERGY not in declared:
                    return []
        return [prop for prop in _PROPERTIES if prop in available]

    def _validate_result_properties(self, properties):
        """A sum needs each live route, including retained or zero-weight terms."""
        requested = self._component_properties(properties)
        for name, provider in self.components.items():
            probe = getattr(provider, "_validate_result_properties", None)
            if probe is not None:
                probe(requested)
                continue
            declared = declared_properties(provider)
            if declared is not None and not declared.issuperset(requested):
                raise ValueError(f"Component {name!r} cannot supply {requested}")

    def validate_result_read(self, sim, properties):
        requested = self._component_properties(properties)
        for provider in self._unique_components():
            validate_result_read(provider, sim, requested)

    def validate_neighbor_binding(self, properties, *, state=None):
        """All children contribute, including those with zero weight."""
        requested = self._component_properties(properties)
        for provider in self._unique_components():
            validate_provider_neighbors(provider, requested, state=state)

    def _component_properties(self, properties):
        requested = list(dict.fromkeys(properties))
        if self.retain_component_energy and POTENTIAL_ENERGY not in requested:
            requested.insert(0, POTENTIAL_ENERGY)
        return requested

    def _merge_dependencies(self, attribute):
        fields = []
        for provider in self._providers:
            value = getattr(provider, attribute, None)
            if value is None:
                return None
            if isinstance(value, str):
                raise TypeError(f"component {attribute} must be an iterable of field names")
            try:
                value = tuple(value)
            except TypeError as exc:
                raise TypeError(
                    f"component {attribute} must be an iterable of field names"
                ) from exc
            if any(not isinstance(field, str) for field in value):
                raise TypeError(f"component {attribute} must contain only field names")
            fields.extend(value)
        return frozenset(fields)

    def cache_parameter_key(self):
        return (
            tuple(self.weights.items()),
            self.retain_component_energy,
            tuple(
                (name, id(provider), getattr(provider, "cache_parameter_key", lambda: ())())
                for name, provider in self.components.items()
            ),
        )

    def need_compute(self, state, context, properties):
        """Invalidate only the wrapper packet; children validate their own inputs."""
        if not self.has_exact_cache:
            self.results.clear()
            self._component_results.clear()
            self.state = None
            return True
        parameters = self.cache_parameter_key()
        if isinstance(self.state, InputSnapshot) and self.state.matches(
                state, context, self.cache_state_fields,
                self.cache_context_fields, parameters):
            return not all(prop in self.results for prop in properties)
        self.results.clear()
        self._component_results.clear()
        self.state = InputSnapshot(
            state, context, self.cache_state_fields,
            self.cache_context_fields, parameters,
        )
        return True

    @property
    def component_results(self):
        """Read-only mappings of the latest unscaled component results.

        Results are independent snapshots of each provider's latest packet.
        Callers retaining them across wrapper evaluations must copy explicitly.
        """
        return MappingProxyType({
            name: MappingProxyType(dict(packet))
            for name, packet in self._component_results.items()
        })

    def _prepare_component_read(self, name, prop):
        # A total may outlive the most recent component packet. On this
        # diagnostic request only, rebuild the sum from checked child reads.
        if prop not in self._component_results.get(name, {}):
            self.results.pop(prop, None)

    def component_result(self, name, property_name):
        try:
            return self._component_results[name][property_name]
        except KeyError as exc:
            available = sorted(self._component_results.get(name, {}))
            if name not in self.components:
                raise KeyError(f"unknown component {name!r}") from exc
            raise KeyError(
                f"component {name!r} has no result {property_name!r}; available: {available}"
            ) from exc

    def invalidate_results(self):
        self.invalidate_components()

    @staticmethod
    def _discard_provider(provider):
        error = None
        try:
            invalidate = getattr(provider, "invalidate_results", None)
            if callable(invalidate):
                invalidate()
        except BaseException as exc:
            error = exc
        finally:
            results = getattr(provider, "results", None)
            if isinstance(results, dict):
                results.clear()
            if hasattr(provider, "state"):
                provider.state = None
        if error is not None:
            raise error

    def invalidate_components(self):
        """Discard the wrapper and every child packet after external edits."""
        super().invalidate_results()
        self._component_results.clear()
        first_error = None
        for provider in self._unique_components():
            try:
                self._discard_provider(provider)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def begin_batch(self):
        entered = []
        try:
            for provider in self._unique_components():
                callback = getattr(provider, "begin_batch", None)
                if callback is not None:
                    entered.append(provider)
                    callback()
        except BaseException:
            for provider in reversed(entered):
                callback = getattr(provider, "end_batch", None)
                if callback is not None:
                    try:
                        callback()
                    except BaseException:
                        pass
            raise

    def end_batch(self):
        self._notify("end_batch")

    def _notify(self, method):
        first_error = None
        for provider in self._unique_components():
            callback = getattr(provider, method, None)
            if callback is not None:
                try:
                    callback()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
        if first_error is not None:
            raise first_error

    def compute(self, state, context, properties=None):
        self._compute(state, context, properties, fresh=False)

    def compute_fresh(self, state, context, properties=None):
        self._compute(state, context, properties, fresh=True)

    def _compute(self, state, context, properties, *, fresh):
        properties = self.resolve_properties(properties)
        properties = list(dict.fromkeys(properties))
        unknown = set(properties) - set(self.implemented_properties)
        if unknown:
            raise ValueError(f"unsupported linear-combination properties: {sorted(unknown)}")
        if not fresh and not self.need_compute(state, context, properties):
            return
        if fresh:
            self.results.clear()
            self._component_results.clear()

        component_properties = self._component_properties(properties)

        if not component_properties:
            return
        packets = {}
        combined = {}
        self._evaluating = True
        try:
            for name, provider in self.components.items():
                evaluate_provider(
                    provider, state, context, component_properties, fresh=fresh,
                )
                validate_results(provider, component_properties)
                packet = validate_physical_packet(
                    provider.results, component_properties, state,
                    provider_name=f"component {name!r}",
                )
                # A later provider can reuse the same borrowed backend storage.
                # Preserve every public component result before invoking it.
                packet = {prop: value.copy() for prop, value in packet.items()}
                packets[name] = packet
                # Child force/virial arrays may borrow storage reused by a
                # later provider. Accumulate while this child's packet is live.
                weight = self.weights[name]
                for prop in component_properties:
                    value = packet[prop]
                    if prop not in combined:
                        combined[prop] = value.copy()
                        if weight != 1.0:
                            combined[prop] *= weight
                    elif weight == 1.0:
                        combined[prop] += value
                    elif weight != 0.0:
                        combined[prop] += value * weight
            validate_physical_packet(combined, component_properties, state,
                                     provider_name="linear combination")
        except BaseException:
            self.results.clear()
            self._component_results.clear()
            self.state = None
            for provider in self._unique_components():
                try:
                    self._discard_provider(provider)
                except BaseException:
                    pass
            raise
        finally:
            self._evaluating = False

        self._component_results = packets
        self.results.update(combined)
        # Fresh calls publish an exact wrapper snapshot. Child providers retain
        # their own fresh/cache policy; this snapshot only certifies the weighted
        # packet copied above.
        if fresh and self.cache_state_fields is not None and self.cache_context_fields is not None:
            self.state = InputSnapshot(
                state, context, self.cache_state_fields, self.cache_context_fields,
                self.cache_parameter_key(),
            )


# Definition-time identities used by optional exact-class execution adapters.
_EXECUTION_ORIGINALS = {name: getattr(LinearCombinationForceModel, name) for name in
    ('compute', 'compute_fresh', '_compute', 'need_compute', 'cache_parameter_key',
     'validate_neighbor_binding', '_component_properties', '_common_properties',
     '_bind_components', '_refresh_force_properties',
     'invalidate_results', 'invalidate_components', 'begin_batch', 'end_batch',
     '_notify', '_unique_components', '_discard_provider')}


__all__ = ["LinearCombinationForceModel"]
