"""Internal, single-GPU bindings and reads of physical results."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from ..protocols import ForceProviderLike
from ._validation import validate_physical_result, validate_result_read
from .evaluator import ForceEvaluator, ForceRegistry, _checked_force_registry
from .model_view import ResultScope
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


@dataclass(frozen=True, slots=True, eq=False)
class ForceDefinition:
    """An immutable recipe for one stateless physical model.

    Each factory call must build a new provider and all its mutable resources
    on the intended device, including any shared neighbor service. Keep the
    scientific configuration fixed. Capabilities, dependencies and checkpoint
    identity come from the actual provider, as in ForceEvaluator.from_model().
    """

    factory: Callable[[], ForceProviderLike]

    def bind(self, routes: Mapping[str, ForceDefinition] | None = None) -> ForceEvaluator:
        """Create one trajectory's ordinary evaluator, preserving route aliases."""
        providers = {}

        def build(definition):
            if not isinstance(definition, ForceDefinition):
                raise TypeError("Each property route needs a ForceDefinition")
            if definition not in providers:
                model = definition.factory()
                if (not callable(getattr(model, "compute", None))
                        or not isinstance(getattr(model, "results", None), dict)):
                    raise TypeError("A force factory must return a provider with compute() and results")
                providers[definition] = model
            return providers[definition]

        default = build(self)
        mapping = {prop: build(definition) for prop, definition in (routes or {}).items()}
        return ForceEvaluator(ForceRegistry(mapping, default_model=default))


def snapshot_result(sim, evaluator, prop, component):
    """Read through ordinary routing. Never infer validity from .results alone."""
    import cupy as cp
    from .composite import LinearCombinationForceModel

    if not isinstance(evaluator, ForceEvaluator):
        raise TypeError("Atomic result reads require a ForceEvaluator route")
    model = evaluator.registry.model_for(prop)
    if component is not None:
        if (not isinstance(component, str) or not isinstance(model, LinearCombinationForceModel)
                or component not in model.components):
            raise ValueError(f"Unknown component {component!r} for {prop!r}")
    if cp.cuda.runtime.getDevice() != sim.state.local.r.device.id:
        raise ValueError("Read results on the current state device")
    validate_result_read(evaluator, sim, (prop,))
    validate_result_read(model, sim, (prop,))
    evaluator.validate_neighbor_binding((prop,), state=sim.state)
    if component is not None:
        model._prepare_component_read(component, prop)
    packet = evaluator.compute(sim.state, sim.conditions, properties=[prop])
    value = packet[prop] if component is None else model.component_result(component, prop)
    if prop == POTENTIAL_ENERGY and not isinstance(value, cp.ndarray):
        value = cp.asarray(value)
    validate_physical_result(value, prop, sim.state, provider_name=type(model).__name__,
                             require_fp64=False)
    return value.copy()


def _dependencies(owner, name):
    fields = getattr(owner, name, None)
    return None if fields is None else frozenset(fields)


class _BorrowedResult:
    """Read-only by contract. Dependency names describe this call, never a cache hit."""

    scope = ResultScope(forces="owned", potential_energy="global", virial="global")
    history_phase = "stateless"

    def __init__(self, evaluator, owner, packet, device, stream):
        self.owner = owner
        self.properties = tuple(packet)
        self.state_fields = _dependencies(owner, "cache_state_fields")
        self.context_fields = _dependencies(owner, "cache_context_fields")
        self.device = device
        self.stream = stream
        self._evaluator = evaluator
        self._packet = packet

    def __getitem__(self, prop):
        import cupy as cp

        if not self._packet or self._packet is not self._evaluator.results:
            raise RuntimeError("Force result borrow expired")
        if (cp.cuda.runtime.getDevice() != self.device
                or cp.cuda.get_current_stream().ptr != self.stream.ptr):
            raise RuntimeError("Borrowed results require the acquiring device and stream")
        return self._packet[prop]

    def retain(self):
        """Enqueue independent copies while the owner still guarantees the data."""
        return {prop: self[prop].copy() for prop in self.properties}


@contextmanager
def borrow_result(evaluator, state, context, properties):
    """Evaluate one stateless E/F/virial route for an immediate same-stream read.

    For diagnostics, e.g. a Simulation.attach callback. Finish all uses on the
    calling stream before leaving the block or changing any input, invalidating
    or calling the provider again, whichever comes first. Raw CuPy references
    have the same deadline. Use retain() inside the block for later use.
    """
    import cupy as cp

    registry = _checked_force_registry(evaluator)
    if registry is None:
        raise TypeError("Borrowing requires ordinary ForceEvaluator routing")
    props = tuple(dict.fromkeys(properties))
    if not props or not set(props).issubset((FORCES, POTENTIAL_ENERGY, VIRIAL)):
        raise ValueError("Request forces, potential_energy or virial for a physical result")
    owners = registry.group_by_model(props)
    if len(owners) != 1:
        raise ValueError("Borrow from one provider at a time and retain before the next call")
    owner, = owners
    device = cp.cuda.runtime.getDevice()
    if state.local.r.device.id != device:
        raise ValueError("Borrowing requires the current device")
    stream = cp.cuda.get_current_stream()
    packet = evaluator.compute(state, context, properties=list(props))
    for prop in props:
        validate_physical_result(packet[prop], prop, state, provider_name=type(owner).__name__,
                                 check_finite=False)
    result = _BorrowedResult(evaluator, owner, packet, device, stream)
    try:
        yield result
    finally:
        result._packet = None
