"""Optional bead batching through the canonical force evaluator."""

from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys

import cupy as cp
import numpy as np
import pytest

from pydyn.dynamics.pimd.beadforce import BeadForceEvaluator
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension, State


PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)
P = 4
N = 3


def test_hotpp_bead_graphs_with_real_torch():
    suite = Path(__file__).resolve().parent / "gpu_checks" / "hotpp_bead_batch.py"
    subprocess.run([sys.executable, "-m", "pytest", str(suite), f"--confcutdir={suite.parent}",
                    "-q", "-p", "no:cacheprovider"], check=True)


def _make_state(xp):
    r = xp.asarray(np.random.default_rng(4).normal(size=(P, N, 3)))
    p = xp.zeros_like(r)
    extension = RingPolymerExtension(r, p, P=P, T_ref=300.0)
    return State(
        r=r.mean(axis=0),
        p=p.mean(axis=0),
        m=xp.ones(N),
        box=10.0 * xp.eye(3),
        atomic_number=xp.arange(1, N + 1),
        pbc=xp.ones(3, dtype=bool),
        extensions=[extension],
    )


@pytest.fixture
def cpu_state(numpy_state):
    return _make_state(np)


@pytest.fixture(params=[np, cp], ids=["numpy", "cuda"])
def system(request):
    xp = request.param
    if xp is cp:
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as error:
            pytest.skip(f"CUDA unavailable: {error}")
        if count == 0:
            pytest.skip("No CUDA device")
    stream = cp.cuda.Stream(non_blocking=True) if xp is cp else nullcontext()
    if xp is np:
        request.getfixturevalue("numpy_state")
    with stream:
        yield xp, _make_state(xp)


class HarmonicModel(ForceModel):
    implemented_properties = list(PROPERTIES)
    cache_state_fields = frozenset({"r", "box", "atomic_number", "pbc"})
    cache_context_fields = frozenset()

    def __init__(self, xp, *, sign=1.0):
        super().__init__()
        self.xp = xp
        self.gain = np.ones(1)
        self.sign = sign
        self.serial_calls = []

    def cache_parameter_key(self):
        return {"gain": [self.gain]}

    def _values(self, r):
        xp = self.xp
        r = xp.asarray(r, dtype=xp.float64)
        k = self.sign * self.gain[0]
        forces = -k * r
        return {
            FORCES: forces,
            POTENTIAL_ENERGY: 0.5 * k * (r * r).sum(axis=(-2, -1)),
            VIRIAL: r.swapaxes(-2, -1) @ forces,
        }

    def compute(self, view, context, properties=None):
        self.serial_calls.append(tuple(properties))
        values = self._values(view.r)
        self.results = {prop: values[prop] for prop in properties}
        if POTENTIAL_ENERGY in self.results:
            self.results[POTENTIAL_ENERGY] = self.results[POTENTIAL_ENERGY].item()


class BatchHarmonicModel(HarmonicModel):
    def __init__(self, xp, **kwargs):
        super().__init__(xp, **kwargs)
        self.batch_calls = []
        self.scratch = {}

    def compute_batch(self, states, context, *, properties):
        assert tuple(view.bead_index for view in states) == tuple(range(P))
        self.batch_calls.append(tuple(properties))
        values = self._values(self.xp.stack([view.r for view in states]))
        for prop in properties:
            if prop not in self.scratch:
                self.scratch[prop] = self.xp.empty_like(values[prop])
            self.scratch[prop][...] = values[prop]
        return {prop: self.scratch[prop] for prop in properties}


def _bead(model, properties=PROPERTIES):
    return BeadForceEvaluator(ForceEvaluator.from_model(model), properties)


def test_one_batch_matches_four_serial_calls(system):
    xp, state = system
    batched, reference = BatchHarmonicModel(xp), HarmonicModel(xp)
    actual = _bead(batched).evaluate(state)
    expected = _bead(reference).compute(state)

    assert batched.batch_calls == [PROPERTIES]
    assert batched.serial_calls == []
    assert reference.serial_calls == [PROPERTIES] * P
    assert actual.available == frozenset(PROPERTIES)
    for prop in PROPERTIES:
        xp.testing.assert_allclose(actual.require(prop), expected.require(prop),
                                   rtol=1e-12, atol=1e-12)


def test_empty_and_subset_requests_use_only_active_routes(cpu_state):
    physical, virial = BatchHarmonicModel(np), BatchHarmonicModel(np, sign=-1.0)
    inner = ForceEvaluator(ForceRegistry({VIRIAL: virial}, default_model=physical))
    evaluator = BeadForceEvaluator(inner, PROPERTIES)

    empty = evaluator.evaluate(cpu_state, properties=())
    assert (empty.P, empty.N) == (P, N)
    assert empty.available == frozenset()
    assert empty.forces is empty.energy is empty.virial is None
    assert physical.batch_calls == virial.batch_calls == []
    assert physical.serial_calls == virial.serial_calls == []

    subset = evaluator.evaluate(cpu_state, properties=(VIRIAL,))
    assert subset.available == {VIRIAL}
    assert subset.forces is subset.energy is None
    assert physical.batch_calls == []
    assert virial.batch_calls == [(VIRIAL,)]
    np.testing.assert_allclose(subset.virial, virial.scratch[VIRIAL])
    assert evaluator.evaluate(cpu_state, properties=(VIRIAL,)) is subset

    packet = evaluator.compute(cpu_state, properties=(FORCES,))
    assert packet.available == frozenset(PROPERTIES)
    assert physical.serial_calls == [(FORCES, POTENTIAL_ENERGY)] * P
    assert virial.serial_calls == [(VIRIAL,)] * P
    assert virial.batch_calls == [(VIRIAL,)]
    np.testing.assert_allclose(packet.virial, subset.virial, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("declared", [None, [FORCES]])
def test_unknown_or_unsupported_batch_property_uses_scalar_registry(cpu_state, declared):
    model = BatchHarmonicModel(np)
    model.implemented_properties = declared
    evaluator = BeadForceEvaluator(ForceEvaluator(ForceRegistry({VIRIAL: model})), (VIRIAL,))

    assert evaluator.evaluate(cpu_state).virial.shape == (P, 3, 3)
    assert model.serial_calls == [(VIRIAL,)] * P
    assert model.batch_calls == []


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "forwarded"])
def test_scalar_packet_cache_rechecks_the_default_models_live_properties(cpu_state, wrapped):
    model = HarmonicModel(np)
    inner = ForceEvaluator.from_model(model)

    class Forward:
        bead_route_passthrough = True

        def providers(self):
            return (inner,)

        def compute_fresh(self, *args):
            return inner.compute_fresh(*args)

    evaluator = BeadForceEvaluator(Forward() if wrapped else inner, (FORCES,))
    packet = evaluator.compute(cpu_state)
    assert evaluator.compute(cpu_state) is packet

    model.implemented_properties = ()
    with pytest.raises(ValueError, match="cannot provide required properties.*forces"):
        evaluator.compute(cpu_state)
    assert model.serial_calls == [(FORCES,)] * P

    # An explicit mapping still authorizes the property on the scalar route.
    inner.registry.register(FORCES, model)
    np.testing.assert_array_equal(evaluator.compute(cpu_state).forces, packet.forces)


def test_unknown_evaluator_uses_checked_serial_calls(cpu_state):
    class Adapter:
        def providers(self):
            return (model,)

        def compute_fresh(self, state, context, properties):
            return inner.compute_fresh(state, context, properties)

    model = BatchHarmonicModel(np)
    inner = ForceEvaluator.from_model(model)
    evaluator = BeadForceEvaluator(Adapter(), PROPERTIES)
    first = evaluator.evaluate(cpu_state)
    second = evaluator.evaluate(cpu_state)
    assert first.available == second.available == frozenset(PROPERTIES)
    np.testing.assert_array_equal(first.forces, second.forces)
    assert model.batch_calls == []
    assert model.serial_calls == [PROPERTIES] * (2 * P)


@pytest.mark.parametrize("override", ["evaluator_instance", "registry_class"])
def test_live_routing_override_cannot_use_cached_batch(cpu_state, monkeypatch, override):
    first, second = BatchHarmonicModel(np), BatchHarmonicModel(np, sign=-1.0)
    inner = ForceEvaluator.from_model(first)
    evaluator = BeadForceEvaluator(inner, PROPERTIES)
    initial = evaluator.evaluate(cpu_state)

    if override == "evaluator_instance":
        monkeypatch.setattr(inner, "compute_fresh", ForceEvaluator.from_model(second).compute_fresh)
    else:
        monkeypatch.setattr(ForceRegistry, "group_by_model",
                            lambda self, properties: OrderedDict([(second, list(properties))]))

    current = evaluator.evaluate(cpu_state)
    np.testing.assert_array_equal(current.forces, -initial.forces)
    assert first.batch_calls == [PROPERTIES]
    assert first.serial_calls == second.batch_calls == []
    assert second.serial_calls == [PROPERTIES] * P


def test_metadata_route_change_uses_live_registry(cpu_state):
    first, second = BatchHarmonicModel(np), BatchHarmonicModel(np, sign=-1.0)
    inner = ForceEvaluator.from_model(first)
    replace = False

    def extra_key(state):
        if replace:
            inner.registry.default_model = second
        return ()

    evaluator = BeadForceEvaluator(inner, PROPERTIES, extra_key=extra_key)
    initial = evaluator.evaluate(cpu_state)
    replace = True
    current = evaluator.evaluate(cpu_state)
    np.testing.assert_array_equal(current.forces, -initial.forces)
    assert first.batch_calls == [PROPERTIES]
    assert second.batch_calls == []
    assert second.serial_calls == [PROPERTIES] * P


def test_metadata_replacing_evaluator_validates_the_live_owner(cpu_state):
    first, second = HarmonicModel(np), HarmonicModel(np, sign=-1.0)
    replacement = ForceEvaluator.from_model(second)
    replace = False

    def extra_key(state):
        if replace:
            evaluator._evaluator = replacement
            first.implemented_properties = ()
        return ()

    evaluator = BeadForceEvaluator(ForceEvaluator.from_model(first), (FORCES,), extra_key=extra_key)
    original = evaluator.compute(cpu_state)
    replace = True
    current = evaluator.compute(cpu_state)
    np.testing.assert_array_equal(current.forces, -original.forces)
    assert first.serial_calls == second.serial_calls == [(FORCES,)] * P


def test_unsupported_positions_use_scalar_evaluation(cpu_state):
    model = BatchHarmonicModel(np)
    evaluator = _bead(model)
    cpu_state.ring_polymer.bead_r = cpu_state.ring_polymer.bead_r.astype(np.float32)
    assert evaluator.evaluate(cpu_state).forces.dtype == np.float64
    assert model.batch_calls == []
    assert model.serial_calls == [PROPERTIES] * P


@pytest.mark.parametrize("prop, problem, error, message", [
    (FORCES, "missing", ValueError, "did not return requested property"),
    (FORCES, "shape", ValueError, "has shape"),
    (POTENTIAL_ENERGY, "shape", ValueError, "has shape"),
    (VIRIAL, "shape", ValueError, "has shape"),
    (FORCES, "dtype", ValueError, "expected float64"),
    (POTENTIAL_ENERGY, "backend", TypeError, "must be a .* array"),
    (FORCES, "nonfinite", ValueError, "non-finite forces"),
    (POTENTIAL_ENERGY, "nonfinite", ValueError, "non-finite energy"),
    (VIRIAL, "nonfinite", ValueError, "non-finite virial"),
])
def test_batch_validates_requested_results(system, monkeypatch, prop, problem, error, message):
    xp, state = system
    model = BatchHarmonicModel(xp)
    compute_batch = model.compute_batch

    def invalid(states, context, *, properties):
        result = compute_batch(states, context, properties=properties)
        array = result[prop]
        if problem == "missing":
            del result[prop]
        elif problem == "shape":
            result[prop] = array[:1]
        elif problem == "dtype":
            result[prop] = array.astype(xp.float32)
        elif problem == "backend":
            result[prop] = np.zeros(P) if xp is cp else [0.0] * P
        else:
            array[-1] = xp.nan
        return result

    monkeypatch.setattr(model, "compute_batch", invalid)
    with pytest.raises(error, match=message):
        _bead(model).evaluate(state)
    assert model.batch_calls == [PROPERTIES]
    assert model.serial_calls == []


@pytest.mark.parametrize("system", [cp], indirect=True, ids=["cuda"])
def test_batch_rejects_results_on_another_device(system, monkeypatch):
    _, state = system
    count = cp.cuda.runtime.getDeviceCount()
    if count < 2:
        pytest.skip("Two CUDA devices are needed to check device mismatch")
    with cp.cuda.Device((state.local.r.device.id + 1) % count):
        energy = cp.zeros(P)
    model = BatchHarmonicModel(cp)
    monkeypatch.setattr(model, "compute_batch",
                        lambda states, context, properties: {POTENTIAL_ENERGY: energy})
    with pytest.raises(ValueError, match="is on device"):
        _bead(model, (POTENTIAL_ENERGY,)).evaluate(state)
    assert model.serial_calls == []


def test_batch_cache_owns_results_and_tracks_live_inputs(system):
    xp, state = system
    model = BatchHarmonicModel(xp)
    inner = ForceEvaluator.from_model(model)
    evaluator = BeadForceEvaluator(inner, PROPERTIES)
    first = evaluator.evaluate(state)
    saved = {prop: first.require(prop).copy() for prop in PROPERTIES}
    assert evaluator.compute(state) is first

    state.ring_polymer.bead_r[1, 0, 0] += 1e-12
    moved = evaluator.evaluate(state)
    assert moved is not first
    assert model.batch_calls == [PROPERTIES] * 2

    model.gain[0] = 2.0
    stronger = evaluator.evaluate(state)
    xp.testing.assert_array_equal(stronger.forces, 2.0 * moved.forces)
    assert model.batch_calls == [PROPERTIES] * 3
    for prop in PROPERTIES:
        xp.testing.assert_array_equal(first.require(prop), saved[prop])

    replacement = BatchHarmonicModel(xp, sign=-1.0)
    replacement.gain[0] = 2.0
    inner.registry.default_model = replacement
    swapped = evaluator.evaluate(state)
    xp.testing.assert_array_equal(swapped.forces, -stronger.forces)
    assert replacement.batch_calls == [PROPERTIES]


def test_batch_inputs_are_isolated_and_callable_changes_miss(cpu_state, monkeypatch):
    model = BatchHarmonicModel(np)
    evaluator = _bead(model)
    first = evaluator.evaluate(cpu_state)
    r = cpu_state.ring_polymer.bead_r.copy()
    box = cpu_state.box.copy()
    compute_batch = model.compute_batch

    def write_inputs(states, context, *, properties):
        result = compute_batch(states, context, properties=properties)
        for field in ("r", "box"):
            array = getattr(states[0], field)
            array.setflags(write=True)
            array[...] = 0.0
        np.testing.assert_array_equal(states[1].r, r[1])
        np.testing.assert_array_equal(states[1].box, box)
        return result

    monkeypatch.setattr(model, "compute_batch", write_inputs)
    assert evaluator.evaluate(cpu_state) is not first
    np.testing.assert_array_equal(cpu_state.ring_polymer.bead_r, r)
    np.testing.assert_array_equal(cpu_state.box, box)
    assert model.batch_calls == [PROPERTIES] * 2


def test_selected_batch_error_propagates_without_retry(cpu_state, monkeypatch):
    model = BatchHarmonicModel(np)
    evaluator = _bead(model)
    previous = evaluator.evaluate(cpu_state)

    def fail(states, context, *, properties):
        raise NotImplementedError("selected provider failed")

    with monkeypatch.context() as patch:
        patch.setattr(model, "compute_batch", fail)
        with pytest.raises(NotImplementedError, match="selected provider failed"):
            evaluator.evaluate(cpu_state)
    assert model.serial_calls == []
    assert evaluator.evaluate(cpu_state) is previous
