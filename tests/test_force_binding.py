"""Bind one physical model per trajectory and retain short-lived observations."""

import cProfile
import os

import cupy as cp
import pytest
from ase.io import read

from pydyn import SimulationContext, State
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.dynamics.ensembles.base import MomentumOp
from pydyn.forces import (
    FORCES, POTENTIAL_ENERGY, VIRIAL, ForceEvaluator, ForceRegistry,
    LinearCombinationForceModel, NEPForceModel, UFMForceModel, UFMParameter,
)
from pydyn.forces._binding import ForceDefinition, borrow_result
from pydyn.neighbors import SharedNeighborList
from tests.test_model_view import PeriodicSprings, _check, _reference, _state
from tests.test_provider_identity import MutableModel, check_properties


def _verlet(state, evaluator):
    return Simulation(state, SimulationContext(), 0.0005, [], VelocityVerlet(evaluator))


def _compare(actual, reference):
    assert actual.step_count == reference.step_count
    cp.testing.assert_allclose(actual.state.local.r, reference.state.local.r, rtol=0, atol=1e-12)
    cp.testing.assert_allclose(actual.state.local.p, reference.state.local.p, rtol=0, atol=1e-10)


def test_evaluator_cannot_stand_in_for_a_model():
    physical = MutableModel()
    route = ForceEvaluator.from_model(physical)
    route.registry.register(POTENTIAL_ENERGY, MutableModel(offset=3.0))
    with pytest.raises(TypeError, match="ForceEvaluator"):
        LinearCombinationForceModel({"base": MutableModel(), "delta": route})
    with pytest.raises(TypeError, match="ForceEvaluator"):
        ForceEvaluator.from_model(route)
    with pytest.raises(TypeError, match="ForceEvaluator"):
        ForceRegistry({FORCES: route})
    assert not physical.calls


def test_failed_registry_edits_preserve_existing_routes(mock_state):
    class CustomEvaluator(ForceEvaluator):
        pass

    registry = ForceRegistry(
        {POTENTIAL_ENERGY: MutableModel(offset=3.0)}, default_model=MutableModel()
    )
    route = CustomEvaluator.from_model(MutableModel(2.0))
    with pytest.raises(TypeError, match="ForceEvaluator"):
        registry.default_model = route
    with pytest.raises(TypeError, match="ForceEvaluator"):
        registry.register([FORCES, POTENTIAL_ENERGY], route)
    packet = ForceEvaluator(registry).compute(mock_state, None, [FORCES, POTENTIAL_ENERGY, VIRIAL])
    check_properties(packet, mock_state.local.r.get())


def test_bind_stops_at_first_factory_returning_an_evaluator():
    physical = ForceDefinition(MutableModel)
    wrapped = ForceDefinition(physical.bind)
    later = ForceDefinition(lambda: pytest.fail("unexpected extra model allocation"))
    with pytest.raises(TypeError, match="ForceEvaluator"):
        wrapped.bind({VIRIAL: later})
    with pytest.raises(TypeError, match="ForceEvaluator"):
        physical.bind({FORCES: wrapped, VIRIAL: later})


def test_recursive_model_keeps_group_weights_and_forwards_full_invalidation(mock_state):
    class AdjustableSpring(MutableModel):
        def cache_parameter_key(self):
            # External stiffness changes are announced via sim.invalidate_caches().
            return ()

    class PythonSpring:
        def __init__(self):
            self.results = {}

        def compute(self, state, context, properties=None):
            r = state.local.r
            self.results = {FORCES: -r, POTENTIAL_ENERGY: 0.5 * cp.sum(r**2), VIRIAL: -(r.T @ r)}

    spring = AdjustableSpring()
    physical = LinearCombinationForceModel(
        {"base": MutableModel(), "spring": spring}, {"base": 1.0, "spring": 0.5}
    )
    total = LinearCombinationForceModel(
        {"physical": physical, "bias": PythonSpring()}, {"physical": 0.25, "bias": 1.0},
        retain_component_energy=True,
    )
    evaluator = ForceEvaluator.from_model(total)
    sim = _verlet(mock_state, evaluator)
    sim.initialize()
    r = mock_state.local.r
    before = evaluator.compute(mock_state, sim.conditions, [FORCES])
    cp.testing.assert_array_equal(before[FORCES], -1.375 * r)
    spring.stiffness = 2.0
    sim.invalidate_caches()
    after = evaluator.compute(mock_state, sim.conditions, [FORCES, VIRIAL])
    cp.testing.assert_array_equal(after[FORCES], -1.5 * r)
    cp.testing.assert_array_equal(after[VIRIAL], -1.5 * (r.T @ r))
    cp.testing.assert_array_equal(total.component_result("physical", FORCES), -2 * r)
    cp.testing.assert_array_equal(physical.component_result("spring", POTENTIAL_ENERGY), cp.sum(r**2))


def test_interleaved_verlet_owns_neighbors_and_caches_per_trajectory(mock_state_with_momentum):
    pair = UFMParameter(0.1, 1.0, 4.0)

    def make_model():
        provider = UFMForceModel(None, {(18, 18): pair})
        SharedNeighborList.bind({"physical": provider})
        return provider

    definition = ForceDefinition(make_model)
    first = mock_state_with_momentum
    second = first.copy()
    second.local.r[1, 0] += 0.2
    a, b = (_verlet(state.copy(), definition.bind()) for state in (first, second))
    left, right = (sim.ensemble.force_evaluator.registry.default_model for sim in (a, b))
    assert left is not right
    assert left.neighbor_list.service is not right.neighbor_list.service

    a.prepare()
    a.step()
    b.run(2)
    b_force = right.results[FORCES].copy()
    a.prepare(False)
    a.run(2)
    cp.testing.assert_array_equal(right.results[FORCES], b_force)
    b.step()

    for actual, initial in ((a, first), (b, second)):
        reference = _verlet(initial, ForceEvaluator.from_model(make_model()))
        reference.run(3)
        _compare(actual, reference)


def test_python_observer_retains_owned_forces_and_global_totals():
    evaluator = ForceDefinition(PeriodicSprings).bind()
    sim = _verlet(_state(), evaluator)
    history = []

    def observe(current):
        props = [FORCES, POTENTIAL_ENERGY, VIRIAL]
        with borrow_result(evaluator, current.state, current.conditions, props) as result:
            assert result.owner is evaluator.registry.default_model
            assert result.history_phase == "stateless"
            assert result.state_fields is None and result.context_fields is None
            assert (result.scope.forces, result.scope.potential_energy, result.scope.virial) == (
                "owned", "global", "global",
            )
            assert result.stream.ptr == cp.cuda.get_current_stream().ptr
            assert result[FORCES] is result.owner.results[FORCES]
            saved = result.retain()
            assert all(saved[key].data.ptr != result[key].data.ptr for key in props)
            history.append(saved)

    sim.attach(observe, interval=2)
    sim.run(2)
    expected = _reference(sim.state.local.r.get(), sim.state.box.get())
    sim.run(2)
    assert len(history) == 2
    _check(history[0], expected)
    _check(history[1], _reference(sim.state.local.r.get(), sim.state.box.get()))


def test_bind_preserves_explicit_routes_and_equal_unhashable_providers(mock_state):
    default = ForceDefinition(MutableModel)
    shifted = ForceDefinition(lambda: MutableModel(offset=3.0))
    evaluator = default.bind({VIRIAL: default, POTENTIAL_ENERGY: shifted})
    physical, energy = evaluator.providers()
    assert physical is not energy and physical == energy
    packet = evaluator.compute(mock_state, None, [FORCES, POTENTIAL_ENERGY, VIRIAL])
    check_properties(packet, mock_state.local.r.get())
    assert physical.calls == [(FORCES, VIRIAL)]
    assert energy.calls == [(POTENTIAL_ENERGY,)]

    with borrow_result(evaluator, mock_state, None, [POTENTIAL_ENERGY]) as result:
        assert result.owner is energy
        assert result.state_fields == {"r"} and result.context_fields == frozenset()
        saved = result.retain()
        saved[POTENTIAL_ENERGY] += 2.0
        assert float(result[POTENTIAL_ENERGY]) == 4.0
    with pytest.raises(ValueError, match="one provider"):
        with borrow_result(evaluator, mock_state, None, [FORCES, POTENTIAL_ENERGY]):
            pass


def test_python_provider_can_still_return_single_precision_forces(mock_state):
    class Spring:
        def __init__(self):
            self.results = {}
            self.calls = 0

        def compute(self, state, context, properties=None):
            self.calls += 1
            self.results[FORCES] = -state.local.r.astype(cp.float32)

    evaluator = ForceDefinition(Spring).bind()
    sim = _verlet(mock_state, evaluator)
    sim.step()
    assert evaluator.registry.default_model.calls == 2
    assert float(sim.state.local.p[1, 0]) < 0
    with pytest.raises(ValueError, match="FP64"):
        with borrow_result(evaluator, sim.state, sim.conditions, [FORCES]):
            pass


def test_prepared_nep_consumes_strided_force_once():
    model, library, structure = (os.getenv("PYDYN_PAIRS_" + key)
                                 for key in ("MODEL", "LIBRARY", "STRUCTURE"))
    if not all((model, library, structure)):
        pytest.skip("set PYDYN_PAIRS_MODEL, PYDYN_PAIRS_LIBRARY and PYDYN_PAIRS_STRUCTURE")

    def make_model():
        provider = NEPForceModel(model, library=library, neighbor_backend="pydyn")
        SharedNeighborList.bind({"nep": provider})
        return provider

    state = State().from_atoms(read(structure, index=0))
    state.local.p[0, 0] += 1.0
    evaluator = ForceDefinition(make_model).bind()
    prepared = _verlet(state.copy(), evaluator)
    reference = _verlet(state, ForceEvaluator.from_model(make_model()))
    reference.step()
    report = prepared.prepare()
    assert [region["kind"] for region in report["operator_compilation"]] == [
        "fused_kernel", "standalone_kernel",
    ]

    # NEP exposes a (3, N).T engine view. Count both requests and actual
    # fallback consumers, since a repeated call could hit the provider cache.
    profile = cProfile.Profile()
    profile.runcall(prepared.step)
    calls = {entry.code: entry.callcount for entry in profile.getstats()}
    assert calls[ForceEvaluator.compute.__code__] == 2
    assert calls[NEPForceModel.compute.__code__] == 2
    assert calls[MomentumOp._apply_forces.__code__] == 2
    assert evaluator.registry.default_model.evaluation_count == 2
    _compare(prepared, reference)

    with borrow_result(evaluator, prepared.state, prepared.conditions, [FORCES]) as result:
        assert not result[FORCES].flags.c_contiguous
        saved = result.retain()
    prepared.step()
    expected = reference.ensemble.force_evaluator.results[FORCES]
    cp.testing.assert_allclose(saved[FORCES], expected, rtol=0, atol=1e-10)
