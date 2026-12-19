"""Cross-component mutation and cached-force ownership regressions."""
import cupy as cp
import pytest

from pydyn.context import SimulationContext
from pydyn.dynamics.ensembles.verlet import VelocityVerlet
from pydyn.dynamics.ensembles.optimized_verlet import OptimizedVelocityVerlet
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import FORCES
from pydyn.dynamics.driver import Simulation
from tests.test_force_cache import CountingForceModel


class ShiftUpdater:
    def initialize(self, state, context):
        pass

    def update(self, state, candidate):
        if candidate.step == 1:
            state.local.r[0, 0] += 0.2
            return frozenset(('r',))
        return frozenset()


def make_sim(state, optimized, updaters):
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    ensemble = (OptimizedVelocityVerlet if optimized else VelocityVerlet)(evaluator)
    return Simulation(state=state, ensemble=ensemble, context=SimulationContext(), initializer=[], dt=0.001, updaters=updaters), model


def test_geometry_updater_matches_standard_verlet(mock_state):
    standard, _ = make_sim(mock_state.copy(), False, [ShiftUpdater()])
    optimized, model = make_sim(mock_state.copy(), True, [ShiftUpdater()])
    standard.run(2)
    optimized.run(2)
    cp.testing.assert_allclose(standard.state.local.r, optimized.state.local.r, atol=1e-14, rtol=1e-14)
    cp.testing.assert_allclose(standard.state.local.p, optimized.state.local.p, atol=1e-14, rtol=1e-14)
    assert len(model.calls) == 4


@pytest.mark.parametrize('fields', [frozenset(), frozenset(('p',)), frozenset(('spin.spins',))])
def test_unrelated_updater_preserves_force_budget(mock_state, fields):
    class Updater(ShiftUpdater):
        def update(self, state, candidate):
            return fields
    sim, model = make_sim(mock_state, True, [Updater()])
    sim.run(3)
    assert len(model.calls) == 4


def test_integrator_owns_forces_across_provider_buffer_reuse(mock_state):
    sim, model = make_sim(mock_state, True, [])
    sim.step()
    forces = sim.ensemble._current_forces.copy()
    model.results[FORCES].fill(1000)
    cp.testing.assert_array_equal(sim.ensemble._current_forces, forces)


def test_explicit_unknown_invalidation_refreshes(mock_state):
    sim, model = make_sim(mock_state, True, [])
    sim.step()
    mock_state.local.r += 0.01
    sim.invalidate_caches()
    sim.step()
    assert len(model.calls) == 4


def test_updater_exception_discards_pre_update_forces(mock_state):
    class Broken(ShiftUpdater):
        def update(self, state, candidate):
            state.local.r += 0.1
            raise RuntimeError('updater failed')
    sim, model = make_sim(mock_state, True, [Broken()])
    with pytest.raises(RuntimeError, match='updater failed'):
        sim.step()
    assert sim.ensemble._current_forces is None
    assert not model.results


def test_next_updater_observes_previous_mutation(mock_state):
    sim, model = make_sim(mock_state, True, [])
    class ReadUpdater(ShiftUpdater):
        def update(self, state, candidate):
            result = sim.ensemble.force_evaluator.compute(state, candidate.conditions, [FORCES])
            cp.testing.assert_array_equal(result[FORCES], -state.local.r)
            return frozenset()
    sim.updaters = [ShiftUpdater(), ReadUpdater()]
    sim.step()
    assert len(model.calls) == 3


def test_parameter_change_refreshes_saved_verlet_force(mock_state):
    standard, reference = make_sim(mock_state.copy(), False, [])
    optimized, model = make_sim(mock_state.copy(), True, [])
    standard.step()
    optimized.step()
    reference.stiffness = model.stiffness = 2.0
    standard.step()
    optimized.step()
    cp.testing.assert_allclose(standard.state.local.r, optimized.state.local.r, atol=1e-14, rtol=1e-14)
    cp.testing.assert_allclose(standard.state.local.p, optimized.state.local.p, atol=1e-14, rtol=1e-14)
    assert len(model.calls) == 4


def test_failed_fresh_blocks_reuse_of_pre_drift_force(mock_state):
    sim, model = make_sim(mock_state, True, [])
    sim.step()
    evaluator = sim.ensemble.force_evaluator
    fresh = evaluator.compute_fresh
    def fail(*args, **kwargs):
        raise RuntimeError('inference failed')
    evaluator.compute_fresh = fail
    with pytest.raises(RuntimeError, match='inference failed'):
        sim.step()
    evaluator.compute_fresh = fresh
    before = len(model.calls)
    with pytest.raises(RuntimeError, match="fresh checkpoint"):
        sim.step()
    assert len(model.calls) == before and sim.step_count == 1
