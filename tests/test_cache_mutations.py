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

    def update(self, state, context, completed_step):
        if completed_step == 1:
            state.r[0, 0] += 0.2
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
    cp.testing.assert_allclose(standard.state.r, optimized.state.r, atol=1e-14, rtol=1e-14)
    cp.testing.assert_allclose(standard.state.p, optimized.state.p, atol=1e-14, rtol=1e-14)
    assert len(model.calls) == 4


@pytest.mark.parametrize('fields', [frozenset(), frozenset(('p',)), frozenset(('spin.spins',))])
def test_unrelated_updater_preserves_force_budget(mock_state, fields):
    class Updater(ShiftUpdater):
        def update(self, state, context, completed_step):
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
    mock_state.r += 0.01
    sim.invalidate_caches()
    sim.step()
    assert len(model.calls) == 4


def test_updater_exception_discards_pre_update_forces(mock_state):
    class Broken(ShiftUpdater):
        def update(self, state, context, completed_step):
            state.r += 0.1
            raise RuntimeError('updater failed')
    sim, model = make_sim(mock_state, True, [Broken()])
    with pytest.raises(RuntimeError, match='updater failed'):
        sim.step()
    assert sim.ensemble._current_forces is None
    assert not model.results


def test_next_updater_observes_previous_mutation(mock_state):
    sim, model = make_sim(mock_state, True, [])
    class ReadUpdater(ShiftUpdater):
        def update(self, state, context, completed_step):
            result = sim.ensemble.force_evaluator.compute(state, context, [FORCES])
            cp.testing.assert_array_equal(result[FORCES], -state.r)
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
    cp.testing.assert_allclose(standard.state.r, optimized.state.r, atol=1e-14, rtol=1e-14)
    cp.testing.assert_allclose(standard.state.p, optimized.state.p, atol=1e-14, rtol=1e-14)
    assert len(model.calls) == 4


def test_a_failed_step_refuses_to_continue(mock_state):
    """A half step is not resumable by keeping to step.

    The force evaluation failed *inside* the step, so the clock never advanced while
    the thermostat may already have drawn noise -- the state and the clock disagree.
    Continuing would carry that inconsistency forward, so the driver refuses until a
    checkpoint restore supplies a consistent state.

    The "do not reuse a pre-drift force" concern this test used to cover now belongs to
    the restore path: a restored driver starts from a fresh cache, which
    ``test_pimd_resume_end_to_end`` exercises.

    求力在步中间失败，时钟未推进而恒温器可能已抽噪声——状态与时钟不一致。继续会把不一致带下去，
    因此 driver 拒绝，直到用检查点恢复出一个一致的状态。"不复用漂移前的力"这一点现在属于恢复
    路径：恢复后的 driver 从空缓存开始，由 ``test_pimd_resume_end_to_end`` 覆盖。
    """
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

    assert sim._failed is True
    with pytest.raises(RuntimeError, match='requires a fresh checkpoint restore'):
        sim.step()
