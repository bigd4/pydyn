from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces.properties import MAGNETIC_ENERGY, POTENTIAL_ENERGY
from pydyn.mc.energy import ForceEvaluatorEnergy
from pydyn.mc.proposal import ArrayPatch, PatchProposal
from pydyn.mc.sampler import MetropolisSampler, MoveSchedule


class ScalarArrayState:
    def __init__(self, value):
        self.value = np.asarray([value], dtype=float)


class ScalarPatchMove:
    def __init__(self, new_value, name="scalar"):
        self.new_value = new_value
        self.name = name

    def validate(self, state, conditions):
        pass

    def propose(self, state, conditions, rng):
        old = state.value[0].copy()
        new = np.asarray(self.new_value)
        return PatchProposal(
            state,
            [ArrayPatch(state.value, 0, old, new)],
            metadata={"move": self.name, "old": float(old), "new": self.new_value},
        )

    def default_attempts(self, state):
        return 1

    def state_dict(self):
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "new_value": self.new_value,
        }


class RandomWalkMove(ScalarPatchMove):
    def __init__(self, step_size=0.75, name="random_walk"):
        super().__init__(new_value=None, name=name)
        self.step_size = step_size

    def propose(self, state, conditions, rng):
        old = state.value[0].copy()
        new = float(old + self.step_size * rng.normal())
        return PatchProposal(
            state,
            [ArrayPatch(state.value, 0, old, np.asarray(new))],
            metadata={"move": self.name, "old": float(old), "new": new},
        )

    def state_dict(self):
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "step_size": self.step_size,
        }


class SquareEnergy:
    def __init__(self, local_delta=None):
        self.local_delta = local_delta
        self.total_calls = 0
        self.invalidations = 0

    def validate(self, state, conditions):
        pass

    def total_energy(self, state, conditions):
        self.total_calls += 1
        return float(state.value[0] ** 2)

    def delta_energy(self, state, proposal, conditions):
        if self.local_delta is None:
            return None
        return self.local_delta

    def invalidate(self):
        self.invalidations += 1


class SignTarget:
    def validate(self, conditions):
        pass

    def log_weight_ratio(self, delta_energy, state, proposal, conditions):
        return -np.inf if delta_energy > 0 else 0.0


def scalar_conditions(temperature=1.0):
    return SimpleNamespace(target_temp=temperature)


def scalar_sampler(new_value, seed=4, energy=None):
    return MetropolisSampler(
        moves=[ScalarPatchMove(new_value)],
        energy=energy or SquareEnergy(),
        target=SignTarget(),
        seed=seed,
    )


def test_sampler_accepts_downhill_move_and_updates_statistics():
    state = ScalarArrayState(2.0)
    sampler = scalar_sampler(new_value=0.0)
    sampler.initialize(state, scalar_conditions())

    assert sampler.attempt(state, scalar_conditions()) is True

    assert float(state.value[0]) == 0.0
    assert sampler.attempt_count == 1
    assert sampler.statistics["scalar"].accepted == 1
    assert sampler.statistics["scalar"].rejected == 0


def test_sampler_rejects_nonfinite_trial_and_restores_state():
    state = ScalarArrayState(2.0)
    energy = SquareEnergy()
    sampler = scalar_sampler(new_value=float("nan"), energy=energy)
    sampler.initialize(state, scalar_conditions())

    assert sampler.attempt(state, scalar_conditions()) is False

    assert float(state.value[0]) == 2.0
    assert sampler.statistics["scalar"].rejected == 1
    assert energy.invalidations == 2


def test_sampler_rejects_nonfinite_force_evaluator_trial_and_restores_state():
    class ScalarForceModel(ForceModel):
        implemented_properties = [MAGNETIC_ENERGY]

        def compute(self, state, context, properties=None):
            self.results = {MAGNETIC_ENERGY: state.value[0] ** 2}

    state = ScalarArrayState(2.0)
    energy = ForceEvaluatorEnergy(
        ForceEvaluator.from_model(ScalarForceModel()), [MAGNETIC_ENERGY]
    )
    sampler = scalar_sampler(new_value=float("nan"), energy=energy)
    sampler.initialize(state, scalar_conditions())

    assert sampler.attempt(state, scalar_conditions()) is False
    assert float(state.value[0]) == 2.0
    assert sampler.attempt_count == 1


def test_sampler_rejects_uphill_move_and_restores_energy_cache():
    state = ScalarArrayState(1.0)
    energy = SquareEnergy()
    sampler = scalar_sampler(new_value=2.0, energy=energy)
    sampler.initialize(state, scalar_conditions())

    assert sampler.attempt(state, scalar_conditions()) is False

    assert float(state.value[0]) == 1.0
    assert sampler.current_energy == pytest.approx(1.0)
    assert energy.invalidations == 2


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_sampler_exception_rolls_back_without_consuming_attempt(error):
    failure = error("trial failed")

    class RaisingEnergy(SquareEnergy):
        def total_energy(self, state, conditions):
            if self.total_calls:
                raise failure
            return super().total_energy(state, conditions)

    state = ScalarArrayState(1.0)
    energy = RaisingEnergy()
    sampler = scalar_sampler(new_value=0.0, energy=energy)
    sampler.initialize(state, scalar_conditions())

    with pytest.raises(error) as caught:
        sampler.attempt(state, scalar_conditions())
    assert caught.value is failure

    assert float(state.value[0]) == 1.0
    assert sampler.attempt_count == 0
    assert sampler.statistics["scalar"].attempted == 0
    assert energy.invalidations == 2


def test_split_trial_preserves_disconnect_after_repeated_cleanup():
    """A failed second provider must not hide the trial error on rollback.
    第二组断连且反复清理失败时，回滚应保留最初的试算异常。
    """
    timeout = TimeoutError("spin response timed out")
    disconnect = ConnectionError("trial service disconnected")

    class Spring(ForceModel):
        def compute(self, state, context, properties=None):
            self.results = {POTENTIAL_ENERGY: state.value[0] ** 2}

    class RemoteSpin(ForceModel):
        offline = False
        failed_cleanups = 0

        def compute(self, state, context, properties=None):
            if state.value[0] == 0.0:
                self.offline = True
                raise disconnect from timeout
            self.results = {MAGNETIC_ENERGY: -0.25}

        def invalidate_results(self):
            super().invalidate_results()
            if self.offline:
                self.failed_cleanups += 1
                raise BrokenPipeError("release after disconnect")

    state = ScalarArrayState(1.0)
    spring, spin = Spring(), RemoteSpin()
    routes = {POTENTIAL_ENERGY: spring, MAGNETIC_ENERGY: spin}
    evaluator = ForceEvaluator(ForceRegistry(routes))
    sampler = scalar_sampler(0.0, energy=ForceEvaluatorEnergy(evaluator, routes))
    sampler.initialize(state, scalar_conditions())
    with pytest.raises(ConnectionError) as failure:
        sampler.attempt(state, scalar_conditions())
    assert failure.value is disconnect
    assert disconnect.__cause__ is timeout
    assert spin.failed_cleanups > 0
    assert not evaluator.results and not spring.results and not spin.results
    assert state.value[0] == 1.0 and sampler.current_energy == 0.75
    assert sampler.attempt_count == sampler.statistics["scalar"].attempted == 0


@pytest.mark.parametrize(
    "moves, weights, error",
    [
        ([], None, "move"),
        ([ScalarPatchMove(0.0)], [0.0], "weight"),
        ([ScalarPatchMove(0.0)], [np.nan], "weight"),
        ([ScalarPatchMove(0.0)], [True], "weight"),
        (
            [ScalarPatchMove(0.0), ScalarPatchMove(1.0)],
            None,
            "unique",
        ),
    ],
)
def test_move_schedule_rejects_invalid_configuration(moves, weights, error):
    with pytest.raises((TypeError, ValueError), match=error):
        MoveSchedule(moves, weights)


def test_move_schedule_uses_weights_and_per_move_statistics():
    state = ScalarArrayState(1.0)
    sampler = MetropolisSampler(
        moves=[ScalarPatchMove(0.0, "first"), ScalarPatchMove(0.0, "second")],
        weights=[1.0, 3.0],
        energy=SquareEnergy(),
        target=SignTarget(),
        seed=19,
    )
    sampler.initialize(state, scalar_conditions())

    sampler.run_attempts(state, scalar_conditions(), 20)

    assert sampler.attempt_count == 20
    assert set(sampler.statistics) == {"first", "second"}
    assert sum(item.attempted for item in sampler.statistics.values()) == 20
    assert sampler.statistics["second"].attempted > sampler.statistics["first"].attempted
    assert sampler.acceptance_rate == pytest.approx(1.0)


def test_local_delta_rejection_never_applies_proposal():
    class RecordingProposal(PatchProposal):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.apply_calls = 0

        def apply(self):
            self.apply_calls += 1
            super().apply()

    class RecordingMove(ScalarPatchMove):
        def propose(self, state, conditions, rng):
            old = state.value[0].copy()
            self.proposal = RecordingProposal(
                state,
                [ArrayPatch(state.value, 0, old, np.asarray(self.new_value))],
                metadata={"move": self.name},
            )
            return self.proposal

    state = ScalarArrayState(1.0)
    move = RecordingMove(2.0)
    energy = SquareEnergy(local_delta=3.0)
    sampler = MetropolisSampler(
        [move], energy=energy, target=SignTarget(), seed=4
    )
    sampler.initialize(state, scalar_conditions())

    assert sampler.attempt(state, scalar_conditions()) is False

    assert move.proposal.apply_calls == 0
    assert move.proposal.status == "reverted"
    assert energy.total_calls == 1
    assert float(state.value[0]) == 1.0


def test_synchronize_recomputes_energy_after_external_state_change():
    state = ScalarArrayState(1.0)
    sampler = scalar_sampler(new_value=0.0)
    sampler.initialize(state, scalar_conditions())
    state.value[0] = 3.0

    sampler.synchronize(state, scalar_conditions())

    assert sampler.current_energy == pytest.approx(9.0)


def test_synchronize_rejects_uninitialized_or_different_state():
    state = ScalarArrayState(1.0)
    sampler = scalar_sampler(new_value=0.0)
    with pytest.raises(RuntimeError, match="initialized"):
        sampler.synchronize(state, scalar_conditions())
    sampler.initialize(state, scalar_conditions())

    with pytest.raises(ValueError, match="different state"):
        sampler.synchronize(ScalarArrayState(1.0), scalar_conditions())


def test_sampler_state_dict_restores_deterministic_continuation():
    conditions = scalar_conditions()
    state = ScalarArrayState(1.5)
    sampler = MetropolisSampler(
        [RandomWalkMove()], energy=SquareEnergy(), target=SignTarget(), seed=81
    )
    sampler.initialize(state, conditions)
    sampler.run_attempts(state, conditions, 15)
    checkpoint_state = state.value.copy()
    checkpoint_sampler = sampler.state_dict()

    expected_decisions = sampler.run_attempts(state, conditions, 20)
    expected_value = state.value.copy()
    expected_state_dict = sampler.state_dict()

    restored_state = ScalarArrayState(checkpoint_state[0])
    restored = MetropolisSampler(
        [RandomWalkMove()], energy=SquareEnergy(), target=SignTarget(), seed=999
    )
    restored.load_state_dict(checkpoint_sampler, restored_state, conditions)
    actual_decisions = restored.run_attempts(restored_state, conditions, 20)

    assert actual_decisions == expected_decisions
    np.testing.assert_array_equal(restored_state.value, expected_value)
    assert restored.state_dict() == expected_state_dict


def test_sampler_restore_rejects_move_configuration_mismatch():
    conditions = scalar_conditions()
    state = ScalarArrayState(1.0)
    sampler = MetropolisSampler(
        [RandomWalkMove(0.5)], energy=SquareEnergy(), target=SignTarget(), seed=2
    )
    sampler.initialize(state, conditions)
    saved = sampler.state_dict()
    restored = MetropolisSampler(
        [RandomWalkMove(0.75)], energy=SquareEnergy(), target=SignTarget(), seed=2
    )

    with pytest.raises(ValueError, match="schedule"):
        restored.load_state_dict(saved, ScalarArrayState(1.0), conditions)


def test_sampler_restore_rejects_state_with_wrong_current_energy():
    conditions = scalar_conditions()
    state = ScalarArrayState(1.0)
    sampler = scalar_sampler(new_value=0.0)
    sampler.initialize(state, conditions)
    saved = sampler.state_dict()
    restored = scalar_sampler(new_value=0.0)

    with pytest.raises(ValueError, match="current_energy"):
        restored.load_state_dict(saved, ScalarArrayState(2.0), conditions)


def test_sampler_applies_asymmetric_log_proposal_ratio():
    class RatioMove(ScalarPatchMove):
        def propose(self, state, conditions, rng):
            proposal = super().propose(state, conditions, rng)
            proposal.log_proposal_ratio = -1000.0
            return proposal

    class FlatEnergy(SquareEnergy):
        def total_energy(self, state, conditions):
            self.total_calls += 1
            return 0.0

    class FlatTarget(SignTarget):
        def log_weight_ratio(self, delta_energy, state, proposal, conditions):
            return 0.0

    state = ScalarArrayState(1.0)
    sampler = MetropolisSampler(
        [RatioMove(2.0)], energy=FlatEnergy(), target=FlatTarget(), seed=4
    )
    sampler.initialize(state, scalar_conditions())

    assert sampler.attempt(state, scalar_conditions()) is False
    assert float(state.value[0]) == 1.0


def test_sampler_rejects_nonfinite_initial_energy():
    state = ScalarArrayState(float("nan"))
    sampler = scalar_sampler(new_value=0.0)

    with pytest.raises(ValueError, match="current_energy"):
        sampler.initialize(state, scalar_conditions())


@pytest.mark.parametrize('new_value, accepted, expected', [(0.0, True, 0.0), (3.0, False, 4.0)])
def test_trial_refreshes_cached_energy(new_value, accepted, expected):
    class CachedSquareEnergy(SquareEnergy):
        def total_energy(self, state, conditions):
            if not hasattr(self, 'cached'):
                self.cached = super().total_energy(state, conditions)
            return self.cached

        def invalidate(self):
            self.__dict__.pop('cached', None)
            super().invalidate()

    state = ScalarArrayState(2.0)
    energy = CachedSquareEnergy()
    sampler = scalar_sampler(new_value, energy=energy)
    sampler.initialize(state, scalar_conditions())
    assert sampler.attempt(state, scalar_conditions()) is accepted
    assert sampler.current_energy == expected
    assert float(state.value[0]) == (new_value if accepted else 2.0)
    assert energy.total_energy(state, scalar_conditions()) == expected
