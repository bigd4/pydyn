from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.context import SimulationContext
from pydyn.forces.base import ForceModel
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces.properties import FORCES, MAGNETIC_ENERGY, POTENTIAL_ENERGY
from pydyn.mc.energy import ForceEvaluatorEnergy
from pydyn.mc.proposal import ArrayPatch, PatchProposal
from pydyn.mc.targets import CanonicalTarget


class QuadraticEnergyModel(ForceModel):
    implemented_properties = [MAGNETIC_ENERGY]

    @staticmethod
    def expected(state):
        return float(cp.sum(state.local.r**2))

    def compute(self, state, context, properties=None):
        self.results = {MAGNETIC_ENERGY: cp.sum(state.local.r**2)}


def test_force_evaluator_energy_sums_requested_scalar_properties(mock_state):
    class ConstantEnergyModel(ForceModel):
        implemented_properties = [POTENTIAL_ENERGY]

        def compute(self, state, context, properties=None):
            self.results = {POTENTIAL_ENERGY: cp.asarray(1.25)}

    evaluator = ForceEvaluator(
        ForceRegistry(
            {
                MAGNETIC_ENERGY: QuadraticEnergyModel(),
                POTENTIAL_ENERGY: ConstantEnergyModel(),
            }
        )
    )
    energy = ForceEvaluatorEnergy(
        evaluator, [MAGNETIC_ENERGY, POTENTIAL_ENERGY]
    )

    assert energy.total_energy(mock_state, SimulationContext()) == pytest.approx(
        QuadraticEnergyModel.expected(mock_state) + 1.25
    )


@pytest.mark.parametrize(
    "value",
    [True, "300", None, 0.0, -1.0, float("nan"), float("inf")],
)
def test_canonical_target_rejects_invalid_temperature(value):
    conditions = SimpleNamespace(target_temp=value)

    with pytest.raises((TypeError, ValueError)):
        CanonicalTarget().validate(conditions)


def test_canonical_target_uses_log_metropolis_ratio():
    conditions = SimpleNamespace(target_temp=300.0)

    ratio = CanonicalTarget().log_weight_ratio(
        0.2, state=None, proposal=None, conditions=conditions
    )

    assert ratio == pytest.approx(-0.2 / (Constants.kB * 300.0))


@pytest.mark.parametrize("delta", [True, "0.2", np.nan, np.inf, -np.inf])
def test_canonical_target_rejects_nonfinite_real_energy_delta(delta):
    with pytest.raises((TypeError, ValueError), match="delta_energy"):
        CanonicalTarget().log_weight_ratio(
            delta,
            state=None,
            proposal=None,
            conditions=SimpleNamespace(target_temp=300.0),
        )


def test_force_evaluator_energy_rejects_empty_properties():
    with pytest.raises(ValueError, match="properties"):
        ForceEvaluatorEnergy(
            ForceEvaluator.from_model(QuadraticEnergyModel()), []
        )


@pytest.mark.parametrize(
    "bad_value",
    [True, cp.asarray([1.0]), cp.asarray(float("nan")), float("inf")],
)
def test_force_evaluator_energy_rejects_nonfinite_or_nonscalar_values(
    mock_state, bad_value
):
    class InvalidEnergyModel(ForceModel):
        implemented_properties = [MAGNETIC_ENERGY]

        def compute(self, state, context, properties=None):
            self.results = {MAGNETIC_ENERGY: bad_value}

    energy = ForceEvaluatorEnergy(
        ForceEvaluator.from_model(InvalidEnergyModel()), [MAGNETIC_ENERGY]
    )

    with pytest.raises((TypeError, ValueError), match=MAGNETIC_ENERGY):
        energy.total_energy(mock_state, SimulationContext())


def test_force_evaluator_energy_uses_provider_local_delta(mock_state):
    class LocalEnergyModel(QuadraticEnergyModel):
        def delta_energy(self, state, proposal, context, property_name):
            assert proposal.status == "pending"
            assert property_name == MAGNETIC_ENERGY
            old = float(proposal.metadata["old"])
            new = float(proposal.metadata["new"])
            return new**2 - old**2

    proposal = PatchProposal(
        mock_state,
        [ArrayPatch(mock_state.local.r, (0, 0), cp.asarray(0.0), cp.asarray(2.0))],
        metadata={"old": 0.0, "new": 2.0},
    )
    energy = ForceEvaluatorEnergy(
        ForceEvaluator.from_model(LocalEnergyModel()), [MAGNETIC_ENERGY]
    )

    assert energy.delta_energy(
        mock_state, proposal, SimulationContext()
    ) == pytest.approx(4.0)
    assert proposal.status == "pending"
    assert float(mock_state.local.r[0, 0]) == 0.0


def test_force_evaluator_energy_falls_back_for_multiple_providers(mock_state):
    evaluator = ForceEvaluator(
        ForceRegistry(
            {
                MAGNETIC_ENERGY: QuadraticEnergyModel(),
                POTENTIAL_ENERGY: QuadraticEnergyModel(),
            }
        )
    )
    energy = ForceEvaluatorEnergy(
        evaluator, [MAGNETIC_ENERGY, POTENTIAL_ENERGY]
    )

    assert energy.delta_energy(mock_state, object(), SimulationContext()) is None


def test_force_evaluator_energy_invalidate_clears_provider_cache(mock_state):
    model = QuadraticEnergyModel()
    evaluator = ForceEvaluator.from_model(model)
    energy = ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY])
    energy.total_energy(mock_state, SimulationContext())

    energy.invalidate()

    assert evaluator.results == {}
    assert model.results == {}
    assert model.state is None


@pytest.mark.parametrize("through_mc", [False, True])
def test_failed_release_still_invalidates_other_selected_providers(mock_state, through_mc):
    failure = ConnectionError("cannot release remote energy")

    class RemoteEnergy(ForceModel):
        def compute(self, state, context, properties=None):
            self.results = {POTENTIAL_ENERGY: cp.asarray(1.25)}

        def invalidate_results(self):
            raise failure

    class Spring(ForceModel):
        def compute(self, state, context, properties=None):
            self.results = {FORCES: -state.local.r}

    remote, spin, spring = RemoteEnergy(), QuadraticEnergyModel(), Spring()
    evaluator = ForceEvaluator(ForceRegistry({
        POTENTIAL_ENERGY: remote, MAGNETIC_ENERGY: spin, FORCES: spring,
    }))
    energy = ForceEvaluatorEnergy(evaluator, [POTENTIAL_ENERGY, MAGNETIC_ENERGY])
    evaluator.compute(mock_state, None, [FORCES])
    energy.total_energy(mock_state, SimulationContext())
    with pytest.raises(ConnectionError) as error:
        (energy if through_mc else evaluator).invalidate()
    assert error.value is failure
    assert not evaluator.results and not remote.results and not spin.results
    assert bool(spring.results) is through_mc
