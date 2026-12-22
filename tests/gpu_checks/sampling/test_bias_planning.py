"""Property requests through the pyGAS compatibility evaluator during NPT."""
import cupy as cp
import pytest

from pydyn.bias import BiasedForceEvaluator
from pydyn.constants import Constants
from pydyn.dynamics.ensembles.npt import BoxMomentumOp, MomentumOp, MTTKNPT
from pydyn.forces import ForceEvaluator, ForceModel, ForceRegistry
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from tests.test_force_cache import CountingForceModel
from .engine import make_sim
from .models import PairCV, fixture_config


def _npt(*, explicit_energy):
    sim, bias, _ = make_sim(PairCV(), fixture_config("cvonly"), "npt")
    dynamics, energy = CountingForceModel(), CountingForceModel()
    registry = ForceRegistry({FORCES: dynamics, VIRIAL: dynamics}, default_model=energy)
    if explicit_energy:
        registry.register(POTENTIAL_ENERGY, energy)
    route = BiasedForceEvaluator(ForceEvaluator(registry), bias)
    sim.ensemble = MTTKNPT(sim.ensemble.t_tau, sim.ensemble.barostat, route)
    return sim, bias, dynamics, energy


_BATCHED = [{FORCES, VIRIAL}, {FORCES, VIRIAL}]
_SEPARATE = [{VIRIAL}, {FORCES}, {FORCES}, {VIRIAL}]


@pytest.mark.parametrize("explicit_energy", [True, False], ids=["fixed", "fallback"])
def test_npt_lookahead_with_separate_energy_provider(explicit_energy):
    sim, bias, dynamics, energy = _npt(explicit_energy=explicit_energy)
    sim.prepare()
    sim.step()
    # V then F at the old geometry, F then V at the new geometry.
    expected = _BATCHED if explicit_energy else _SEPARATE
    assert dynamics.calls == expected
    assert not energy.calls
    cp.testing.assert_array_equal(sim.get_potential_energy(), .5 * cp.sum(sim.state.local.r ** 2))
    assert energy.calls == [{POTENTIAL_ENERGY}]
    assert dynamics.calls == expected
    assert bias.runtime.model_calls == bias.runtime.revision == 2


class Drag(ForceModel):
    """Linear drag at 1/ps and its virial depend on the current momenta."""
    implemented_properties = [FORCES, VIRIAL]
    cache_state_fields = frozenset({"atom.position", "atom.momentum"})
    cache_context_fields = frozenset()

    def __init__(self):
        super().__init__()
        self.calls = []

    def compute(self, state, context, properties=None):
        props, needed = self.begin_compute(state, context, properties)
        if needed:
            self.calls.append(frozenset(props))
            forces = -state.local.p / Constants.e_to_mv2
            values = {FORCES: forces, VIRIAL: state.local.r.T @ forces}
            self.results.update({prop: values[prop] for prop in props})


@pytest.mark.parametrize("model", [CountingForceModel, Drag], ids=["geometry", "momentum"])
def test_split_npt_preserves_other_route_until_its_inputs_change(model):
    sim, bias, dynamics, energy = _npt(explicit_energy=False)
    independent = model()
    outer = BiasedForceEvaluator(ForceEvaluator.from_model(independent), bias)
    inner = sim.ensemble.force_evaluator
    config = sim.ensemble.barostat
    # Split both half-steps symmetrically. Only the inner kick writes atomic
    # momentum between the first outer virial and the first outer force.
    half = [(BoxMomentumOp(outer, config), .25), (BoxMomentumOp(inner, config), .25),
            (MomentumOp(inner, config), .25), (MomentumOp(outer, config), .25)]
    ops = sim.ensemble.op_list
    ops[6:8] = half[::-1]
    ops[2:4] = half
    sim.step()
    assert independent.calls == (_SEPARATE if model is Drag else _BATCHED)
    assert dynamics.calls == _SEPARATE
    assert not energy.calls
    assert bias.runtime.model_calls == bias.runtime.revision == 2
