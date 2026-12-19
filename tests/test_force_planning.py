"""Request batching must preserve the physical state at every read."""
import cupy as cp
import pytest

from pydyn.context import SimulationContext
from pydyn.dynamics import Simulation, operator_effects
from pydyn.dynamics.ensembles.base import Ensemble, Operator, PositionOp
from pydyn.forces.evaluator import ForceEvaluator, ForceRegistry
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from tests.test_force_cache import CountingForceModel


class ReadPropertyOp(Operator):
    planning_mode = 'read_then_write'
    reads = ()
    modifies = ()

    def __init__(self, evaluator, prop):
        self.force_evaluator = evaluator
        self.required_properties = (prop,)
        self.values = []

    def apply(self, state, context, dt):
        result = self.force_evaluator.compute(state, context, list(self.required_properties))
        self.values.append({k: v.copy() for k, v in result.items()})


def run_ops(state, ops):
    ensemble = Ensemble()
    ensemble.op_list = [(op, 1.0) for op in ops]
    ensemble.step(state, SimulationContext(), 0.01)
    return ensemble


def test_same_input_properties_are_batched(mock_state):
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    mock_state.local.p.fill(1)
    energy = ReadPropertyOp(evaluator, POTENTIAL_ENERGY)
    initial_energy = float(0.5 * cp.sum(mock_state.local.r ** 2))
    run_ops(mock_state, [ReadPropertyOp(evaluator, FORCES), energy,
                         PositionOp(), ReadPropertyOp(evaluator, FORCES)])
    assert model.calls == [frozenset((FORCES, POTENTIAL_ENERGY)), frozenset((FORCES,))]
    assert float(energy.values[0][POTENTIAL_ENERGY]) == initial_energy


def test_geometry_write_splits_requests(mock_state):
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    mock_state.local.p.fill(1)
    energy = ReadPropertyOp(evaluator, POTENTIAL_ENERGY)
    run_ops(mock_state, [ReadPropertyOp(evaluator, FORCES), PositionOp(), energy])
    assert model.calls == [frozenset((FORCES,)), frozenset((POTENTIAL_ENERGY,))]
    assert float(energy.values[0][POTENTIAL_ENERGY]) == float(0.5 * cp.sum(mock_state.local.r ** 2))


def test_unknown_subclass_does_not_inherit_planning_contract(mock_state):
    class Opaque(ReadPropertyOp):
        pass
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    run_ops(mock_state, [ReadPropertyOp(evaluator, FORCES), Opaque(evaluator, POTENTIAL_ENERGY)])
    assert model.calls == [frozenset((FORCES,)), frozenset((POTENTIAL_ENERGY,))]


def test_provider_routes_stay_independent(mock_state):
    a, b = CountingForceModel(), CountingForceModel()
    evaluator = ForceEvaluator(ForceRegistry({FORCES: a, POTENTIAL_ENERGY: b, VIRIAL: a}))
    run_ops(mock_state, [ReadPropertyOp(evaluator, FORCES), ReadPropertyOp(evaluator, POTENTIAL_ENERGY),
                         ReadPropertyOp(evaluator, VIRIAL)])
    assert a.calls == [frozenset((FORCES, VIRIAL))]
    assert b.calls == [frozenset((POTENTIAL_ENERGY,))]


def test_scoped_requests_are_restored_after_error(mock_state):
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    with pytest.raises(RuntimeError):
        with evaluator.planned_requests(mock_state, {model: (FORCES, POTENTIAL_ENERGY)}):
            raise RuntimeError('abort')
    evaluator.compute(mock_state, None, [FORCES])
    assert model.calls == [frozenset((FORCES,))]


def test_plan_recompiles_after_route_change(mock_state):
    model, other = CountingForceModel(), CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    ops = [ReadPropertyOp(evaluator, FORCES), ReadPropertyOp(evaluator, POTENTIAL_ENERGY)]
    ensemble = run_ops(mock_state, ops)
    evaluator.registry.register(POTENTIAL_ENERGY, other)
    ensemble.step(mock_state, SimulationContext(), 0.01)
    assert other.calls == [frozenset((POTENTIAL_ENERGY,))]
    assert len(model.calls) == 1  # still valid, not forced by the new plan


def test_npt_unions_force_and_virial_per_geometry(mock_state):
    from pydyn.dynamics.ensembles.npt import MTTKNPT
    from pydyn.dynamics.ensembles.barostat import BarostatConfig
    from pydyn.context import TargetStress
    from pydyn.dynamics.driver import Simulation
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    sim = Simulation(state=mock_state, ensemble=MTTKNPT(0.1, BarostatConfig.iso(1.0), evaluator),
                     context=SimulationContext(target_temp=300.0,
                         target_stress=TargetStress.constant({'x': 0.0, 'y': 0.0, 'z': 0.0})),
                     initializer=[], dt=0.001)
    sim.step()
    assert model.calls == [frozenset((FORCES, VIRIAL)), frozenset((FORCES, VIRIAL))]


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("unknown", ["reads", "modifies"])
def test_unknown_effects_block_lookahead(mock_state, prepared, unknown):
    # A user wraps a property read in a callback whose other effects are unknown.
    # Explicit planning_mode alone must not move a later request across the call.
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    first = ReadPropertyOp(evaluator, FORCES)
    middle = ReadPropertyOp(evaluator, VIRIAL)
    setattr(middle, unknown, None)
    last = ReadPropertyOp(evaluator, POTENTIAL_ENERGY)
    ensemble = Ensemble()
    ensemble.op_list = [(op, 1.) for op in (first, middle, last)]
    sim = Simulation(mock_state, SimulationContext(), 0.001, [], ensemble)
    if prepared:
        sim.prepare()
    sim.run(1)
    assert model.calls == [frozenset([prop]) for prop in (FORCES, VIRIAL, POTENTIAL_ENERGY)]


def test_operator_effects_and_prepared_route(mock_state):
    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    read = ReadPropertyOp(evaluator, FORCES)
    effects = operator_effects(read)
    assert effects.reads == effects.writes == ()
    assert effects.force_evaluator is evaluator and effects.required_properties == (FORCES,)
    assert not model.calls

    class Measure(Operator):
        reads = ("local.r", "atom.position", "m", "system.cell")
        modifies = ()

        def apply(self, state, context, dt):
            self.value = cp.sum(state.local.r ** 2 * state.local.m[:, None]) / state.volume

    measure = Measure()
    effects = operator_effects(measure)
    assert effects.reads == ("atom.position", "atom.mass", "system.cell")
    assert effects.writes == () and effects.force_evaluator is None
    ensemble = Ensemble()
    ensemble.op_list = [(read, 1.), (measure, 1.)]
    sim = Simulation(mock_state, SimulationContext(), 0.001, [], ensemble)
    sim.prepare()
    sim.run(1)
    # Reconfiguring the set of observations requires preparing again.
    measure.reads += ("atom.momentum",)
    with pytest.raises(RuntimeError, match="prepare"):
        sim.step()
    assert sim.step_count == 1


@pytest.mark.parametrize("declaration", ["r", "local.r", "atom.position"])
def test_provider_dependency_ids_follow_live_owner(mock_state, declaration):
    model = CountingForceModel()
    model.cache_state_fields = frozenset({"atom.position"})
    evaluator = ForceEvaluator.from_model(model)
    ops = [ReadPropertyOp(evaluator, FORCES), PositionOp(),
           ReadPropertyOp(evaluator, POTENTIAL_ENERGY)]
    mock_state.local.p.fill(1)
    run_ops(mock_state, ops)
    assert model.calls == [frozenset([FORCES]), frozenset([POTENTIAL_ENERGY])]
    mock_state.local.r = mock_state.local.r + 0.5
    evaluator.invalidate({declaration})
    assert not model.results
    packet = evaluator.compute(mock_state, None, [FORCES])
    cp.testing.assert_array_equal(packet[FORCES], -mock_state.local.r)
