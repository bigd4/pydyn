"""Check physical inputs on real compositions and events on the running driver."""
from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics import (
    BarostatConfig, Ensemble, MaxwellBoltzmannDistribution, MTTKNPH, MTTKNPT,
    NoseHooverChainThermostatOp, NVTBerendsen, PositionOp, Simulation, TSPINNVT,
)
from pydyn.dynamics._boundaries import component_reductions, operator_reductions
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import VIRIAL
from tests.test_force_cache import CountingForceModel


PISTON = ("piston_kinetic_before_scale", "piston_kinetic_after_scale")
PRESSURE = (VIRIAL, "kinetic_virial")


def test_npt_substeps_and_completed_step_events(mock_state):
    events = []

    class Hook:
        def before_step(self, sim):
            events.append("before_step")

        def geometry_changed(self, state, context, fields):
            events.append(("geometry_changed", tuple(fields)))

        def after_step(self, sim, candidate):
            events.append(("after_step", sim.step_count, candidate.step))

        def on_output(self, sim):
            events.append(("on_output", sim.step_count))

    class Updater:
        def initialize(self, state, conditions):
            events.append("initialize_updater")

        def update(self, state, candidate):
            events.append("update")
            return ()

    model = CountingForceModel()
    context = SimulationContext(target_temp=300., constraints=[RemoveCOMMomentum()],
                                target_stress=TargetStress.constant(dict.fromkeys("xyz", 0.)))
    ensemble = MTTKNPT(.1, BarostatConfig.iso(1.), ForceEvaluator.from_model(model))
    sim = Simulation(mock_state, context, .0001, [MaxwellBoltzmannDistribution()],
                     ensemble, hooks=[Hook()], updaters=[Updater()])
    sim.attach(lambda s: events.append(("observer", s.step_count)), interval=2)

    assert component_reductions(sim.initializer[0]) == ("kinetic_energy",)
    reductions = [
        (0, PISTON, 3), (1, ("kinetic_energy",), 3), (2, PRESSURE, 1),
        (7, PRESSURE, 1), (8, ("kinetic_energy",), 3), (9, PISTON, 3),
    ]
    assert list(operator_reductions(ensemble, context)) == reductions
    assert not events and not model.calls and sim.conditions is None
    sim.step()
    assert component_reductions(sim.conditions.constraints[0]) == ("total_momentum", "total_mass")
    sim.prepare()
    assert list(sim._execution_plan.reductions) == reductions
    sim.step()
    sim.prepare(backend="checked")
    assert list(sim._execution_plan.reductions) == reductions
    sim.step()
    sim.prepare(False)
    sim.step()
    expected = ["initialize_updater"]
    for k in range(4):
        expected.extend(["before_step", ("geometry_changed", ("r",)),
                         ("geometry_changed", ("box",)), "update",
                         ("after_step", k, k + 1), ("on_output", k + 1)])
        if (k + 1) % 2 == 0:
            expected.append(("observer", k + 1))
    assert events == expected


def test_reused_chain_and_custom_splitting(mock_context):
    class SplitChain(NoseHooverChainThermostatOp):
        def apply(self, state, context, dt):
            for _ in range(2):
                super().apply(state, context, dt / 2)

    class SplitStep(Ensemble):
        def step(self, state, context, dt, *, hooks=()):
            for _ in range(2):
                super().step(state, context, dt / 2, hooks=hooks)

    chain = NoseHooverChainThermostatOp(.1, tloop=2)
    ensemble = Ensemble()
    ensemble.op_list = [(chain, .5), (PositionOp(), 1.), (chain, .5)]
    assert list(operator_reductions(ensemble, mock_context)) == [
        (0, ("kinetic_energy",), 6), (2, ("kinetic_energy",), 6),
    ]
    ensemble.op_list[2] = (SplitChain(.1, tloop=2), .5)
    assert list(operator_reductions(ensemble, mock_context)) == [(0, ("kinetic_energy",), 6)]
    split = SplitStep()
    split.op_list = ensemble.op_list
    assert not list(operator_reductions(split, mock_context))


def test_nph_replicated_piston_reductions():
    context = SimulationContext(target_temp=300., target_stress=TargetStress.constant({"x": 1.}))
    ensemble = MTTKNPH(BarostatConfig(("x",)), ForceEvaluator.from_model(CountingForceModel()))
    assert list(operator_reductions(ensemble, context)) == [
        (0, PISTON, 3), (1, PRESSURE, 1), (6, PRESSURE, 1), (7, PISTON, 3),
    ]


def test_berendsen_and_canonical_spin_thermostats(mock_context):
    from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel

    ensemble = NVTBerendsen(.1, ForceEvaluator.from_model(CountingForceModel()))
    assert list(operator_reductions(ensemble, mock_context)) == [
        (0, ("kinetic_energy_if_positive_dof",), 1),
    ]
    evaluator = ForceEvaluator.from_model(LandauHeisenbergForceModel(a=1., b=0., J=0.))
    assert list(operator_reductions(TSPINNVT(.1, evaluator, tloop=2), mock_context)) == [
        (0, ("spin_kinetic_energy",), 6), (4, ("spin_kinetic_energy",), 6),
    ]
