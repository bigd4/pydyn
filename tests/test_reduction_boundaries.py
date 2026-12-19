"""Inspect normal MD configurations through the public Simulation property."""
import cupy as cp

from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics import (
    BarostatConfig, Ensemble, MaxwellBoltzmannDistribution, MTTKNPH, MTTKNPT,
    NoseHooverChainThermostatOp, NVTBerendsen, PositionOp, Simulation, SpinLLG, TSPINNVT,
    VelocityVerlet,
)
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.properties import FORCES, SPIN_TORQUES, VIRIAL
from tests.test_force_cache import CountingForceModel


def test_npt_substeps_and_completed_step_events(mock_state, tmp_path):
    """A user inspects startup, chain splitting, pressure and output intervals."""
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
    sim.attach(lambda s: events.append(("observer", s.step_count)))
    sim.attach(lambda s: events.append(("log", s.step_count)), interval=3)
    sim.checkpoint_every(6, tmp_path / "periodic.npz")

    marks = sim.execution_boundaries
    assert not events and not model.calls and sim.conditions is None and sim.step_count == 0
    assert not mock_state.has_extension("nh_thermostat")
    assert [(m.event, m.reductions) for m in marks if m.phase == "initialize" and m.reductions] == [
        ("maxwell", ("kinetic_energy",)), ("constraint", ("total_momentum", "total_mass")),
    ]
    step = [m for m in marks if m.phase == "step"]
    assert [(m.source_index, m.repeats, m.reductions) for m in step if m.event == "thermostat"] == [
        (1, 3, ("kinetic_energy",)), (8, 3, ("kinetic_energy",)),
    ]
    assert [(m.source_index, m.properties, m.reductions) for m in step if m.properties] == [
        (2, (VIRIAL,), (VIRIAL, "kinetic_virial")), (3, (FORCES,), ()),
        (6, (FORCES,), ()), (7, (VIRIAL,), (VIRIAL, "kinetic_virial")),
    ]
    assert [m.event for m in step] == [
        "enter", "before_step", "pressure_chain", "thermostat", "pressure_drive", "force_request",
        "operator", "geometry", "geometry_changed", "operator", "geometry", "geometry_changed",
        "force_request", "pressure_drive", "thermostat", "pressure_chain", "constraint",
        "update", "invalidate", "after_step", "publish_clock", "on_output", "observer", "observer",
        "checkpoint",
    ]
    assert [m.geometry for m in step if m.event == "geometry_changed"] == [("r",), ("box",)]
    assert [(m.source_index, m.interval) for m in step[-3:]] == [(0, 1), (1, 3), (None, 6)]
    sim.step()
    assert events == [
        "initialize_updater", "before_step", ("geometry_changed", ("r",)),
        ("geometry_changed", ("box",)), "update", ("after_step", 0, 1),
        ("on_output", 1), ("observer", 1),
    ]
    sim.prepare()
    assert sim.execution_boundaries == marks
    sim.prepare(False)
    assert sim.execution_boundaries == marks


def test_reused_thermostat_and_custom_drift(mock_state, mock_context):
    """Compose a two-loop thermostat and a user-defined position operator."""
    class Drift(PositionOp):
        modifies = ("local.r",)

        def apply(self, state, context, dt):
            state.local.r += dt * state.local.p / state.local.m[:, None]

    chain = NoseHooverChainThermostatOp(.1, tchain=4, tloop=2)
    ensemble = Ensemble()
    ensemble.op_list = [(chain, .5), (Drift(), 1.), (chain, .5)]
    sim = Simulation(mock_state, mock_context, .001, [], ensemble)
    step = [m for m in sim.execution_boundaries if m.phase == "step"]
    assert [(m.event, m.source_index, m.repeats) for m in step[1:-1]] == [
        ("thermostat", 0, 6), ("opaque_operator", 1, 1), ("geometry", 1, 1),
        ("thermostat", 2, 6),
    ]
    assert step[3].geometry == ("r",)


def test_custom_step_hides_its_internal_schedule(mock_state, mock_context):
    """An ensemble composes two half steps behind its own step method."""
    class SplitVerlet(VelocityVerlet):
        def step(self, state, context, dt, *, hooks=()):
            for _ in range(2):
                super().step(state, context, dt / 2, hooks=hooks)

    ensemble = SplitVerlet(ForceEvaluator.from_model(CountingForceModel()))
    sim = Simulation(mock_state, mock_context, .001, [], ensemble)
    assert [m.event for m in sim.execution_boundaries] == ["enter", "opaque_step", "publish_clock"]


def test_berendsen_with_pointwise_drift_and_late_registration(mock_state, mock_context):
    from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep

    ensemble = NVTBerendsen(.1, ForceEvaluator.from_model(CountingForceModel()))
    drift = Store("r", field("r") + timestep() * field("p") / field("m"))
    ensemble.op_list[2] = (PointwiseOp(PointwiseProgram((drift,))), 1.)
    sim = Simulation(mock_state, mock_context, .001, [], ensemble)
    marks = sim.execution_boundaries
    assert marks[1].event == "berendsen" and marks[1].reductions == ("kinetic_energy_if_positive_dof",)
    assert [m.event for m in marks if m.source_index == 2] == ["operator", "geometry"]
    sim.attach(lambda s: None, interval=10)
    assert marks[-1].event == "publish_clock"
    assert sim.execution_boundaries[-1].interval == 10


def test_dynamic_constraints_are_not_resolved_by_inspection(mock_state):
    from dataclasses import replace

    calls = []

    class ProjectCOM(SimulationContext):
        def resolve(self, *, step, time):
            calls.append(step)
            return replace(super().resolve(step=step, time=time), constraints=(RemoveCOMMomentum(),))

    ensemble = VelocityVerlet(ForceEvaluator.from_model(CountingForceModel()))
    sim = Simulation(mock_state, ProjectCOM(), .001, [], ensemble)
    assert [m.phase for m in sim.execution_boundaries if m.event == "opaque_constraints"] == [
        "initialize", "step",
    ]
    assert not calls


def test_nph_replicated_piston_reductions(mock_state):
    context = SimulationContext(target_temp=300., target_stress=TargetStress.constant({"x": 1.}))
    ensemble = MTTKNPH(BarostatConfig(("x",)), ForceEvaluator.from_model(CountingForceModel()))
    sim = Simulation(mock_state, context, .001, [], ensemble)
    chains = [m for m in sim.execution_boundaries if m.event == "pressure_chain"]
    assert [(m.source_index, m.repeats) for m in chains] == [(0, 3), (7, 3)]
    assert all(m.reductions == ("piston_kinetic_before_scale", "piston_kinetic_after_scale")
               for m in chains)


def test_canonical_spin_chain(mock_state, mock_context):
    from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
    from pydyn.state import CanonicalSpinExtension

    mock_state.register_extension(CanonicalSpinExtension(cp.ones((3, 3)), cp.zeros((3, 3)), cp.ones(3)))
    evaluator = ForceEvaluator.from_model(LandauHeisenbergForceModel(a=1., b=0., J=0.))
    sim = Simulation(mock_state, mock_context, .001, [], TSPINNVT(.1, evaluator, tloop=2))
    assert [(m.source_index, m.repeats, m.reductions) for m in sim.execution_boundaries
            if m.event == "thermostat"] == [
        (0, 6, ("spin_kinetic_energy",)), (4, 6, ("spin_kinetic_energy",)),
    ]


def test_spin_predictor_retains_two_requests(mock_state, mock_context):
    from pydyn.forces.heisenberg_force import HeisenbergForceModel
    from pydyn.state import SpinExtension

    mock_state.register_extension(SpinExtension(cp.ones_like(mock_state.local.r)))
    ensemble = SpinLLG(ForceEvaluator.from_model(HeisenbergForceModel()))
    sim = Simulation(mock_state, mock_context, .001, [], ensemble)
    assert [(m.event, m.properties) for m in sim.execution_boundaries if m.source_index == 0] == [
        ("noise_draw", ()), ("force_request", (SPIN_TORQUES,)), ("predictor_request", (SPIN_TORQUES,)),
    ]
