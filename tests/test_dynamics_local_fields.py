"""Public local-coordinate operators and geometry hooks across MD execution paths."""

from importlib.util import find_spec

import cupy as cp
import pytest
from ase import Atoms

from pydyn import ForceEvaluator, SimulationContext, State
from pydyn.dynamics import Ensemble, MomentumOp, Operator, Simulation, SimulationHook
from pydyn.forces import EMTForceModel
from pydyn.forces.properties import FORCES


def _copper():
    system = Atoms("Cu2", positions=[[3, 3, 5], [5.6, 3, 5]],
                   cell=[12, 12, 14], pbc=[True, True, False])
    state = State().from_atoms(system)
    state.local.p = cp.asarray([[50., 12., 0.], [-50., -12., 0.]])
    return state


def _trajectory(backend, declaration, *, trace_requests=False):
    events, drifts, notifications = [], [], []

    class Drift(Operator):
        reads = ("atom.position", "atom.momentum", "atom.mass")
        modifies = (declaration,)

        def apply(self, state, context, dt):
            atoms = state.local
            atoms.r += dt * atoms.p / atoms.m[:, None]
            drifts.append((atoms.r.copy(), atoms.p.copy()))
            events.append("drift")

    class TraceRequests(ForceEvaluator):
        def compute(self, state, context, properties=None):
            events.append(tuple(properties))
            return super().compute(state, context, properties)

    class Trace(SimulationHook):
        def geometry_changed(self, state, context, fields):
            atoms = state.local
            notifications.append((fields, atoms.r.copy(), atoms.p.copy()))
            events.append("geometry")

        def after_step(self, sim, candidate):
            events.append("commit")
            # The second half kick changes momenta, leaving the drift position intact.
            r, p = drifts[-1]
            cp.testing.assert_array_equal(sim.state.local.r, r)
            assert not cp.array_equal(sim.state.local.p, p)

    evaluator = TraceRequests if trace_requests else ForceEvaluator
    forces = evaluator.from_model(EMTForceModel())
    ensemble = Ensemble()
    ensemble.op_list = [(MomentumOp(forces), .5), (Drift(), 1.), (MomentumOp(forces), .5)]
    assert ensemble.modifies == ("atom.momentum", "atom.position")
    state = _copper()
    sim = Simulation(state, SimulationContext(), .0005, [], ensemble, hooks=[Trace()])
    if backend is not None:
        report = sim.prepare(backend=backend)
        assert report["backend"] == backend
        assert report["execution_type"] == ("hybrid" if backend == "device" else "fallback"), report
    sim.run(3)
    if backend is None:
        assert sim._execution_plan is None
    assert sim.state is state and sim.step_count == 3
    expected = ([(FORCES,), "drift", "geometry", (FORCES,), "commit"] if trace_requests
                else ["drift", "geometry", "commit"])
    assert events == expected * 3
    for (fields, r, p), (drift_r, drift_p) in zip(notifications, drifts):
        assert fields == {"r"}
        cp.testing.assert_array_equal(r, drift_r)
        cp.testing.assert_array_equal(p, drift_p)
    return [r for _, r, _ in notifications] + [state.local.r.copy(), state.local.p.copy()]


@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["ordinary", "auto", "device"])
def test_local_position_notification_matches_short_name(backend):
    if backend == "device" and find_spec("pydyn.dynamics._native_npt") is None:
        pytest.skip("Hybrid execution requires the optional native NPT extension")
    control = _trajectory(backend, "r")
    for declaration in ("local.r", "atom.position"):
        actual = _trajectory(backend, declaration)
        for result, expected in zip(actual, control):
            cp.testing.assert_array_equal(result, expected)
    # Trace actual evaluator requests, including reads served from the cache.
    # Keep the unmodified EMT route above to exercise its compiled kicks too.
    traced = _trajectory(backend, "atom.position", trace_requests=True)
    reference = control if backend is None else _trajectory(None, "atom.position")
    for result, expected in zip(traced, reference):
        cp.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("backend", [None, "auto", "device"], ids=["ordinary", "auto", "device"])
def test_read_only_and_unknown_operator_writes_are_distinct(backend):
    if backend == "device" and find_spec("pydyn.dynamics._native_npt") is None:
        pytest.skip("Hybrid execution requires the optional native NPT extension")
    events = []

    class Observe(Operator):
        reads = ("atom.position",)
        modifies = ()

        def apply(self, state, context, dt):
            events.append(float(state.local.r[0, 0]))

    class Translate(Operator):
        modifies = None

        def apply(self, state, context, dt):
            state.local.r[:, 0] += 0.01
            events.append("translate")

    class Trace(SimulationHook):
        def geometry_changed(self, state, context, fields):
            events.append(fields)

    ensemble = Ensemble()
    kick = MomentumOp(ForceEvaluator.from_model(EMTForceModel()))
    ensemble.op_list = [(kick, .5), (Observe(), 1.), (Translate(), 1.), (kick, .5)]
    sim = Simulation(_copper(), SimulationContext(), .0005, [], ensemble, hooks=[Trace()])
    if backend is not None:
        report = sim.prepare(backend=backend)
        assert report["execution_type"] == ("hybrid" if backend == "device" else "fallback"), report
    sim.step()
    assert events == [3., "translate", {"r", "box"}]


def test_reference_npt_notifies_each_geometry_write_at_its_own_boundary():
    from pydyn import TargetStress
    from pydyn.dynamics.ensembles.barostat import BarostatConfig
    from tests.test_npt_emt import make_copper_simulation
    from tools._prepared_runtime_reference import runtime_path

    events = []

    class Trace(SimulationHook):
        def geometry_changed(self, state, context, fields):
            events.append((fields, state.local.r.copy(), state.box.copy()))

    sim = make_copper_simulation(
        target_stress=TargetStress.constant(dict.fromkeys("xyz", 1.), unit="GPa"),
        barostat=BarostatConfig.iso(p_tau=0.1),
    )
    sim.hooks.append(Trace())
    with runtime_path("reference"):
        sim.prepare()
    r, box = sim.state.local.r.copy(), sim.state.box.copy()
    sim.run(1)

    assert [fields for fields, _, _ in events] == [{"r"}, {"box"}]
    assert not cp.array_equal(events[0][1], r)
    cp.testing.assert_array_equal(events[0][2], box)
    cp.testing.assert_array_equal(events[1][1], events[0][1])
    assert not cp.array_equal(events[1][2], box)
    cp.testing.assert_array_equal(events[1][2], sim.state.box)
