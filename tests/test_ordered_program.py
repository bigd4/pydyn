"""Exercise physical events through ordinary and explicitly prepared MD."""
from dataclasses import replace

import cupy as cp
import numpy as np
import pytest

from pydyn import ForceEvaluator, SimulationContext
from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.dynamics import Ensemble, MomentumOp, PositionOp, Simulation, SimulationHook, VelocityVerlet
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY
from tests.test_force_cache import CountingForceModel
from tests.test_force_planning import ReadPropertyOp


@pytest.mark.parametrize("backend", [None, "checked", "auto"])
def test_verlet_half_steps_and_constraints(mock_state_with_momentum, backend):
    state = mock_state_with_momentum
    state.local.m[:] = cp.asarray([1., 2., 3.])
    events = []

    def record(event):
        events.append((event, cp.asnumpy(state.local.r), cp.asnumpy(state.local.p)))

    class Spring(CountingForceModel):
        def compute(self, state, context, properties=None):
            record(tuple(properties))
            super().compute(state, context, properties)

    class Geometry(SimulationHook):
        def geometry_changed(self, state, context, fields):
            record(fields)

    class Project(RemoveCOMMomentum):
        def apply(self, state, context):
            record("project")
            super().apply(state, context)

    dt = .0005
    verlet = VelocityVerlet(ForceEvaluator.from_model(Spring()))
    sim = Simulation(state, SimulationContext(constraints=[Project()]), dt, [], verlet,
                     hooks=[Geometry()])
    sim.attach(lambda current: record(current.step_count))
    sim.initialize()
    if backend:
        sim.prepare(backend=backend)
    assert [event for event, *_ in events] == ["project"]

    r, p = cp.asnumpy(state.local.r), cp.asnumpy(state.local.p)
    m = cp.asnumpy(state.local.m)[:, None]
    for step in (1, 2):
        events.clear()
        if step == 1:
            sim.step()
        else:
            sim.run(1)
        half = p - .5 * dt * Constants.e_to_mv2 * r
        moved = r + dt * half / m
        kicked = half - .5 * dt * Constants.e_to_mv2 * moved
        projected = kicked - m * kicked.sum(axis=0) / m.sum()
        reference = [((FORCES,), r, p), ({"r"}, moved, half), ((FORCES,), moved, half),
                     ("project", moved, kicked), (step, moved, projected)]
        assert [event for event, *_ in events] == [event for event, *_ in reference]
        for (_, positions, momenta), (_, x, q) in zip(events, reference):
            np.testing.assert_allclose(positions, x, rtol=0., atol=1e-13)
            np.testing.assert_allclose(momenta, q, rtol=0., atol=1e-13)
        r, p = moved, projected


@pytest.mark.parametrize("backend", [None, "checked", "auto"])
def test_repeated_drift_distinct_routes_and_resolved_constraints(mock_state, backend):
    drifts = []

    class Geometry(SimulationHook):
        def geometry_changed(self, state, context, fields):
            drifts.append(cp.asnumpy(state.local.r))

    class DelayedProjection(SimulationContext):
        def resolve(self, *, step, time):
            context = super().resolve(step=step, time=time)
            return context if step else replace(context, constraints=())

    a, b = CountingForceModel(), CountingForceModel()
    b.stiffness = 2.
    first, last = ForceEvaluator.from_model(a), ForceEvaluator.from_model(b)
    drift = PositionOp()
    ensemble = Ensemble()
    ensemble.op_list = [(MomentumOp(first), .5), (drift, .25), (drift, .75),
                        (MomentumOp(last), .5)]
    sim = Simulation(mock_state, DelayedProjection(constraints=[RemoveCOMMomentum()]),
                     .0005, [], ensemble, hooks=[Geometry()])
    if backend:
        report = sim.prepare(backend=backend)
        assert [op["operator_indices"] for op in report["operator_compilation"]] == [[0], [1], [2], [3]]
    r = cp.asnumpy(mock_state.local.r)
    sim.step()
    half = -.5 * sim.dt * Constants.e_to_mv2 * r
    moved = r + sim.dt * half
    np.testing.assert_allclose(drifts, [r + .25 * sim.dt * half, moved], rtol=0., atol=1e-13)
    np.testing.assert_allclose(cp.asnumpy(mock_state.local.p),
                               half - sim.dt * Constants.e_to_mv2 * moved, rtol=0., atol=1e-13)
    sim.step()
    cp.testing.assert_allclose(mock_state.local.p.sum(axis=0), 0., atol=1e-13)


@pytest.mark.parametrize("delegate", [False, True])
def test_checked_skips_planning_and_lowering_even_when_step_delegates(mock_state, monkeypatch, delegate):
    from pydyn.dynamics import _execution, _npt_fusion
    from pydyn.dynamics.compiler import planner
    from pydyn.dynamics.ensembles import base

    model = CountingForceModel()
    evaluator = ForceEvaluator.from_model(model)
    ensemble = Ensemble()
    ensemble.op_list = [(ReadPropertyOp(evaluator, prop), 1.) for prop in (FORCES, POTENTIAL_ENERGY)]
    calls = []
    if delegate:
        original = Ensemble.step

        def trace(self, state, context, dt, *, hooks=()):
            calls.append(dt)
            original(self, state, context, dt, hooks=hooks)

        monkeypatch.setattr(Ensemble, "step", trace)
    sim = Simulation(mock_state, SimulationContext(), .001, [], ensemble)

    def unexpected(*args, **kwargs):
        pytest.fail("checked execution entered an optimization pass")

    with monkeypatch.context() as guard:
        guard.setattr(base, "compile_force_plan", unexpected)
        guard.setattr(_execution, "compile_executor", unexpected)
        guard.setattr(_npt_fusion, "compile_fragment", unexpected)
        guard.setattr(planner, "compile_regions", unexpected)
        report = sim.prepare(backend="checked")
        assert report["execution_type"] == report["backend"] == "checked"
        assert report["optimized"] == report["captured"] == []
        indices = [op["operator_indices"] for op in report["operator_compilation"]]
        assert indices == ([[]] if delegate else [[0], [1]])
        sim.step()
    assert calls == ([sim.dt] if delegate else [])
    assert model.calls == [frozenset([FORCES]), frozenset([POTENTIAL_ENERGY])]
    sim.prepare(False)
    mock_state.local.r += .01
    sim.step()
    assert model.calls[-1] == frozenset([FORCES, POTENTIAL_ENERGY])
