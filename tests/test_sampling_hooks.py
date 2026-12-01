"""Engine-neutral lifecycle tests; do not require pyGAS."""
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.dynamics.ensembles.base import Ensemble, Operator
from pydyn.dynamics import Simulation


class Move(Operator):
    modifies = ("r",)

    def apply(self, state, context, dt):
        state.r += dt


class Hook:
    def __init__(self):
        self.events = []

    def on_initialize(self, sim):
        self.events.append(("init", sim.step_count))

    def before_step(self, sim):
        self.events.append(("begin", sim.step_count))

    def geometry_changed(self, state, context, fields):
        self.events.append(("geometry", fields))

    def after_step(self, sim):
        self.events.append(("end", sim.step_count))

    def on_error(self, sim, error):
        self.events.append(("error", type(error).__name__))


def simulation(hooks=(), operator=None):
    conditions = SimpleNamespace(constraints=[])
    context = SimpleNamespace(resolve=lambda **kwargs: conditions, constraints=conditions.constraints)
    ensemble = Ensemble()
    ensemble.op_list = [(operator or Move(), 1.0)]
    return Simulation(SimpleNamespace(N=1, r=0.0), context, 0.5, [], ensemble, hooks=list(hooks))


def test_order_and_legacy_no_hook_path():
    hook = Hook()
    sim = simulation([hook])
    sim.run(2)
    assert hook.events == [("init", 0), ("begin", 0), ("geometry", frozenset({"r"})), ("end", 1),
                           ("begin", 1), ("geometry", frozenset({"r"})), ("end", 2)]
    legacy = simulation()
    legacy.run(2)
    assert legacy.state.r == sim.state.r == 1.0


def test_failure_does_not_commit_and_cannot_continue():
    class Broken(Move):
        def apply(self, state, context, dt):
            raise ValueError("broken operator")
    hook = Hook()
    sim = simulation([hook], Broken())
    with pytest.raises(ValueError, match="broken operator"):
        sim.step()
    assert sim.step_count == 0
    assert hook.events[-1] == ("error", "ValueError")
    with pytest.raises(RuntimeError, match="[Ff]ailed"):
        sim.step()


def test_duplicate_hook_rejected():
    hook = Hook()
    with pytest.raises(ValueError, match="twice"):
        simulation([hook, hook])


def test_initialization_failure_notifies_error_once():
    class BrokenHook(Hook):
        def on_initialize(self, sim):
            raise ValueError("initialization failed")
    hook = BrokenHook()
    sim = simulation([hook])
    with pytest.raises(ValueError, match="initialization failed"):
        sim.step()
    assert hook.events == [("error", "ValueError")]
    assert sim._failed


@pytest.mark.parametrize("prepared", [False, True], ids=["generic", "prepared"])
def test_mutating_observer_failure_keeps_committed_hook_history_and_clock(prepared):
    hook = Hook()
    sim = simulation([hook])
    sim.state.r = np.zeros((1, 3))

    def fail_after_editing(driver):
        assert hook.events[-1] == ("end", 1)
        assert (driver.step_count, driver.time) == (1, 0.5)
        driver.state.r[0, 0] += 100.0
        driver.step_count, driver.time = 42, 42.0
        raise RuntimeError("observer edit interrupted")

    sim.attach(fail_after_editing)
    if prepared:
        sim.prepare()
    with pytest.raises(RuntimeError, match="observer edit interrupted"):
        sim.run(2)

    for advance in (sim.step, lambda: sim.run(1)):
        with pytest.raises(RuntimeError, match="fresh checkpoint restore"):
            advance()
    assert hook.events == [
        ("init", 0), ("begin", 0), ("geometry", frozenset({"r"})),
        ("end", 1), ("error", "RuntimeError"),
    ]
    assert (sim.step_count, sim.time) == (1, 0.5)
    np.testing.assert_array_equal(sim.state.r, [[100.5, 0.5, 0.5]])


def test_read_only_observer_failure_allows_unhooked_resume():
    sim = simulation()
    observations = []

    def observe(driver):
        observations.append((driver.step_count, driver.time, driver.state.r))
        if driver.step_count == 1:
            raise RuntimeError("output unavailable")

    sim.attach(observe)
    with pytest.raises(RuntimeError, match="output unavailable"):
        sim.step()
    sim.run(1)
    assert observations == [(1, 0.5, 0.5), (2, 1.0, 1.0)]


def test_finalization_hook_runs_after_observer_failure():
    events = []
    class Cleanup:
        def on_finalize(self, sim):
            events.append("cleanup")
    class Observer:
        def finalize(self):
            raise ValueError("observer failed")
    sim = simulation([Cleanup()])
    sim.observers = [Observer()]
    with pytest.raises(ValueError, match="observer failed"):
        sim.finalize()
    assert events == ["cleanup"]


def test_three_argument_custom_ensemble_still_runs_without_hooks():
    class Legacy:
        op_list = []

        def step(self, state, context, dt):
            state.r += dt
    sim = simulation()
    sim.ensemble = Legacy()
    sim.run(2)
    assert sim.state.r == 1.0
    sim = simulation([Hook()])
    sim.ensemble = Legacy()
    with pytest.raises(TypeError, match="does not support"):
        sim.initialize()
