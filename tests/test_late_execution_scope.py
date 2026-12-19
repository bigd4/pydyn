"""Scope preflight when a driver acquires new components after startup."""

from dataclasses import replace

import cupy as cp
import pytest

from pydyn import SimulationContext
from pydyn.constraints import RemoveCOMMomentum
from pydyn.observers import TableLogger
from tests.checkpoint_workers.physical_state import create


class PartitionedLogger(TableLogger):
    supported_execution_scopes = ("partitioned",)

    def observe(self, sim):
        pytest.fail("incompatible logger received a frame")


@pytest.mark.parametrize("kind", ["verlet", "mc", "fire"])
@pytest.mark.parametrize("restore", [False, True], ids=["running", "restored"])
@pytest.mark.parametrize("entry", ["run", "step"])
def test_late_writer_rejected_before_output_or_advancement(tmp_path, kind, restore, entry):
    driver, _ = create(kind)
    driver.step()
    if restore:
        path = driver.save_checkpoint(tmp_path / "driver.npz")
        driver, _ = create(kind)
        driver.restore_checkpoint(path)

    writer = PartitionedLogger(tmp_path / "log.tsv", {})
    driver.observers.append(writer)
    state = driver.state
    positions, momenta = state.local.r.copy(), state.local.p.copy()
    if kind == "mc":
        spins, attempts = state.spin.spins.copy(), driver.attempt_count

    with pytest.raises(ValueError, match="PartitionedLogger.*single_gpu"):
        if entry == "run":
            driver.run(1)
        else:
            driver.step()

    assert not writer.initialized and not list(tmp_path.glob("log*.tsv"))
    assert driver.step_count == 1
    cp.testing.assert_array_equal(state.local.r, positions)
    cp.testing.assert_array_equal(state.local.p, momenta)
    if kind == "mc":
        assert driver.attempt_count == attempts
        cp.testing.assert_array_equal(state.spin.spins, spins)
    elif kind == "verlet":
        assert driver.time == driver.dt

    frames = []
    driver.observers.remove(writer)
    driver.observers.append(lambda sim: frames.append(sim.step_count))
    driver.step()
    assert frames == [2]


class PartitionedCOM(RemoveCOMMomentum):
    supported_execution_scopes = ("partitioned",)

    def apply(self, state, context):
        pytest.fail("incompatible constraint was applied")


class StagedContext(SimulationContext):
    def resolve(self, *, step, time):
        current = super().resolve(step=step, time=time)
        if step >= 1:
            return replace(current, constraints=(self.projection,))
        return current


@pytest.mark.parametrize("backend", ["ordinary", "auto"])
def test_newly_resolved_constraint_precedes_second_step_of_run(backend):
    sim, _ = create("verlet")
    sim.context = StagedContext(target_temp=300)
    sim.context.projection = PartitionedCOM()
    frames = []

    def record(driver):
        atoms = driver.state.local
        frames.append((driver.conditions, atoms.r.copy(), atoms.p.copy()))

    sim.attach(record)
    if backend == "auto":
        sim.prepare(backend="auto")
    with pytest.raises(ValueError, match="PartitionedCOM.*single_gpu"):
        sim.run(2)

    (conditions, positions, momenta), = frames
    assert sim.step_count == 1 and sim.time == sim.dt
    assert sim.conditions is conditions
    cp.testing.assert_array_equal(sim.state.local.r, positions)
    cp.testing.assert_array_equal(sim.state.local.p, momenta)

    sim.context.projection = RemoveCOMMomentum()
    sim.step()
    assert sim.step_count == 2 and len(frames) == 2


def test_stable_registration_does_not_repeat_scope_queries():
    """Alternate MD entry points and add output without rescanning stable owners."""
    from pydyn.dynamics import SimulationHook

    class SingleGPU:
        checks = 0

        @property
        def supported_execution_scopes(self):
            self.checks += 1
            return ("single_gpu",)

    class Monitor(SingleGPU):
        def __call__(self, driver):
            pass

    class Hook(SingleGPU, SimulationHook):
        pass

    class ProjectCOM(SingleGPU, RemoveCOMMomentum):
        pass

    sim, _ = create("verlet")
    monitor, hook, projection = Monitor(), Hook(), ProjectCOM()
    sim.observers.append(monitor)
    sim.hooks.append(hook)
    sim.context = StagedContext(target_temp=300)
    sim.context.projection = projection
    sim.run(2)
    assert monitor.checks == hook.checks == projection.checks == 1
    extra = Monitor()
    sim.observers.append(extra)
    sim.step()
    sim.run(3)
    assert monitor.checks == hook.checks == projection.checks == extra.checks == 1


def test_replacing_callback_keeps_registration_but_checks_new_owner(tmp_path):
    sim, _ = create("verlet")
    registration = sim.attach(lambda driver: None)
    sim.step()
    registration.callback = PartitionedLogger(tmp_path / "log.tsv", {})
    with pytest.raises(ValueError, match="PartitionedLogger.*single_gpu"):
        sim.step()
    assert sim.step_count == 1 and not registration.callback.initialized
