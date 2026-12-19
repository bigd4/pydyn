"""Single-GPU execution across MD entry points and scheduled events."""

from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pydyn.dynamics import SimulationHook
from tests.checkpoint_workers.pressure import frame, trajectory
from tests.test_device_execution import require_verified_pressure_capture


def _pressure_run(route):
    """Follow the same coupled xy and independent z pressure trajectory."""
    sim = trajectory("coupled")
    state = sim.state
    events, frames = [], []
    assert sim.execution_scope == "single_gpu"

    class Trace(SimulationHook):
        def on_initialize(self, driver):
            events.append(("start", driver.step_count))

        def geometry_changed(self, state, context, fields):
            events.append(("geometry", fields))

        def after_step(self, driver, candidate):
            assert candidate.conditions_clock == (driver.step_count, driver.time)
            assert candidate.step == driver.step_count + 1
            assert candidate.time == driver.time + driver.dt
            events.append(("commit", candidate.step))

        def on_output(self, driver):
            assert driver.execution_scope == "single_gpu" and driver.state is state
            events.append(("output", driver.step_count))
            frames.append(frame(driver))

    sim.hooks.append(Trace())
    sim.attach(lambda driver: events.append(("observe", driver.step_count)), interval=3)
    if route == "direct":
        for _ in range(7):
            sim.step()
    else:
        if route != "ordinary":
            report = sim.prepare(backend=route)
            assert report["execution_scope"] == "single_gpu" and report["backend"] == route
            assert report["execution_type"] == ("hybrid" if route == "device" else "fallback")
            assert sim.step_count == 0 and sim.time == 0
        sim.run(3)
        sim.step()
        sim.run(2)
        if route == "device":
            hybrid = sim._execution_plan.hybrid_execution
            assert hybrid.program.instruction_dispatches == 6 * len(hybrid.graphs) > 0
        if route != "ordinary":
            cleared = sim.prepare(False)
            assert cleared["execution_scope"] == "single_gpu" and cleared["backend"] == "generic"
            for field, value in frame(sim).items():
                np.testing.assert_array_equal(value, frames[-1][field], err_msg=field)
        sim.run(1)

    expected = [("start", 0)]
    for step in range(1, 8):
        expected.extend([("geometry", {"r"}), ("geometry", {"box"}),
                         ("commit", step), ("output", step)])
        if step in (3, 6):
            expected.append(("observe", step))
    assert events == expected
    assert sim.execution_scope == "single_gpu" and sim.state is state and sim.step_count == 7
    sim.finalize()
    return frames


@pytest.fixture(scope="module")
def direct_pressure_frames():
    return _pressure_run("direct")


@pytest.mark.parametrize("route", ["ordinary", "auto", "device"])
def test_scope_across_runs_step_and_clear(route, direct_pressure_frames):
    if route == "device":
        if find_spec("pydyn.dynamics._native_npt") is None:
            pytest.skip("Hybrid execution requires the optional native NPT extension")
        require_verified_pressure_capture()
    actual = _pressure_run(route)
    for step, (current, reference) in enumerate(zip(actual, direct_pressure_frames, strict=True), 1):
        assert current.keys() == reference.keys()
        for field, value in current.items():
            message = f"step {step}, {field}"
            if field in {"step", "time", "conditions_clock", "requested", "applied", "dof"}:
                np.testing.assert_array_equal(value, reference[field], err_msg=message)
            else:
                # Use the directional restart window for forces, virial, cell and chains.
                np.testing.assert_allclose(value, reference[field], rtol=0, atol=1e-10,
                                           equal_nan=False, err_msg=message)


def test_scope_and_event_cadence_after_fresh_process_resume(tmp_path):
    checkpoint = tmp_path / "step4.npz"
    for leg in ("save", "resume"):
        subprocess.run(
            [sys.executable, "-m", "tests.checkpoint_workers.execution_scope", leg, str(checkpoint)],
            cwd=Path(__file__).resolve().parents[1], check=True, timeout=180,
        )
