"""Restart MetaD/NPT at a step-four controller update and deposition."""

import argparse
from pathlib import Path

import cupy as cp
import numpy as np
import pytest

from pydyn.bias.base.artifact import manifest_path_for
from pydyn.context import pressure_to_eVA3
from pydyn.observers import TableLogger
from tests.gpu_checks.sampling.engine import make_sim
from tests.gpu_checks.sampling.models import fixture_config, make_bundle


class PressureStages:
    """Advance a loading schedule using the callback's saved stage index."""

    def __init__(self):
        self.index = 0

    def __call__(self, sim):
        self.index += 1
        pressure = 1.0 + 0.5 * self.index
        sim.context.update_target_stress(dict.fromkeys("xyz", pressure), unit="GPa")

    def state_dict(self, state, conditions):
        return {"index": self.index}

    def load_state_dict(self, payload, state, conditions):
        self.index = payload["index"]


def trajectory(artifact):
    sim, bias, _ = make_sim(artifact, fixture_config("metad"), "npt")
    sim.context.update_target_stress(dict.fromkeys("xyz", 1.0), unit="GPa")
    controller = PressureStages()
    sim.attach(controller, interval=2)
    return sim, bias, controller


def check_boundary(sim, bias, step, calls, *, controller=None, prepared=False):
    assert sim.step_count == bias.runtime.last_step == step
    elapsed = 0.0
    for _ in range(step):
        elapsed += sim.dt
    assert sim.time == elapsed
    assert bias.runtime.model_calls == calls
    assert bias.runtime.revision == step + 1
    assert bias.runtime.state["saved_cv_nums"].item() == step // 2
    # Preparation can bind the new load without advancing the trajectory.
    start = step if prepared else step - 1
    assert sim._conditions_clock == (start, start * sim.dt)
    requested = sim.context.resolve(step=step, time=sim.time)
    if controller is None:  # Constant 1 GPa piston restart.
        target = applied = 1.0
    else:
        assert controller.index == step // 2
        target = 2.0 if step < 6 else 2.5
        applied = {3: 1.5, 4: 2.0, 5: 2.0, 6: 2.5}[start]
    pressure = pressure_to_eVA3(applied, "GPa")
    assert requested.target_stress == dict.fromkeys("xyz", pressure_to_eVA3(target, "GPa"))
    assert sim.conditions.target_stress == dict.fromkeys("xyz", pressure)
    piston = sim.state.mttk_barostat
    np.testing.assert_array_equal(cp.asnumpy(piston.reference_target_stress), pressure * np.eye(3))


def snapshot(sim, bias):
    atoms = sim.state.local
    frame = {
        "r": cp.asnumpy(atoms.r), "p": cp.asnumpy(atoms.p), "m": cp.asnumpy(atoms.m),
        "box": cp.asnumpy(sim.state.box), "atomic_number": cp.asnumpy(atoms.atomic_number),
        "pbc": cp.asnumpy(sim.state.pbc),
    }
    for name, extension in sim.state.iter_extensions():
        for key, value in extension.state_dict(sim.state, sim.conditions).items():
            if value is not None:
                frame[f"{name}.{key}"] = np.asarray(value)
    for name, packet in (("history", bias.runtime.state), ("force", bias.runtime.current)):
        for key, value in packet.items():
            frame[f"{name}.{key}"] = value.cpu().numpy()
    return frame


def continuous_control(root, artifact):
    sim, bias, controller = trajectory(artifact)

    def record(driver):
        step = driver.step_count
        if step >= 4:
            check_boundary(driver, bias, step, step + 1, controller=controller)
            np.savez(root / f"step{step}.npz", **snapshot(driver, bias))

    sim.attach(record)
    sim.run(7)
    sim.finalize()


def logger(path):
    return TableLogger(path, {"time_ps": lambda s: s.time}, interval=1, include_time=False)


def save(root, path, mode, sim, bias, controller):
    if mode == "scheduled":
        sim.checkpoint_every(4, path)
    for name in ("before", "after"):
        sim.observers.append(logger(root / f"{mode}-{name}.tsv"))
    sim.run(4)
    check_boundary(sim, bias, 4, 5, controller=controller)
    if mode == "prepared":
        sim.prepare()
        check_boundary(sim, bias, 4, 5, controller=controller, prepared=True)
        np.savez(root / "bound.npz", **snapshot(sim, bias))
        sim.save_checkpoint(path)
    sim.finalize()


def resume(root, path, mode, sim, bias, controller):
    # Rebuilding with the old input pressure is a correctable configuration error.
    initial = snapshot(sim, bias)
    with pytest.raises(ValueError, match=r"mismatch.*context"):
        sim.restore_checkpoint(path)
    assert (sim.step_count, sim.time, sim.conditions) == (0, 0.0, None)
    assert bias.runtime.last_step == -1 and bias.runtime.model_calls == controller.index == 0
    np.testing.assert_equal(snapshot(sim, bias), initial)

    sim.context.update_target_stress(dict.fromkeys("xyz", 2.0), unit="GPa")
    logs = [root / f"{mode}-{name}.tsv" for name in ("before", "after")]
    original = [log.read_bytes() for log in logs]
    sim.observers.append(logger(logs[0]))
    sim.restore_checkpoint(path)
    sim.observers.append(logger(logs[1]))
    for step in (4, 5, 6, 7):
        if step > 4:
            sim.step()
        prepared = mode == "prepared" and step == 4
        check_boundary(sim, bias, step, step - 4, controller=controller, prepared=prepared)
        reference = "bound.npz" if prepared else f"step{step}.npz"
        with np.load(root / reference, allow_pickle=False) as control:
            np.testing.assert_equal(snapshot(sim, bias), dict(control), err_msg=f"{mode} step {step}")
    sim.finalize()
    for log, prefix in zip(logs, original):
        assert log.read_bytes() == prefix
        rows = log.with_suffix(".part001.tsv").read_text().splitlines()
        assert rows == ["Step\ttime_ps"] + [f"{i}\t{i * sim.dt:.6e}" for i in (5, 6, 7)]


def main(root, restarting):
    artifact = manifest_path_for(root / "metad")
    if not restarting:
        make_bundle(root, "metad", device="cuda")
        continuous_control(root, artifact)
    for mode in ("scheduled", "prepared"):
        path = root / f"{mode}.npz"
        sim, bias, controller = trajectory(artifact)
        if restarting:
            resume(root, path, mode, sim, bias, controller)
        else:
            save(root, path, mode, sim, bias, controller)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.root, args.resume)
