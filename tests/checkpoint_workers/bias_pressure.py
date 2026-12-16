"""Restart paired MetaD/NPT checkpoints at a step-four loading change."""

import argparse
from pathlib import Path

import cupy as cp
import numpy as np
import pytest

from pydyn.bias import PairedCheckpointWriter, load_checkpoint, save_checkpoint
from pydyn.bias.base.artifact import manifest_path_for
from pydyn.context import pressure_to_eVA3
from tests.gpu_checks.sampling.engine import PHYSICAL_ID, make_sim
from tests.gpu_checks.sampling.models import fixture_config, make_bundle


def change_pressure(sim):
    sim.context.update_target_stress(dict.fromkeys("xyz", 1.0), unit="GPa")


def trajectory(artifact):
    sim, bias, _ = make_sim(artifact, fixture_config("metad"), "npt")
    sim.attach(change_pressure, interval=4)
    return sim, bias


def check_boundary(sim, bias, step, calls, *, prepared=False, pressure_step=4):
    assert sim.step_count == bias.runtime.last_step == step
    assert sim.time == step * sim.dt
    assert bias.runtime.model_calls == calls
    assert bias.runtime.revision == step + 1
    assert bias.runtime.state["saved_cv_nums"].item() == step // 2
    # Preparation can bind the new load without advancing the trajectory.
    start = step if prepared else step - 1
    assert sim._conditions_clock == (start, start * sim.dt)
    requested = sim.context.resolve(step=step, time=sim.time)
    pressure = pressure_to_eVA3(1.0, "GPa")
    assert requested.target_stress == dict.fromkeys("xyz", pressure)
    applied = pressure if start >= pressure_step else 0.0
    assert sim.conditions.target_stress == dict.fromkeys("xyz", applied)
    piston = sim.state.mttk_barostat
    np.testing.assert_array_equal(cp.asnumpy(piston.reference_target_stress), applied * np.eye(3))


def snapshot(sim, bias):
    fields = ("r", "p", "m", "box", "atomic_number", "pbc")
    frame = {key: cp.asnumpy(getattr(sim.state, key)) for key in fields}
    for name, extension in sim.state.iter_extensions():
        for key, value in extension.state_dict(sim.state, sim.conditions).items():
            if value is not None:
                frame[f"{name}.{key}"] = np.asarray(value)
    for name, packet in (("history", bias.runtime.state), ("force", bias.runtime.current)):
        for key, value in packet.items():
            frame[f"{name}.{key}"] = value.cpu().numpy()
    return frame


def continuous_control(root, artifact):
    sim, bias = trajectory(artifact)

    def record(driver):
        step = driver.step_count
        if step >= 4:
            check_boundary(driver, bias, step, step + 1)
            np.savez(root / f"step{step}.npz", **snapshot(driver, bias))

    sim.attach(record)
    sim.run(6)


def save(root, path, mode, sim, bias):
    if mode != "prepared":
        writer = PairedCheckpointWriter(bias, path, physical_id=PHYSICAL_ID, interval=2)
        sim.observers.insert(0 if mode == "writer_first" else 1, writer)
    sim.run(4)
    check_boundary(sim, bias, 4, 5)
    if mode == "prepared":
        sim.prepare()
        check_boundary(sim, bias, 4, 5, prepared=True)
        np.savez(root / "prepared.npz", **snapshot(sim, bias))
        save_checkpoint(sim, bias, path, physical_id=PHYSICAL_ID)


def resume(root, path, mode, sim, bias):
    # Rebuilding with the old input pressure is a correctable configuration error.
    initial = snapshot(sim, bias)
    with pytest.raises(ValueError, match="context mismatch"):
        load_checkpoint(sim, bias, path, physical_id=PHYSICAL_ID)
    assert (sim.step_count, sim.time, sim.conditions) == (0, 0.0, None)
    assert bias.runtime.last_step == -1 and bias.runtime.model_calls == 0
    np.testing.assert_equal(snapshot(sim, bias), initial)

    change_pressure(sim)
    load_checkpoint(sim, bias, path, physical_id=PHYSICAL_ID)
    for step in (4, 5, 6):
        if step > 4:
            sim.step()
        prepared = mode == "prepared" and step == 4
        check_boundary(sim, bias, step, step - 4, prepared=prepared)
        reference = "prepared.npz" if prepared else f"step{step}.npz"
        with np.load(root / reference, allow_pickle=False) as control:
            np.testing.assert_equal(snapshot(sim, bias), dict(control), err_msg=f"{mode} step {step}")


def main(root, restarting):
    artifact = manifest_path_for(root / "metad")
    if not restarting:
        make_bundle(root, "metad", device="cuda")
        continuous_control(root, artifact)
    for mode in ("writer_first", "pressure_first", "prepared"):
        path = root / f"{mode}.json"
        sim, bias = trajectory(artifact)
        if restarting:
            resume(root, path, mode, sim, bias)
        else:
            save(root, path, mode, sim, bias)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.root, args.resume)
