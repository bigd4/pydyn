"""Real-Torch bias history and publication checks at completed MD boundaries."""

from pathlib import Path
import subprocess
import sys

import cupy as cp
import pytest
import torch

from pydyn.bias import PairedCheckpointWriter, load_checkpoint, save_checkpoint
from pydyn.observers import HistoryRecorder
from .engine import PHYSICAL_ID, make_sim
from .models import PairMetaD, fixture_config


@pytest.mark.parametrize("prepared", [False, True])
def test_extra_nvt_energy_log_keeps_metad_history(prepared):
    config = fixture_config("metad")
    reference, reference_bias, _ = make_sim(PairMetaD(), config, "nvt")
    sim, bias, _ = make_sim(PairMetaD(), config, "nvt")
    recorder = HistoryRecorder({
        "energy": lambda s: s.ensemble.get_conserved_energy(s.state, s.conditions),
        "deposits": lambda s: bias.runtime.state["saved_cv_nums"].item(),
    })
    sim.observers.append(recorder)
    if prepared:
        reference.prepare()
        sim.prepare()
    reference.run(6)
    sim.step()
    sim.run(5)
    assert [row["deposits"] for row in recorder.records] == [0, 1, 1, 2, 2, 3]
    assert bias.runtime.model_calls == reference_bias.runtime.model_calls == 7
    for name in bias.runtime.state:
        torch.testing.assert_close(bias.runtime.state[name], reference_bias.runtime.state[name],
                                   rtol=0, atol=0)
    for name in ("r", "p"):
        cp.testing.assert_array_equal(getattr(sim.state, name), getattr(reference.state, name))


def test_metad_log_write_failure_preserves_completed_progress(tmp_path, monkeypatch):
    log = tmp_path / "sampling"
    sim, bias, _ = make_sim(PairMetaD(), fixture_config("metad"), "nvt", log)
    sim.checkpoint_every(2, tmp_path / "latest.npz")
    observed = []
    sim.attach(lambda s: observed.append(s.step_count))
    sim.step()
    open_path = Path.open

    def disk_full(path, *args, **kwargs):
        if path == log / "GASGaussian.txt":
            raise OSError("disk full while appending hills")
        return open_path(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", disk_full)
    with pytest.raises(OSError, match="disk full"):
        sim.run(2)
    assert sim.step_count == bias.runtime.last_step == 2 and sim.time == 2 * sim.dt
    assert bias.runtime.state["saved_cv_nums"].item() == 1
    assert observed == [1] and not (tmp_path / "latest.npz").exists()
    with pytest.raises(RuntimeError, match="fresh checkpoint"):
        sim.step()


def _run_checkpoint_worker(module, tmp_path, *args):
    command = [sys.executable, "-m", f"tests.checkpoint_workers.{module}", str(tmp_path), *args]
    for flags in ([], ["--resume"]):
        result = subprocess.run(command + flags, cwd=Path(__file__).resolve().parents[3],
                                capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("failure", ["commit", "observer"])
def test_deposition_and_paired_writer_recovery(tmp_path, failure):
    """A writer registered before another observer still publishes last."""
    _run_checkpoint_worker("bias_commit", tmp_path, failure)


def test_paired_restart_at_metad_pressure_change(tmp_path):
    """Cover both callback orders and a manual save after pressure binding."""
    _run_checkpoint_worker("bias_pressure", tmp_path)


class PressureStages:
    """Advance a loading schedule using the callback's saved stage index."""

    def __init__(self):
        self.index = 0

    def __call__(self, sim):
        self.index += 1
        sim.context.update_target_stress(dict.fromkeys("xyz", self.index * 0.5), unit="GPa")

    def state_dict(self, state, conditions):
        return {"index": self.index}

    def load_state_dict(self, payload, state, conditions):
        self.index = payload["index"]


@pytest.mark.parametrize("periodic", [False, True])
def test_paired_save_rejects_missing_pressure_history_before_writing(tmp_path, periodic):
    sim, bias, _ = make_sim(PairMetaD(), fixture_config("metad"), "npt")
    path = tmp_path / "restart" / "pair.json"
    if periodic:
        sim.observers.append(PairedCheckpointWriter(bias, path, physical_id=PHYSICAL_ID, interval=4))
    control = PressureStages()
    sim.attach(control, interval=2)
    with pytest.raises(ValueError, match="stateful callback .*PressureStages.*NPZ"):
        sim.run(4)
        if not periodic:
            save_checkpoint(sim, bias, path, physical_id=PHYSICAL_ID)
    assert control.index == 2 and sim.step_count == bias.runtime.last_step == 4
    assert not path.parent.exists()
    with pytest.raises(RuntimeError, match="fresh checkpoint"):
        sim.step()


def test_paired_load_rejects_stateful_callback_before_applying_state(tmp_path):
    sim, bias, _ = make_sim(PairMetaD(), fixture_config("metad"), "npt")
    sim.run(4)
    path = save_checkpoint(sim, bias, tmp_path / "pair.json", physical_id=PHYSICAL_ID)

    fresh, other, _ = make_sim(PairMetaD(), fixture_config("metad"), "npt")
    initial = fresh.state.r.copy()
    registration = fresh.attach(PressureStages(), interval=2)
    with pytest.raises(ValueError, match="stateful callback .*PressureStages.*NPZ"):
        load_checkpoint(fresh, other, path, physical_id=PHYSICAL_ID)
    assert (fresh.step_count, fresh.time, fresh.conditions) == (0, 0.0, None)
    assert other.runtime.last_step == -1 and other.runtime.model_calls == 0
    cp.testing.assert_array_equal(fresh.state.r, initial)

    # This file came from a run without the controller. Correct the new script.
    fresh.observers.remove(registration)
    load_checkpoint(fresh, other, path, physical_id=PHYSICAL_ID)
    assert fresh.step_count == other.runtime.last_step == 4


def test_metad_paired_and_unified_restart_with_fresh_piston(tmp_path):
    """Direct NPT, copied NVT and copied NPT with a replacement piston."""
    _run_checkpoint_worker("bias_piston", tmp_path)
