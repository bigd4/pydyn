"""Real-Torch bias history and publication checks at completed MD boundaries."""

from pathlib import Path
import subprocess
import sys

import cupy as cp
import pytest
import torch

from pydyn.observers import HistoryRecorder
from .engine import make_sim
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
    cp.testing.assert_array_equal(sim.state.local.r, reference.state.local.r)
    cp.testing.assert_array_equal(sim.state.local.p, reference.state.local.p)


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
def test_deposition_and_periodic_checkpoint_recovery(tmp_path, failure):
    """A due checkpoint publishes only after all required outputs succeed."""
    _run_checkpoint_worker("bias_commit", tmp_path, failure)


def test_restart_at_metad_pressure_change(tmp_path):
    """Restart a scheduled pressure change before or after binding the new load."""
    _run_checkpoint_worker("bias_pressure", tmp_path)


def test_metad_restart_with_fresh_piston(tmp_path):
    """Direct NPT, copied NVT and copied NPT with a replacement piston."""
    _run_checkpoint_worker("bias_piston", tmp_path)
