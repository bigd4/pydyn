"""Driver, CLI and publication regressions for PIMD restart."""

from concurrent.futures import ThreadPoolExecutor
import errno
import importlib.util
import os
from pathlib import Path
import stat
import sys
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn import Constant, LinearRamp
from pydyn.dynamics import (
    BeadForceEvaluator,
    PILELangevinOp,
    build_signature,
    capture_checkpoint,
    capture_simulation,
    load_checkpoint,
    restore_simulation_checkpoint,
    save_checkpoint,
)
from pydyn.state import use_backend
from tests.test_pimd_ops import HarmonicProvider
from tests.test_pimd_resume_end_to_end import _atoms, _driver


@pytest.fixture(autouse=True)
def numpy_backend():
    with use_backend("numpy"):
        yield


def _replace_pile_halves(ensemble):
    slots = [i for i, (op, _) in enumerate(ensemble.op_list) if op is ensemble.thermostat]
    first = PILELangevinOp(tau=0.09, seed=7)
    last = PILELangevinOp(tau=0.13, seed=17, stream_id=2)
    for slot, op in zip(slots, (first, last)):
        ensemble.op_list[slot] = (op, ensemble.op_list[slot][1])
    return first, last


def _assert_unrestored(sim, extension, original_coordinates):
    assert (sim.step_count, sim.time) == (0, 0.0)
    assert extension.bead_r is None and extension.bead_p is None
    assert sim.ensemble.thermostat.draws == 0
    if hasattr(sim.ensemble, "barostat"):
        assert sim.ensemble.barostat.mass is None
        assert sim.ensemble.barostat.velocity == 0.0
        assert sim.ensemble.barostat.draws == 0
    np.testing.assert_array_equal(sim.state.r, original_coordinates)


def _assert_continuation(reference, resumed, reference_beads, resumed_beads):
    assert (resumed.step_count, resumed.time) == (reference.step_count, reference.time)
    for field in ("bead_r", "bead_p"):
        np.testing.assert_allclose(
            getattr(resumed_beads, field), getattr(reference_beads, field), rtol=1e-12, atol=1e-12
        )
    np.testing.assert_allclose(resumed.state.box, reference.state.box, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ensemble_name", ["nvt", "npt"])
def test_disk_roundtrip_restores_both_active_pile_streams(tmp_path, ensemble_name):
    source, ensemble, source_beads = _driver(_atoms(), initialize=True, ensemble_name=ensemble_name)
    source_pile = _replace_pile_halves(ensemble)
    source.run(3)
    checkpoint = capture_simulation(source, provenance=True)
    assert checkpoint["signature"]["tau"] == source_pile[0].tau
    assert ensemble.thermostat.draws == 0
    save_checkpoint(checkpoint, tmp_path)
    source.run(2)

    target, ensemble, target_beads = _driver(_atoms(), initialize=False, ensemble_name=ensemble_name)
    target_pile = _replace_pile_halves(ensemble)
    clock = restore_simulation_checkpoint(load_checkpoint(tmp_path), target, provenance=True)
    assert clock == {"step": 3, "time": pytest.approx(3 * target.dt, abs=1e-12)}
    assert [op.draws for op in target_pile] == [3, 3]
    if ensemble_name == "npt":
        assert ensemble.barostat.draws == 6

    target.run(2)
    _assert_continuation(source, target, source_beads, target_beads)
    assert [op.draws for op in target_pile] == [op.draws for op in source_pile] == [5, 5]
    assert ensemble.thermostat.draws == 0
    if ensemble_name == "npt":
        assert ensemble.barostat.draws == source.ensemble.barostat.draws == 10
        assert ensemble.barostat.velocity == pytest.approx(source.ensemble.barostat.velocity, abs=1e-12)
        assert ensemble.barostat.mass == source.ensemble.barostat.mass


@pytest.mark.parametrize("strict", [True, False])
def test_equal_seeds_cannot_hide_distinct_thermostat_aliases(strict):
    source, _, _ = _driver(_atoms(), initialize=True)
    source.run(3)
    payload = capture_simulation(source)
    target, ensemble, beads = _driver(_atoms(), initialize=False)
    original, coefficient = ensemble.op_list[-1]
    independent = PILELangevinOp(tau=original.tau, pilescale=original.pilescale, seed=original.seed)
    ensemble.op_list[-1] = (independent, coefficient)
    original_coordinates = target.state.r.copy()

    with pytest.raises(ValueError, match="aliases"):
        restore_simulation_checkpoint(payload, target, strict=strict)
    _assert_unrestored(target, beads, original_coordinates)
    assert independent.draws == 0


@pytest.mark.parametrize("unsupported", ["opaque pile", "foreign operation", "disconnected piston"])
def test_unrepresentable_operator_topology_is_refused_on_capture_and_restore(tmp_path, unsupported):
    source, _, _ = _driver(_atoms(), initialize=True, ensemble_name="npt")
    source.run(1)
    payload = capture_simulation(source)
    target, ensemble, beads = _driver(_atoms(), initialize=False, ensemble_name="npt")
    original_coordinates = target.state.r.copy()
    path = tmp_path / "invalid"

    for driver in (source, target):
        if unsupported == "opaque pile":
            slot = next(i for i, (op, _) in enumerate(driver.ensemble.op_list) if op is driver.ensemble.thermostat)
            driver.ensemble.op_list[slot] = (PILELangevinOp(rng=np.random.default_rng(17)), 0.5)
            message = "opaque random source"
        elif unsupported == "foreign operation":
            driver.ensemble.op_list.insert(0, (SimpleNamespace(apply=lambda *args: None), 0.5))
            message = "unsupported PIMD operator"
        else:
            driver.ensemble.barostat = type(ensemble.barostat)(seed=7, stream_id=1)
            message = "shared, registered piston"

    with pytest.raises(ValueError, match=message):
        save_checkpoint(capture_simulation(source), path)
    assert not path.exists()
    for strict in (True, False):
        with pytest.raises(ValueError, match=message):
            restore_simulation_checkpoint(payload, target, strict=strict)
        _assert_unrestored(target, beads, original_coordinates)


@pytest.mark.parametrize("ensemble_name", ["nvt", "npt"])
def test_legacy_v2_named_noise_blocks_resume_with_provenance(tmp_path, ensemble_name):
    source, ensemble, source_beads = _driver(_atoms(), initialize=True, ensemble_name=ensemble_name)
    source.run(3)
    legacy = capture_checkpoint(
        source.state, source_beads, step=source.step_count, time=source.time,
        thermostat=ensemble.thermostat, barostat=getattr(ensemble, "barostat", None),
        signature=build_signature(source, provenance=True, model_fingerprint="harmonic:2"),
    )
    legacy["version"] = 2
    save_checkpoint(legacy, tmp_path)
    snapshot = tmp_path / "checkpoint.snapshot"
    names = ("checkpoint.npz", "checkpoint.json")
    for name in names:
        (snapshot / name).rename(tmp_path / name)
    snapshot.rmdir()
    source.run(2)

    original_files = [(tmp_path / name).read_bytes() for name in names]
    with pytest.raises(FileExistsError):
        save_checkpoint(capture_simulation(source), tmp_path)
    assert [(tmp_path / name).read_bytes() for name in names] == original_files

    target, _, target_beads = _driver(_atoms(), initialize=False, ensemble_name=ensemble_name)
    loaded = load_checkpoint(tmp_path)
    assert loaded["version"] == 2
    restore_simulation_checkpoint(
        loaded, target, provenance=True, signature={"model_fingerprint": "harmonic:2"},
    )
    target.run(2)
    _assert_continuation(source, target, source_beads, target_beads)


def test_legacy_v2_with_incomplete_thermostat_history_is_refused():
    source, ensemble, source_beads = _driver(_atoms(), initialize=True)
    original, coefficient = ensemble.op_list[-1]
    independent = PILELangevinOp(tau=original.tau, pilescale=original.pilescale, seed=17)
    ensemble.op_list[-1] = (independent, coefficient)
    source.run(3)
    legacy = capture_checkpoint(
        source.state, source_beads, step=source.step_count, time=source.time,
        thermostat=ensemble.thermostat, signature=build_signature(source, provenance=True),
    )
    legacy["version"] = 2
    assert legacy["thermostat"]["draws"] == 3

    target, _, beads = _driver(_atoms(), initialize=False)
    coordinates = target.state.r.copy()
    with pytest.raises(ValueError, match="counter does not cover both operator slots"):
        restore_simulation_checkpoint(legacy, target, provenance=True)
    _assert_unrestored(target, beads, coordinates)


def test_stamped_npt_rejects_missing_and_mismatched_fingerprints_before_mutation(tmp_path):
    source, _, _ = _driver(_atoms(), initialize=True, ensemble_name="npt")
    source.run(2)
    save_checkpoint(capture_simulation(source, model_fingerprint="harmonic:2"), tmp_path)
    payload = load_checkpoint(tmp_path)
    target, ensemble, target_beads = _driver(_atoms(), initialize=False, ensemble_name="npt")
    ensemble.force_evaluator._evaluator.k = 9.0
    original_coordinates = target.state.r.copy()

    for argument in ({}, {"model_fingerprint": "harmonic:9"}):
        with pytest.raises(ValueError, match="model_fingerprint"):
            restore_simulation_checkpoint(payload, target, **argument)
        _assert_unrestored(target, target_beads, original_coordinates)


def test_provider_fingerprint_is_read_from_every_active_kick():
    class IdentifiedHarmonic(HarmonicProvider):
        def model_fingerprint(self):
            return f"harmonic:{self.k:g}"

    source, _, _ = _driver(_atoms(), initialize=True)
    source.run(2)
    payload = capture_simulation(source, model_fingerprint="harmonic:2")
    target, ensemble, target_beads = _driver(_atoms(), initialize=False)
    ensemble.force_evaluator._evaluator = IdentifiedHarmonic()
    slot = max(i for i, (op, _) in enumerate(ensemble.op_list) if hasattr(op, "force_evaluator"))
    original = ensemble.op_list[slot]
    kick, coefficient = original
    changed = IdentifiedHarmonic(k=9.0)
    ensemble.op_list[slot] = (type(kick)(BeadForceEvaluator(changed, kick.force_evaluator.properties)), coefficient)

    original_coordinates = target.state.r.copy()
    with pytest.raises(ValueError, match="model_fingerprint"):
        restore_simulation_checkpoint(payload, target)
    _assert_unrestored(target, target_beads, original_coordinates)

    ensemble.op_list[slot] = original
    assert restore_simulation_checkpoint(payload, target)["step"] == 2


def test_provider_adapter_identity_alone_cannot_certify_model_weights():
    source, _, _ = _driver(_atoms(), initialize=True)
    source.run(2)
    payload = capture_simulation(source, model_fingerprint="adapter:settings")
    target, ensemble, target_beads = _driver(_atoms(), initialize=False)
    ensemble.force_evaluator._evaluator.k = 9.0
    ensemble.force_evaluator._evaluator.physical_id = "adapter:settings"
    coordinates = target.state.r.copy()

    with pytest.raises(ValueError, match="model_fingerprint"):
        restore_simulation_checkpoint(payload, target)
    _assert_unrestored(target, target_beads, coordinates)


@pytest.mark.parametrize("source_schedule", [300.0, Constant(300.0)])
def test_constant_temperature_representations_can_cross_resume(tmp_path, source_schedule):
    source, _, source_beads = _driver(_atoms(), initialize=True)
    source.context.target_temp = source_schedule
    source.run(3)
    payload = capture_simulation(source)
    save_checkpoint(payload, tmp_path)
    assert payload["signature"]["temperature"] == 300.0
    source.run(2)

    target, _, target_beads = _driver(_atoms(), initialize=False)
    target.context.target_temp = 300.0 if isinstance(source_schedule, Constant) else Constant(300.0)
    assert payload["signature"] == build_signature(target)
    restore_simulation_checkpoint(load_checkpoint(tmp_path), target)
    target.run(2)
    _assert_continuation(source, target, source_beads, target_beads)


def test_dynamic_temperature_is_outside_checkpoint_support():
    source, _, _ = _driver(_atoms(), initialize=True)
    source.run(1)
    payload = capture_simulation(source)
    ramp = LinearRamp(300.0, 600.0, 0.0, 0.01)
    source.context.target_temp = ramp
    with pytest.raises(ValueError, match="constant temperature"):
        capture_simulation(source)

    target, _, beads = _driver(_atoms(), initialize=False)
    target.context.target_temp = ramp
    original_coordinates = target.state.r.copy()
    for strict in (True, False):
        with pytest.raises(ValueError, match="constant temperature"):
            restore_simulation_checkpoint(payload, target, strict=strict)
        _assert_unrestored(target, beads, original_coordinates)


def _disable_posix_publication(monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", None)
    monkeypatch.delattr(os, "link", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)


@pytest.mark.parametrize("directory_sync", ["host", "unavailable", "unsupported"])
def test_interruption_at_publication_is_unreadable_and_retry_keeps_unrelated_files(
    tmp_path, monkeypatch, directory_sync,
):
    source, _, source_beads = _driver(_atoms(), initialize=True)
    source.run(2)
    payload = capture_simulation(source)
    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("keep", encoding="utf-8")
    unrelated_stage = tmp_path / ".pimd-checkpoint-notes"
    unrelated_stage.mkdir()
    (unrelated_stage / "log.txt").write_text("keep too", encoding="utf-8")
    snapshot = tmp_path / "checkpoint.snapshot"
    rejected_syncs = []

    if directory_sync == "unavailable":
        _disable_posix_publication(monkeypatch)
    elif directory_sync == "unsupported":
        real_fsync = os.fsync

        def sync(descriptor):
            if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                rejected_syncs.append(descriptor)
                raise OSError(errno.EINVAL, "directory synchronization unavailable")
            return real_fsync(descriptor)

        monkeypatch.setattr(os, "fsync", sync)

    real_rename = os.rename

    def interrupt(source_path, target_path):
        if Path(target_path) == snapshot:
            assert {path.name for path in Path(source_path).iterdir()} == {"checkpoint.npz", "checkpoint.json"}
            with pytest.raises(FileNotFoundError):
                load_checkpoint(tmp_path)
            raise OSError("injected checkpoint publication failure")
        return real_rename(source_path, target_path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", interrupt)
        with pytest.raises(OSError, match="injected checkpoint publication failure"):
            save_checkpoint(payload, tmp_path)
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path)
    save_checkpoint(payload, tmp_path)
    if directory_sync == "unsupported" and hasattr(os, "O_DIRECTORY"):
        assert rejected_syncs

    target, _, target_beads = _driver(_atoms(), initialize=False)
    restore_simulation_checkpoint(load_checkpoint(tmp_path), target)
    _assert_continuation(source, target, source_beads, target_beads)
    assert unrelated.read_text(encoding="utf-8") == "keep"
    assert (unrelated_stage / "log.txt").read_text(encoding="utf-8") == "keep too"
    assert set(tmp_path.iterdir()) == {unrelated, unrelated_stage, snapshot}


def test_concurrent_saves_leave_only_the_winners_snapshot(tmp_path, monkeypatch):
    source, _, _ = _driver(_atoms(), initialize=True)
    source.run(1)
    first = capture_simulation(source)
    source.run(1)
    second = capture_simulation(source)
    ready = Barrier(2)
    real_rename = os.rename

    def rename_when_both_staged(source_path, target_path):
        if Path(target_path) == tmp_path / "checkpoint.snapshot":
            ready.wait(timeout=5)
        return real_rename(source_path, target_path)

    _disable_posix_publication(monkeypatch)
    monkeypatch.setattr(os, "rename", rename_when_both_staged)

    def write(payload):
        try:
            save_checkpoint(payload, tmp_path)
        except FileExistsError:
            return None
        return payload

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [item for item in pool.map(write, (first, second)) if item is not None]
    assert len(winners) == 1
    saved = load_checkpoint(tmp_path)
    assert saved["clock"] == winners[0]["clock"]
    np.testing.assert_array_equal(saved["extension"]["bead_p"], winners[0]["extension"]["bead_p"])
    assert [path.name for path in tmp_path.iterdir()] == ["checkpoint.snapshot"]


@pytest.mark.parametrize("name, is_directory", [
    ("checkpoint.npz", False),
    ("checkpoint.json", False),
    ("checkpoint.snapshot", False),
    ("checkpoint.snapshot", True),
])
def test_save_preserves_an_unrelated_entry_at_a_reserved_path(tmp_path, name, is_directory):
    source, _, _ = _driver(_atoms(), initialize=True)
    source.run(1)
    reserved = tmp_path / name
    if is_directory:
        reserved.mkdir()
    else:
        reserved.write_text("existing content", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_checkpoint(capture_simulation(source), tmp_path)
    if is_directory:
        assert reserved.is_dir() and not list(reserved.iterdir())
    else:
        assert reserved.read_text(encoding="utf-8") == "existing content"
    assert list(tmp_path.iterdir()) == [reserved]


@pytest.mark.parametrize("fingerprint", [None, "harmonic:9", "harmonic:2"])
def test_example_cli_resume_uses_the_supplied_fingerprint(tmp_path, monkeypatch, fingerprint):
    source, _, _ = _driver(_atoms(), initialize=True)
    source.run(2)
    save_checkpoint(capture_simulation(source, model_fingerprint="harmonic:2"), tmp_path)
    script = Path(__file__).resolve().parents[1] / "examples/dynamics/pimd-ensembles/run.py"
    spec = importlib.util.spec_from_file_location("pimd_ensembles_cli", script)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    target, ensemble, beads = _driver(_atoms(), initialize=False)
    coordinates = target.state.r.copy()

    # The CLI's model loading is CUDA-specific. Use the real NumPy driver and
    # checkpoint functions to test what the parsed identity does at resume.
    def ignore(*args, **kwargs):
        pass

    monkeypatch.setattr(example, "cp", SimpleNamespace(random=SimpleNamespace(seed=ignore)))
    monkeypatch.setattr(example, "torch", SimpleNamespace(
        load=lambda *args, **kwargs: SimpleNamespace(cutoff=1.0),
        set_num_threads=ignore, set_float32_matmul_precision=ignore,
    ))
    monkeypatch.setattr(example, "read", lambda path: _atoms())
    monkeypatch.setattr(example, "VerletCudaNeighborList", ignore)
    monkeypatch.setattr(example, "OptimizedMiaoForceModel", lambda *args, **kwargs: HarmonicProvider())
    monkeypatch.setattr(example, "build_simulation", lambda *args, **kwargs: (target.state, beads, ensemble, target))
    argv = [str(script), "--structure", "input.xyz", "--model-file", "model.pt",
            "--steps", "1", "--resume-from", str(tmp_path)]
    if fingerprint is not None:
        argv.extend(("--model-fingerprint", fingerprint))
    monkeypatch.setattr(sys, "argv", argv)

    if fingerprint == "harmonic:2":
        assert example.main() == 0
        assert target.step_count == 3
    else:
        with pytest.raises(ValueError, match="model_fingerprint"):
            example.main()
        _assert_unrestored(target, beads, coordinates)
