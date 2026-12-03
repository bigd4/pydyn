"""Driver, CLI and publication regressions for PIMD restart."""

from concurrent.futures import ThreadPoolExecutor
import errno
from functools import partial
import importlib.util
import os
from pathlib import Path
import stat
import sys
from threading import Barrier
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest

from pydyn import Constant, LinearRamp, TargetStress
from pydyn.dynamics import (
    BeadForceEvaluator,
    PILELangevinOp,
    RingPolymerInitializer,
    build_signature,
    capture_checkpoint,
    capture_simulation,
    load_checkpoint,
    restore_simulation_checkpoint,
    save_checkpoint,
)
from pydyn.forces import ForceEvaluator
from pydyn.forces.evaluator import ForceRegistry
from pydyn.forces.properties import FORCES
from pydyn.state import use_backend
from tests.test_beadforce_batch import HarmonicModel, PROPERTIES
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


@pytest.mark.parametrize("operation", ["capture", "restore"])
def test_checkpoint_boundary_excludes_force_callbacks(operation):
    class ObservedHarmonic(HarmonicProvider):
        on_force = None

        def compute_fresh(self, state, context, properties):
            if self.on_force is not None:
                self.on_force()
            return super().compute_fresh(state, context, properties)

    model = ObservedHarmonic()
    sim, ensemble, beads = _driver(
        _atoms(), initialize=True, force_evaluator=BeadForceEvaluator(model, PROPERTIES)
    )
    reference, _, reference_beads = _driver(_atoms(), initialize=True)
    initial = capture_simulation(sim)
    attempts = []

    def try_midstep():
        # The first PILE half-step has already drawn noise at the old clock.
        attempts.append((sim.step_count, ensemble.thermostat.draws))
        with pytest.raises(ValueError, match="completed.*boundary"):
            if operation == "capture":
                capture_simulation(sim)
            else:
                restore_simulation_checkpoint(initial, sim)

    model.on_force = try_midstep
    sim.step()
    reference.step()
    assert (0, 1) in attempts
    _assert_continuation(reference, sim, reference_beads, beads)
    assert ensemble.thermostat.draws == 2

    saved = capture_simulation(sim)
    resumed, _, resumed_beads = _driver(_atoms(), initialize=False)
    restore_simulation_checkpoint(saved, resumed)
    resumed.step()
    reference.step()
    _assert_continuation(reference, resumed, reference_beads, resumed_beads)


def _simulation_snapshot(sim):
    def copy_fields(obj, names):
        snapshot = {}
        for name in names:
            value = getattr(obj, name)
            snapshot[name] = None if value is None else cp.asnumpy(value).copy()
        return snapshot

    beads = sim.state.ring_polymer
    thermostat = sim.ensemble.thermostat
    piston = getattr(sim.ensemble, "barostat", None)
    return {
        "clock": (sim.step_count, sim.time),
        "initialized": sim._initialized,
        "state": copy_fields(sim.state, ("r", "p", "box", "m", "atomic_number", "pbc")),
        "beads": copy_fields(beads, ("bead_r", "bead_p", "nm_factor")),
        "reference_temperature": beads.T_ref,
        "thermostat": (thermostat.seed, thermostat.stream_id, thermostat.draws),
        "piston": None if piston is None else (
            piston.mass, piston.velocity, piston.seed, piston.stream_id, piston.draws
        ),
    }


@pytest.mark.parametrize("entry", ["initialize", "step", "capture", "restore"])
@pytest.mark.parametrize("target_pressure", [0.0, 1.0], ids=["agreeing", "conflicting"])
def test_bzp_pressure_is_checked_before_driver_state_writes(tmp_path, entry, target_pressure):
    sim, _, beads = _driver(_atoms(), initialize=entry != "initialize", ensemble_name="npt")
    if entry == "initialize":
        sim.initializer = [RingPolymerInitializer(rng=np.random.default_rng(7))]
        call = sim.initialize
    else:
        sim.run(2)
        if entry == "restore":
            save_checkpoint(capture_simulation(sim), tmp_path)
            payload = load_checkpoint(tmp_path)
            sim, _, beads = _driver(_atoms(), initialize=False, ensemble_name="npt")
            call = partial(restore_simulation_checkpoint, payload, sim)
        elif entry == "capture":
            call = partial(capture_simulation, sim)
        else:
            call = sim.step

    sim.context.target_stress = TargetStress.constant(
        dict.fromkeys(("x", "y", "z"), target_pressure), unit="GPa"
    )
    before = _simulation_snapshot(sim)
    if target_pressure == 1.0:
        with pytest.raises(ValueError, match=r"(?i)pressure.*(?:agree|conflict|match)"):
            call()
        np.testing.assert_equal(_simulation_snapshot(sim), before)
    else:
        result = call()
        expected_steps = {"initialize": 0, "step": 3, "capture": 2, "restore": 2}
        assert sim.step_count == expected_steps[entry]
        assert beads.bead_r is not None and beads.bead_p is not None
        if entry == "capture":
            assert result["clock"]["step"] == 2
            np.testing.assert_equal(_simulation_snapshot(sim), before)
        elif entry == "restore":
            assert sim.ensemble.barostat.draws == sim.ensemble.thermostat.draws == 4


class _TabulatedHarmonic(HarmonicModel):
    def __init__(self, xp, coefficient):
        super().__init__(xp)
        self.table = np.ones(2048)
        self.table[1024] = coefficient
        self.gain = self.table[1024:1025]


class _WeightedHarmonic(_TabulatedHarmonic):
    def state_dict(self):
        return {"weights": self.table}


def _model_driver(evaluator, *, initialize):
    sim, _, _ = _driver(
        _atoms(), initialize=initialize,
        force_evaluator=BeadForceEvaluator(evaluator, PROPERTIES),
    )
    return sim


@pytest.mark.parametrize(
    ("route", "capture_options", "restore_options"),
    [
        pytest.param(
            "declared-table", {"provenance": True}, {"provenance": True},
            id="declared-table",
        ),
        pytest.param(
            "declared-table", {"require_weights": True}, {},
            id="declared-table-require-weights",
        ),
        pytest.param(
            "declared-table", {"require_weights": True, "provenance": True}, {},
            id="declared-table-require-weights-with-provenance",
        ),
        pytest.param(
            "weighted-default", {"require_weights": True, "provenance": True},
            {"provenance": True}, id="weighted-default",
        ),
        pytest.param(
            "weighted-default", {"require_weights": True}, {}, id="weights-alone",
        ),
        pytest.param(
            "weighted-explicit", {"require_weights": True, "provenance": True},
            {"provenance": True}, id="weighted-explicit",
        ),
    ],
)
def test_signed_checkpoint_checks_middle_coefficient_after_disk_round_trip(
    tmp_path, route, capture_options, restore_options
):
    class DeclaredHarmonic(_TabulatedHarmonic):
        def parameters(self):
            return {"table": {"coefficients": self.table}}

    def configured(coefficient, *, initialize):
        if route == "declared-table":
            provider = DeclaredHarmonic(np, coefficient)
        else:
            provider = _WeightedHarmonic(np, coefficient)
        if route == "weighted-explicit":
            # None of the requested properties use the unidentified default.
            registry = ForceRegistry(default_model=HarmonicModel(np, sign=-1.0))
            registry.register(PROPERTIES, provider)
            evaluator = ForceEvaluator(registry)
        else:
            evaluator = ForceEvaluator.from_model(provider)
        return _model_driver(evaluator, initialize=initialize)

    source = configured(1.0, initialize=True)
    source.run(2)
    # A repr digest misses the middle entry with ordinary display truncation.
    with np.printoptions(threshold=1000):
        save_checkpoint(capture_simulation(source, **capture_options), tmp_path)
        payload = load_checkpoint(tmp_path)

        resumed = configured(1.0, initialize=False)
        restore_simulation_checkpoint(payload, resumed, **restore_options)

        changed = configured(2.0, initialize=False)
        before = _simulation_snapshot(changed)
        with pytest.raises(ValueError, match=r"(?i)provider|weight|model"):
            restore_simulation_checkpoint(payload, changed, **restore_options)
        np.testing.assert_equal(_simulation_snapshot(changed), before)
    source.run(2)
    resumed.run(2)
    np.testing.assert_equal(_simulation_snapshot(resumed), _simulation_snapshot(source))


@pytest.mark.parametrize("provenance", [False, True], ids=["weights-alone", "with-provenance"])
def test_require_weights_rejects_an_unidentified_active_route(provenance):
    weighted = _WeightedHarmonic(np, 1.0)
    force_provider = HarmonicModel(np, sign=-1.0)
    registry = ForceRegistry({FORCES: force_provider}, default_model=weighted)
    sim = _model_driver(ForceEvaluator(registry), initialize=True)
    sim.step()
    assert force_provider.serial_calls
    assert capture_simulation(sim, provenance=provenance)["clock"]["step"] == 1

    before = _simulation_snapshot(sim)
    with pytest.raises(ValueError, match=r"(?i)weights|identity"):
        capture_simulation(sim, require_weights=True, provenance=provenance)
    np.testing.assert_equal(_simulation_snapshot(sim), before)


@pytest.mark.parametrize(
    ("source_xp", "target_xp"),
    [(np, np), (cp, cp), (np, cp)],
    ids=["numpy-resume", "cupy-resume", "numpy-to-cupy"],
)
def test_strict_seeded_checkpoint_checks_random_backend(tmp_path, source_xp, target_xp):
    if cp in (source_xp, target_xp):
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as error:
            pytest.skip(f"CUDA unavailable: {error}")
        if count == 0:
            pytest.skip("No CUDA device")

    options = {"model_fingerprint": "harmonic:2", "provenance": True}
    with use_backend(source_xp.__name__):
        source = _model_driver(
            ForceEvaluator.from_model(_WeightedHarmonic(source_xp, 2.0)), initialize=True,
        )
        source.run(2)
        assert isinstance(source.state.ring_polymer.bead_p, source_xp.ndarray)
        save_checkpoint(capture_simulation(source, **options), tmp_path)
        source.run(2)
        reference = _simulation_snapshot(source)

    payload = load_checkpoint(tmp_path)
    with use_backend(target_xp.__name__):
        resumed = _model_driver(
            ForceEvaluator.from_model(_WeightedHarmonic(target_xp, 2.0)), initialize=False,
        )
        assert isinstance(resumed.state.r, target_xp.ndarray)
        if target_xp is source_xp:
            restore_simulation_checkpoint(payload, resumed, **options)
            resumed.run(2)
            assert isinstance(resumed.state.ring_polymer.bead_p, target_xp.ndarray)
            np.testing.assert_equal(_simulation_snapshot(resumed), reference)
        else:
            before = _simulation_snapshot(resumed)
            with pytest.raises(ValueError, match=r"(?i)backend|rng|random|algorithm"):
                restore_simulation_checkpoint(payload, resumed, **options)
            np.testing.assert_equal(_simulation_snapshot(resumed), before)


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
    def optimized(neighbor, model, *, runtime_properties):
        # Existing eager checkpoints include the order of this tuple in provider identity.
        assert runtime_properties == ("potential_energy", "forces", "virial")
        return HarmonicProvider()

    monkeypatch.setattr(example, "OptimizedMiaoForceModel", optimized)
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


@pytest.mark.parametrize("pbc", [None, np.zeros(3, dtype=bool)])
def test_no_cell_nvt_disk_restart_preserves_geometry_and_trajectory(tmp_path, pbc):
    sim, ensemble, beads = _driver(_atoms(), initialize=True)
    sim.state.box, sim.state.pbc = None, pbc
    sim.run(3)
    save_checkpoint(capture_simulation(sim, require_weights=True), tmp_path)
    payload = load_checkpoint(tmp_path)
    assert payload["state"]["box"] is None
    if pbc is None:
        assert payload["state"]["pbc"] is None
    else:
        np.testing.assert_array_equal(payload["state"]["pbc"], pbc)

    resume, resumed_ensemble, resumed_beads = _driver(_atoms(), initialize=False)
    resume.state.pbc = pbc
    restore_simulation_checkpoint(payload, resume)
    assert resume.state.box is None
    sim.run(2)
    resume.run(2)
    assert (sim.step_count, sim.time) == (resume.step_count, resume.time)
    assert ensemble.thermostat.draws == resumed_ensemble.thermostat.draws
    np.testing.assert_array_equal(resumed_beads.bead_r, beads.bead_r)
    np.testing.assert_array_equal(resumed_beads.bead_p, beads.bead_p)


@pytest.mark.parametrize("name", ["nvt", "npt"])
def test_no_cell_checkpoint_rejects_periodic_axes_before_writes(name):
    sim, _, _ = _driver(_atoms(), initialize=True, ensemble_name=name)
    payload = capture_simulation(sim)
    sim.state.box = None
    with pytest.raises(ValueError, match="without a cell|positive volume"):
        capture_simulation(sim)
    payload["state"]["box"] = None
    resume, _, beads = _driver(_atoms(), initialize=False, ensemble_name=name)
    before = resume.state.r.copy()
    with pytest.raises(ValueError, match="without a cell"):
        restore_simulation_checkpoint(payload, resume)
    _assert_unrestored(resume, beads, before)


@pytest.mark.parametrize("field", ["r", "p", "bead_r", "bead_p"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_bead_or_centroid_rejected_before_noise(field, bad):
    sim, ensemble, beads = _driver(_atoms(), initialize=True)
    array = getattr(beads, field) if field.startswith("bead_") else getattr(sim.state, field)
    array.flat[0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        ensemble.step(sim.state, sim.context.resolve(step=0, time=0.0), sim.dt)
    assert ensemble.thermostat.draws == 0


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("bad_at_entry", [False, True])
def test_nonfinite_before_or_from_hook_rejected_before_integration(prepared, bad_at_entry):
    sim, ensemble, beads = _driver(_atoms(), initialize=True)
    calls = []

    def before_step(simulation):
        calls.append(simulation.step_count)
        beads.bead_p.flat[0] = np.nan

    sim.hooks = [SimpleNamespace(before_step=before_step)]
    if prepared:
        sim.prepare()
    if bad_at_entry:
        beads.bead_r.flat[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        sim.run(1)
    assert calls == ([] if bad_at_entry else [0])
    assert (sim.step_count, sim.time, ensemble.thermostat.draws) == (0, 0.0, 0)
    assert sim._failed
