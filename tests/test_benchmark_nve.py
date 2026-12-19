"""Public schedules and offline accounting of single-trajectory NVE runs."""
import sqlite3

import pytest

from tools.benchmark_nve import cuda_trace, interleave, parse_args, schedule, step_costs, timing_summary


def test_absolute_event_clock_after_warmup():
    args = parse_args(["--potential", "torchscript", "--model", "carbon.pt",
                       "--structure", "C.xyz", "--output", "run"])
    assert schedule(args.warmup, args.steps, args.save_every) == [100, 200]
    assert schedule(args.warmup, args.steps, args.observe_every) == list(range(30, 221, 10))
    assert schedule(15, 5, 5) == [20]
    assert schedule(16, 5, 5) == [20]
    # Archived NEP and TorchScript plans predate these opt-in parameters.
    assert not {"reference_model", "radial_table"}.intersection(vars(args))


def test_flash_requires_separate_reference_and_explicit_interpolation(capsys):
    common = ["--model", "best.pt", "--structure", "He.xyz", "--output", "run"]
    flash = [*common, "--potential", "flash"]
    with pytest.raises(SystemExit):
        parse_args(flash)
    assert "--reference-model" in capsys.readouterr().err
    pair = [*flash, "--reference-model", "ase-infer.pt"]
    assert parse_args(pair).radial_table == "off"
    assert parse_args([*pair, "--radial-table", "inline"]).radial_table == "inline"
    with pytest.raises(SystemExit):
        parse_args([*common, "--potential", "torchscript", "--radial-table", "inline"])
    assert "--potential flash" in capsys.readouterr().err


def test_shortened_window_still_requires_two_publications(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--potential", "torchscript", "--model", "carbon.pt",
                    "--structure", "C.xyz", "--output", "run", "--steps", "100"])
    assert "periodic saves" in capsys.readouterr().err


def test_rotated_rounds_keep_each_workload_separate():
    samples = []
    for repeat, case in interleave(3):
        cost = {"quiet": 2, "production": 3, "frequent": 4}[case] + repeat
        samples.append({"case": case, "repeat": repeat, "startup_s": 3, "warmup_s": 0.1,
                        "ms_per_step": cost, "ns_per_day": 43.2 / cost, "rebuilds": 2})
    assert len(samples) == 9
    assert [s["case"] for s in samples[::3]] == ["quiet", "production", "frequent"]
    summary = timing_summary(samples)
    assert summary["quiet"]["ms_per_step"]["median"] == 3
    assert summary["production"]["ms_per_step"]["population_sd"] == pytest.approx((2 / 3) ** 0.5)
    assert summary["frequent"]["ns_per_day"]["median"] == pytest.approx(43.2 / 5)


def test_flash_recapture_can_precede_the_next_neighbor_rebuild():
    # The number of active edges grows even when the candidate list is still valid.
    rows = [
        {"seconds": 0.008, "rebuilds": 0, "captures": 0},
        {"seconds": 1.770, "rebuilds": 0, "captures": 1},
        {"seconds": 0.009, "rebuilds": 1, "captures": 0},
    ]
    groups = step_costs(rows)
    assert groups["ordinary_s"]["n"] == 1
    assert groups["ordinary_s"]["median"] == 0.008
    assert groups["recapture_s"]["median"] == 1.770
    assert groups["rebuild_s"]["median"] == 0.009
    legacy = step_costs([{"seconds": 0.01, "rebuilds": 0}])
    assert legacy["ordinary_s"]["n"] == 1
    assert "recapture_s" not in legacy


def test_export_with_runtime_only_then_memcpy_activities(tmp_path):
    # On some driver/profiler combinations, Synchronize API data is
    # available even though device-side transfer records are missing.
    path = tmp_path / "trace.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds(id, value);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(nameId, start, end);
            INSERT INTO StringIds VALUES (1, 'cudaStreamSynchronize_v3020'), (2, 'cudaMemcpyAsync_v3020');
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1,5,10), (1,15,20), (2,24,30);
        """)
        api_only = cuda_trace(path)
        assert api_only["memcpy"] is None
        assert api_only["synchronization_apis"] == {
            "cudaStreamSynchronize_v3020": {"calls": 2, "cpu_seconds": pytest.approx(1e-8)}}
        db.executescript("""
            CREATE TABLE ENUM_CUDA_MEMCPY_OPER(id, label);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(copyKind, bytes);
            INSERT INTO ENUM_CUDA_MEMCPY_OPER VALUES (1, 'HtoD'), (2, 'DtoH');
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1,32), (2,4), (2,8);
        """)
    assert cuda_trace(path)["memcpy"] == {
        "HtoD": {"calls": 1, "bytes": 32}, "DtoH": {"calls": 2, "bytes": 12}}


def test_fingerprints_follow_same_layout_import_in_original_field_order():
    """Rebuild an input on the same State handle before comparing two runs.
    使用同一状态句柄重新导入构型，保留两个历史基线各自的字段顺序。
    """
    import hashlib
    import json

    import numpy as np
    from ase import Atoms
    from pydyn import State
    from tools.benchmark_nve import hash_state
    from tools.npt_statistics import _initial_hash

    atoms = Atoms("CuAg", positions=[[1., 2., 3.], [3.6, 2., 3.]], cell=[10.] * 3, pbc=True)
    atoms.set_momenta([[13., 2., 0.], [-13., -2., 0.]])
    state = State()
    fingerprints = []
    for shift in (0., 0.02):
        atoms.positions[0, 0] += shift
        state.from_atoms(atoms, momentum_units="pydyn")
        inputs = dict(r=atoms.positions, p=atoms.get_momenta(), m=atoms.get_masses(),
                      atomic_number=atoms.numbers, box=atoms.cell.array, pbc=atoms.pbc)
        nve = hashlib.sha256(b"PyDyn-NVE-Angstrom-amu-ps-v1")
        for name, value in inputs.items():
            nve.update(json.dumps([name, value.dtype.str, value.shape]).encode())
            nve.update(value.tobytes())
        npt = hashlib.sha256()
        for name in ("r", "p", "m", "box", "atomic_number", "pbc"):
            npt.update(inputs[name].tobytes())
        actual = hash_state(state), _initial_hash(state)
        assert actual == (nve.hexdigest(), npt.hexdigest())
        fingerprints.append(actual)
    assert all(a != b for a, b in zip(*fingerprints))
