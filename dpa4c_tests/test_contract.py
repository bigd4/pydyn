"""Run separately from tests/conftest.py, which intentionally mocks Torch."""
import json
import os
from pathlib import Path
import zipfile

import cupy as cp
import numpy as np
import pytest
import torch
from ase import Atoms

from pydyn import DPA4CForceModel, State
from pydyn.forces.dpa4c_force import read_dpa4c_metadata
from pydyn.plugins import register_plugin, list_plugins, clear_plugins


def metadata():
    return {"lower_input_kind": "dpa4c_canonical", "type_map": ["Ga", "N"],
            "rcut": 6., "output_keys": ["energy", "force", "virial"], "graph_edge_dtype": "float32"}


def archive(tmp_path, value):
    path = tmp_path / "model.pt2"
    with zipfile.ZipFile(path, "w") as stream:
        stream.writestr("model/extra/metadata.json", json.dumps(value))
    return path


def test_metadata_and_lazy_export(tmp_path):
    value = metadata()
    assert read_dpa4c_metadata(archive(tmp_path, value)) == value
    from pydyn.forces import DPA4CForceModel as backend
    assert backend is DPA4CForceModel


@pytest.mark.parametrize("key,value", [
    ("lower_input_kind", "nlist"), ("type_map", ["Ga", "Ga"]),
    ("type_map", ["not-an-element"]), ("rcut", 0), ("rcut", float("nan")),
    ("is_spin", True), ("has_message_passing", True), ("dim_fparam", 1),
    ("dim_aparam", 1), ("dim_chg_spin", 1), ("has_chg_spin_ebd", True),
    ("graph_edge_dtype", "float16"), ("output_keys", ["energy", "force"]),
])
def test_reject_unsupported_metadata(tmp_path, key, value):
    data = metadata()
    data[key] = value
    with pytest.raises(ValueError):
        read_dpa4c_metadata(archive(tmp_path, data))


def test_not_pygas_archive(tmp_path):
    path = tmp_path / "pygas.pt2"
    with zipfile.ZipFile(path, "w") as stream:
        stream.writestr("wrong.json", "{}")
    with pytest.raises(ValueError, match="Not a DeepMD"):
        read_dpa4c_metadata(path)
    with pytest.raises(ValueError, match=".pt2"):
        read_dpa4c_metadata(tmp_path / "model.pt")


def test_plugin_registration():
    register_plugin(DPA4CForceModel)
    try:
        assert "dpa4c" in list_plugins("force")["force"]
    finally:
        clear_plugins("force")


@pytest.fixture(scope="module")
def physical():
    model = os.environ.get("DPA4C_TEST_MODEL")
    if not model:
        pytest.skip("Set DPA4C_TEST_MODEL to a trusted validated GaN .pt2 to run real GPU tests")
    return DPA4CForceModel(Path(model), reproducibility="bitwise")


@pytest.fixture(scope="module")
def skin_physical():
    model = os.environ.get("DPA4C_TEST_MODEL")
    if not model:
        pytest.skip("Set DPA4C_TEST_MODEL to run real GPU neighbor-cache tests")
    return DPA4CForceModel(
        Path(model), reproducibility="bitwise", neighbor_skin=0.5
    )


def test_reproducibility_policy_validation(tmp_path):
    model = os.environ.get("DPA4C_TEST_MODEL")
    if not model:
        pytest.skip("Set DPA4C_TEST_MODEL to run real GPU constructor tests")
    fast = DPA4CForceModel(Path(model))
    assert fast.reproducibility == "tolerance"
    assert "reproducibility=tolerance" in fast.physical_id
    with pytest.raises(ValueError, match="reproducibility"):
        DPA4CForceModel(Path(model), reproducibility="invalid")
    with pytest.raises(ValueError, match="neighbor_skin"):
        DPA4CForceModel(Path(model), neighbor_skin=-0.1)


@pytest.fixture
def state():
    return State().from_atoms(Atoms("GaN", positions=[[5., 5., 5.], [7., 5., 5.]], cell=[16.] * 3, pbc=True))


def test_owned_outputs_and_exact_cache(physical, state):
    physical.compute(state, None)
    old = physical.results["forces"]
    saved = old.copy()
    calls = physical.evaluation_count
    physical.compute(state, None)
    assert physical.evaluation_count == calls
    state.r[1, 0] += 1e-10
    physical.compute(state, None)
    assert physical.evaluation_count == calls + 1
    state.r[1, 0] += 0.1
    physical.compute(state, None)
    cp.testing.assert_array_equal(old, saved)
    assert physical.results["forces"].dtype == cp.float64


def test_fresh_force_path_matches_full_and_flushes_batch(physical, state):
    physical.compute(state, None)
    state.r[0, 0] += 1.0e-8

    physical.begin_batch()
    physical.compute_fresh(state, None, properties=["forces"])
    fresh_force = physical.results["forces"].copy()
    assert set(physical.results) == {"forces"}
    assert physical._pending_finite is not None
    physical.end_batch()
    assert physical._pending_finite is None
    assert physical._batch_active is False

    physical.compute(state, None)
    cp.testing.assert_array_equal(fresh_force, physical.results["forces"])


def test_dpa4c_rejects_nested_batches(physical):
    physical.begin_batch()
    try:
        with pytest.raises(RuntimeError, match="cannot be nested"):
            physical.begin_batch()
    finally:
        physical.end_batch()


def test_dpa4c_batch_boundary_rejects_pending_nonfinite(physical):
    physical.begin_batch()
    physical._pending_finite = torch.zeros(
        (), dtype=torch.bool, device=physical.device
    )
    with pytest.raises(ValueError, match="nonfinite"):
        physical.end_batch()
    assert physical._batch_active is False
    assert physical._pending_finite is None
    assert physical.state is None
    assert physical.results == {}


def test_neighbor_skin_matches_rebuild_and_invalidates(physical, skin_physical, state):
    physical.compute(state, None)
    skin_physical.compute(state, None)
    for key in ("potential_energy", "forces", "virial"):
        cp.testing.assert_array_equal(
            skin_physical.results[key], physical.results[key]
        )
    rebuilds = skin_physical.graph_rebuild_count

    state.r[1, 0] += 0.01
    physical.compute(state, None)
    skin_physical.compute(state, None)
    assert skin_physical.graph_rebuild_count == rebuilds
    assert skin_physical.graph_reuse_count >= 1
    for key in ("potential_energy", "forces", "virial"):
        cp.testing.assert_array_equal(
            skin_physical.results[key], physical.results[key]
        )

    state.r[1, 0] += 0.3
    physical.compute(state, None)
    skin_physical.compute(state, None)
    assert skin_physical.graph_rebuild_count == rebuilds + 1
    for key in ("potential_energy", "forces", "virial"):
        cp.testing.assert_array_equal(
            skin_physical.results[key], physical.results[key]
        )

    state.box[0, 0] += 1.0e-8
    skin_physical.compute(state, None)
    assert skin_physical.graph_rebuild_count == rebuilds + 2

    state.atomic_number[0] = 7
    skin_physical.compute(state, None)
    assert skin_physical.graph_rebuild_count == rebuilds + 3


@pytest.mark.parametrize("case", ["partial_pbc", "float32", "fractional_types", "wrong_number", "nan", "left_handed"])
def test_reject_invalid_state(physical, state, case):
    if case == "partial_pbc":
        state.pbc = np.array([True, True, False])
    elif case == "float32":
        state.r = state.r.astype(cp.float32)
    elif case == "fractional_types":
        state.atomic_number = state.atomic_number.astype(cp.float64)
    elif case == "wrong_number":
        state.atomic_number[0] = 119
    elif case == "nan":
        state.r[0, 0] = cp.nan
    else:
        state.box[0] *= -1
    with pytest.raises(ValueError):
        physical.compute(state, None)


def test_deterministic_recomputation_and_nondefault_stream(physical, state):
    physical.compute(state, None)
    expected = {k: v.copy() for k, v in physical.results.items()}
    with cp.cuda.Stream(non_blocking=True):
        state.r = state.r.copy()
        physical.state = None
        physical.compute(state, None)
        for key in expected:
            cp.testing.assert_array_equal(physical.results[key], expected[key])


def test_checkpoint_pbc_on_gpu(physical, state):
    state.pbc = cp.asarray(state.pbc)
    physical.compute(state, None)
    calls = physical.evaluation_count
    physical.compute(state, None)
    assert physical.evaluation_count == calls


def test_empty_edges_and_nonperiodic(physical, state):
    state.pbc = np.zeros(3, dtype=bool)
    state.r[1, 0] = 15.
    physical.compute(state, None)
    assert all(bool(cp.isfinite(value).all()) for value in physical.results.values())
    assert physical.results["forces"].shape == (2, 3)


def test_frozen_graph_lower(state):
    model = os.environ.get("DPA4C_GRAPH_MODEL")
    if not model:
        pytest.skip("Set DPA4C_GRAPH_MODEL to additionally validate the uncompressed graph ABI")
    backend = DPA4CForceModel(model, reproducibility="bitwise")
    assert backend.metadata["lower_input_kind"] == "graph"
    backend.compute(state, None)
    types = [backend.metadata["type_map"].index("Ga"), backend.metadata["type_map"].index("N")]
    e, f, v = backend.reference.eval(cp.asnumpy(state.r), cp.asnumpy(state.box), types)
    np.testing.assert_allclose(backend.results["forces"].get(), f.reshape(2, 3), atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(backend.results["virial"].get(), v.reshape(3, 3), atol=1e-4, rtol=1e-5)
    np.testing.assert_allclose(float(backend.results["potential_energy"]), e.item(), atol=1e-4, rtol=1e-5)


def test_determinism_identity_cannot_change(physical, state):
    previous = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(not previous)
        with pytest.raises(RuntimeError, match="determinism policy"):
            physical.compute(state, None)
    finally:
        torch.use_deterministic_algorithms(previous)
