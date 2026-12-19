"""Trace declared fields at public State ownership boundaries."""

import json

import cupy as cp
import numpy as np
import pytest

from pydyn._state_fields import CORE_FIELDS, extension_owners
from pydyn.forces.cache import GEOMETRY_FIELDS, fields_intersect, normalize_fields
from pydyn.forces.properties import FORCES
from pydyn.state import SpinExtension
from tests.checkpoint_workers.dynamics import make
from tests.test_cache_mutations import make_sim
from tests.test_checkpoint_frame import make_emt_driver
from tests.test_force_cache import CountingForceModel
from tests.test_native_chains import native, simulation


def _live(state):
    atoms = state.local
    assert atoms.n_owned == state.n_global == len(atoms.r)
    values = {field.name: field.read(state) for field in CORE_FIELDS}
    assert values["n_global"] == state.n_global
    assert values["box"] is state.box
    assert values["pbc"] is state.pbc
    for name in ("r", "p", "m", "atomic_number"):
        assert values[name] is getattr(atoms, name), name
    return values


def _compare(state, reference):
    expected = _live(reference)
    for name, value in _live(state).items():
        np.testing.assert_array_equal(
            cp.asnumpy(value), cp.asnumpy(expected[name]), err_msg=name
        )


def test_fields_follow_device_binding_replacement_and_clear(native):
    sim = simulation()
    state = sim.state
    sim.initialize()
    assert sim.state is state
    snapshot = state.copy()
    assert snapshot.local is not state.local
    _compare(snapshot, state)
    source = _live(state)
    for name, value in _live(snapshot).items():
        if isinstance(value, cp.ndarray):
            assert value.data.ptr != source[name].data.ptr, name
        elif isinstance(value, np.ndarray):
            assert not np.shares_memory(value, source[name]), name

    original = state.local.p
    assert sim.prepare(backend="device")["execution_type"] == "hybrid"
    assert sim.state is state
    _compare(state, snapshot)
    resident = state.local.p
    assert resident is not original
    state.local.p = 0.99 * state.local.p
    cp.testing.assert_array_equal(_live(state)["p"], 0.99 * snapshot.local.p)
    sim.run(1)
    assert sim.state is state
    assert _live(state)["p"] is resident

    sim.prepare(False)
    assert sim.state is state
    assert _live(state)["p"] is not resident

    # The same seeded trajectory with an in-place edit must take the same step.
    control = simulation()
    control.prepare(backend="device")
    _compare(control.state, snapshot)
    control.state.local.p *= 0.99
    cp.testing.assert_array_equal(_live(control.state)["p"], 0.99 * snapshot.local.p)
    control.run(1)
    _compare(state, control.state)
    control.prepare(False)


def test_auto_callbacks_reacquire_local_fields_across_runs():
    sim = make_emt_driver("nve")
    state = sim.state
    frames = []

    def observe(driver):
        assert driver.state is state
        _live(driver.state)
        atoms = driver.state.local
        frames.append((driver.step_count, atoms.r[0].copy(), atoms.p[0].copy()))

    sim.attach(observe)
    sim.prepare(backend="auto")
    sim.run(1)
    replacement = 0.99 * state.local.p
    state.local.p = replacement
    assert _live(state)["p"] is replacement
    sim.run(2)
    assert sim.state is state

    # Compare each historical slice with direct steps and an in-place edit.
    control = make_emt_driver("nve")
    control.prepare(backend="auto")
    assert [step for step, _, _ in frames] == [1, 2, 3]
    for step, position, momentum in frames:
        if step == 2:
            control.state.local.p *= 0.99
        control.step()
        cp.testing.assert_array_equal(position, control.state.local.r[0])
        cp.testing.assert_array_equal(momentum, control.state.local.p[0])
    _compare(state, control.state)


def test_fields_follow_disk_restore_and_first_resumed_step(tmp_path):
    control = make("optimized")
    control.run(2)
    path = control.save_checkpoint(tmp_path / "state.npz")
    # Read the actual file independently of both the registry and frame decoder.
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].tobytes())
    assert metadata["units"] == {
        "r": "angstrom", "box": "angstrom", "p": "amu*angstrom/ps",
        "m": "amu", "time": "ps", "energy": "eV",
    }
    state_node = dict(metadata["data"][1])["state"]
    assert tuple(dict(state_node[1])) == ("r", "p", "m", "atomic_number", "box", "pbc")

    resumed = make("optimized")
    state = resumed.state
    assert _live(state)["p"] is None
    resumed.restore_checkpoint(path)
    assert resumed.state is state
    _compare(state, control.state)

    control.step()
    resumed.step()
    assert resumed.step_count == control.step_count == 3
    _compare(resumed.state, control.state)


def test_core_contract_matches_atomic_and_global_values(mock_state):
    expected = {
        "r": ("atom.position", "angstrom", ("atom", "cartesian")),
        "p": ("atom.momentum", "amu*angstrom/ps", ("atom", "cartesian")),
        "m": ("atom.mass", "amu", ("atom",)),
        "atomic_number": ("atom.atomic_number", "1", ("atom",)),
        "box": ("system.cell", "angstrom", ("cell_vector", "cartesian")),
        "pbc": ("system.periodicity", "1", ("cell_vector",)),
        "n_global": ("system.atom_count", "1", ()),
    }
    assert len(CORE_FIELDS) == len(expected)
    assert {f.name: (f.field_id, f.unit, f.axes) for f in CORE_FIELDS} == expected
    for field in CORE_FIELDS:
        local = field.name in {"r", "p", "m", "atomic_number"}
        assert field.version == 1 and field.persistent == (field.name != "n_global")
        assert field.atom_axis == (0 if local else None)
        assert field.owner == ("state.local" if local else "state")
        assert field.path == ("local." + field.name if local else field.name)
        assert field.aliases == ()
        assert field.resolve_owner(mock_state) is (mock_state.local if local else mock_state)
        assert normalize_fields({field.field_id}) == {field.name}
        assert normalize_fields({field.name}) == {field.name}
        assert normalize_fields({field.path}) == {field.name}
        assert fields_intersect({field.path}, {field.name})
    _live(mock_state)
    assert normalize_fields({"N"}) is None
    assert normalize_fields({"local.unknown"}) is None
    assert not fields_intersect({"local.p"}, GEOMETRY_FIELDS)
    assert fields_intersect({"local.r"}, GEOMETRY_FIELDS)


def test_geometry_dependencies_follow_coordinate_replacement(mock_state):
    assert GEOMETRY_FIELDS == {"r", "box", "atomic_number", "pbc"}
    assert fields_intersect({"custom_input"}, GEOMETRY_FIELDS)
    assert not fields_intersect(set(), GEOMETRY_FIELDS)

    model = CountingForceModel()
    model.compute(mock_state, None, [FORCES])
    mock_state.local.p += 1
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 1
    mock_state.local.r = mock_state.local.r.copy()
    mock_state.local.r[1, 0] += 0.01
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 2
    cp.testing.assert_array_equal(model.results[FORCES], -mock_state.local.r)


@pytest.mark.parametrize("position", ["r", "local.r"])
def test_cache_reuse_and_refresh_after_external_edits(mock_state, position):
    """The provider and optimized Verlet must see the same edits across runs.
    分段运行间的编辑须同时通知提供者和优化 Verlet。
    """
    sim, model = make_sim(mock_state, True, [])
    model.cache_state_fields = frozenset({position, "box", "atomic_number", "pbc"})
    control, _ = make_sim(mock_state.copy(), False, [])
    sim.run(1)
    control.run(1)
    assert len(model.calls) == 2

    # The last force is still valid when only the momenta change.
    sim.state.local.p = sim.state.local.p * 0.95
    sim.invalidate_caches({"local.p"})
    control.state.local.p *= 0.95
    sim.run(1)
    control.run(1)
    assert len(model.calls) == 3
    _compare(sim.state, control.state)

    # Notify with the opposite spelling, then with an unrecognized name.
    for name in ("r" if position == "local.r" else "local.r", "local.positions"):
        sim.state.local.r = sim.state.local.r.copy()
        sim.state.local.r[1, 0] += 0.01
        sim.invalidate_caches({name})
        control.state.local.r[1, 0] += 0.01
        control.invalidate_caches()
        count = len(model.calls)
        sim.run(1)
        control.run(1)
        assert len(model.calls) == count + 2
        _compare(sim.state, control.state)


def test_extension_slots_follow_public_registration_changes(mock_state):
    spin = SpinExtension(cp.eye(mock_state.local.n_owned))
    mock_state.register_extension(spin)
    mock_state.register_extension(spin, name="moments")
    assert extension_owners(mock_state) == [(spin, ["spin", "moments"])]
    other = spin.copy()
    mock_state.register_extension(other, name="moments")
    assert extension_owners(mock_state) == [(spin, ["spin"]), (other, ["moments"])]
    mock_state.remove_extension("moments")
    assert extension_owners(mock_state) == [(spin, ["spin"])]
