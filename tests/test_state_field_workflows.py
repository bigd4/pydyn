"""Trace declared fields at public State ownership boundaries."""

import json

import cupy as cp
import numpy as np

from pydyn._state_fields import CORE_FIELDS, extension_owners
from pydyn.forces.cache import GEOMETRY_FIELDS, fields_intersect, normalize_fields
from pydyn.forces.properties import FORCES
from pydyn.state import SpinExtension
from tests.checkpoint_workers.dynamics import make
from tests.test_force_cache import CountingForceModel
from tests.test_native_chains import native, simulation


def _live(state):
    values = {field.name: field.read(state) for field in CORE_FIELDS}
    for name, value in values.items():
        assert value is getattr(state, name), name
    return values


def _compare(state, reference):
    for name, value in _live(state).items():
        np.testing.assert_array_equal(
            cp.asnumpy(value), cp.asnumpy(getattr(reference, name)), err_msg=name
        )


def test_fields_follow_device_binding_replacement_and_clear(native):
    sim = simulation()
    sim.initialize()
    state = sim.state
    snapshot = state.copy()
    _compare(snapshot, state)
    for name, value in _live(snapshot).items():
        if isinstance(value, cp.ndarray):
            assert value.data.ptr != getattr(state, name).data.ptr, name
        elif isinstance(value, np.ndarray):
            assert not np.shares_memory(value, getattr(state, name)), name

    original = state.p
    assert sim.prepare(backend="device")["execution_type"] == "hybrid"
    _compare(state, snapshot)
    resident = state.p
    assert resident is not original
    state.p = 0.99 * state.p
    cp.testing.assert_array_equal(_live(state)["p"], 0.99 * snapshot.p)
    sim.run(1)
    assert sim.state is state
    assert _live(state)["p"] is resident

    sim.prepare(False)
    assert sim.state is state and state.p is not resident

    # The same seeded trajectory with an in-place edit must take the same step.
    control = simulation()
    control.prepare(backend="device")
    _compare(control.state, snapshot)
    control.state.p *= 0.99
    control.run(1)
    _compare(state, control.state)
    control.prepare(False)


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
        "N": ("system.atom_count", "1", ()),
    }
    assert len(CORE_FIELDS) == len(expected)
    assert {f.name: (f.field_id, f.unit, f.axes) for f in CORE_FIELDS} == expected
    for field in CORE_FIELDS:
        assert field.version == 1 and field.owner == "state"
        assert field.aliases == () and field.persistent == (field.name != "N")
        assert field.atom_axis == (0 if field.name in {"r", "p", "m", "atomic_number"} else None)
        assert field.read(mock_state) is getattr(mock_state, field.name)
        assert normalize_fields({field.name}) == {field.name}


def test_geometry_dependencies_follow_coordinate_replacement(mock_state):
    assert GEOMETRY_FIELDS == {"r", "box", "atomic_number", "pbc"}
    assert fields_intersect({"custom_input"}, GEOMETRY_FIELDS)
    assert not fields_intersect(set(), GEOMETRY_FIELDS)

    model = CountingForceModel()
    model.compute(mock_state, None, [FORCES])
    mock_state.p += 1
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 1
    mock_state.r = mock_state.r.copy()
    mock_state.r[1, 0] += 0.01
    model.compute(mock_state, None, [FORCES])
    assert len(model.calls) == 2
    cp.testing.assert_array_equal(model.results[FORCES], -mock_state.r)


def test_extension_slots_follow_public_registration_changes(mock_state):
    spin = SpinExtension(cp.eye(mock_state.N))
    mock_state.register_extension(spin)
    mock_state.register_extension(spin, name="moments")
    assert extension_owners(mock_state) == [(spin, ["spin", "moments"])]
    other = spin.copy()
    mock_state.register_extension(other, name="moments")
    assert extension_owners(mock_state) == [(spin, ["spin"]), (other, ["moments"])]
    mock_state.remove_extension("moments")
    assert extension_owners(mock_state) == [(spin, ["spin"])]
