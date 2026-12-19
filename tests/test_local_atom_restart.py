"""Public driver checkpoints must publish atom fields to the current owner."""

import re

import cupy as cp
import numpy as np
import pytest

from pydyn.checkpoint import read_checkpoint_frame
from pydyn.state import RingPolymerExtension
from tests.checkpoint_workers.dynamics import make
from tests.checkpoint_workers.physical_state import create
from tests.test_checkpoint_frame import make_emt_driver


def _fields(state):
    atoms = state.local
    assert atoms.n_owned == state.n_global == len(atoms.r)
    assert len(atoms.m) == len(atoms.atomic_number) == atoms.n_owned
    assert atoms.p is None or len(atoms.p) == atoms.n_owned
    return (atoms.r, atoms.p, atoms.m, atoms.atomic_number, state.box, state.pbc)


@pytest.mark.parametrize("kind", ["verlet", "mc", "fire"])
def test_restore_local_atoms_and_publish_next_frame(tmp_path, kind):
    control, _ = create(kind)
    # Spin MC leaves positions fixed. Start from a displaced structure so
    # reading the restart driver's input coordinates would be detectable.
    control.state.local.r[0, 0] += 0.02
    control.step()
    control.step()
    # MD also preflights the candidate file during publication. This must
    # not replace any of the buffers still in use by the running driver.
    before = _fields(control.state)
    path = control.save_checkpoint(tmp_path / "saved.npz")
    assert all(x is y for x, y in zip(before, _fields(control.state)))

    resumed, _ = create(kind)
    state = resumed.state
    resumed.restore_checkpoint(path)
    assert resumed.state is state and resumed.step_count == 2
    for actual, expected in zip(_fields(state), _fields(control.state)):
        np.testing.assert_array_equal(cp.asnumpy(actual), cp.asnumpy(expected))

    next_path = tmp_path / "next.npz"
    resumed.checkpoint_every(3, next_path)
    control.step()
    resumed.step()
    assert resumed.state is state and resumed.step_count == control.step_count == 3
    frame = read_checkpoint_frame(next_path)
    assert frame.step == 3
    recorded = (frame.positions, frame.momenta, frame.masses, frame.atomic_numbers,
                frame.cell, frame.pbc)
    for actual, expected, saved in zip(_fields(state), _fields(control.state), recorded):
        np.testing.assert_array_equal(cp.asnumpy(actual), cp.asnumpy(expected))
        np.testing.assert_array_equal(saved, cp.asnumpy(expected))
    if kind == "mc":
        cp.testing.assert_array_equal(state.spin.spins, control.state.spin.spins)
        assert resumed.attempt_count == control.attempt_count


@pytest.mark.parametrize("field", ["m", "atomic_number", "pbc"])
def test_incompatible_structure_rejected_before_publication(tmp_path, field):
    """Catch a different isotope, species or periodicity before restoring any field.
    续跑时若同位素、元素或周期条件不匹配，应在写入前拒绝恢复。
    """
    source = make_emt_driver("nve")
    source.run(2)
    path = source.save_checkpoint(tmp_path / "trajectory.npz")
    fresh = make_emt_driver("nve")
    state = fresh.state
    if field == "m":
        state.local.m[0] = 62.93
    elif field == "atomic_number":
        state.local.atomic_number[0] = 28
    else:
        state.pbc[2] = True
    owner = state.local
    original = _fields(state)
    before = [value.copy() for value in original]
    expected_path = "State.pbc" if field == "pbc" else f"State.local.{field}"
    with pytest.raises(ValueError, match=re.escape(expected_path)):
        fresh.restore_checkpoint(path)
    assert fresh.step_count == 0 and state.local is owner
    for actual, previous, expected in zip(_fields(state), original, before):
        assert actual is previous
        cp.testing.assert_array_equal(actual, expected)


def test_rejected_ring_reference_leaves_local_owner_untouched(tmp_path):
    source = make("pimd_nve")
    source.run(1)
    path = source.save_checkpoint(tmp_path / "ring.npz")
    assert source.state.ring_polymer.T_ref == 300.0

    # The ring's explicit reference is checked after the core has been staged.
    fresh = make("pimd_nve")
    state = fresh.state
    ring = RingPolymerExtension(P=4, T_ref=350.0)
    state.register_extension(ring)
    original_owner = state.local
    original = _fields(state)
    snapshot = [cp.asnumpy(value).copy() for value in original]
    with pytest.raises(ValueError, match="T_ref"):
        fresh.restore_checkpoint(path)

    assert fresh.step_count == 0 and fresh.state is state
    assert state.local is original_owner
    for actual, previous, expected in zip(_fields(state), original, snapshot):
        assert actual is previous
        np.testing.assert_array_equal(cp.asnumpy(actual), expected)
    assert state.ring_polymer is ring and ring.bead_r is None and ring.bead_p is None
