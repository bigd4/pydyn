"""Public structure imports with an optional integer change of lattice basis."""
import cupy as cp
import numpy as np
import pytest
from ase import Atoms, units
from ase.io import read

from pydyn import SimulationContext, State
from pydyn.checkpoint import read_component_checkpoint, restore_component_state
from pydyn.dynamics import Ensemble, PositionOp, Simulation
from pydyn.observers import CheckpointWriter

pytestmark = pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")

IDENTITY = np.eye(3, dtype=int)


def structure(cell, pbc=True):
    # The first atom lies outside the primary cell, so wrapping is observable.
    return Atoms("CuNi", positions=[[28., -19., 13.], [1., 2., 3.]],
                 momenta=[[.5, -1., 2.], [3., -2., 1.]], cell=cell, pbc=pbc)


def import_basis(atoms, **options):
    source = atoms.copy()
    target = State()
    state, transform = target.from_atoms(atoms, return_transform=True, **options)
    assert state is target
    assert isinstance(transform, np.ndarray) and np.issubdtype(transform.dtype, np.integer)
    assert transform.shape == (3, 3)
    box = cp.asnumpy(state.box)
    np.testing.assert_allclose(box, transform @ source.cell, atol=1e-12)
    np.testing.assert_array_equal(state.pbc, source.pbc)
    np.testing.assert_array_equal(cp.asnumpy(state.local.r), source.positions)
    np.testing.assert_array_equal(cp.asnumpy(state.local.p), source.get_momenta() * (1000.0 * units.fs))
    np.testing.assert_array_equal(atoms.cell, source.cell)
    np.testing.assert_array_equal(atoms.pbc, source.pbc)
    for name in source.arrays:
        np.testing.assert_array_equal(atoms.arrays[name], source.arrays[name])

    # Both integer maps preserve the lattice of periodic images in its slots.
    inverse = np.rint(np.linalg.inv(transform)).astype(int)
    np.testing.assert_array_equal(inverse @ transform, IDENTITY)
    for mapping in (transform, inverse):
        np.testing.assert_array_equal(mapping[np.ix_(source.pbc, ~source.pbc)], 0)
    images = np.array([[2, -3, 1], [-1, 4, -3]]) * source.pbc
    np.testing.assert_allclose((images @ inverse) @ box, images @ source.cell, atol=1e-12)
    return box, transform


def test_default_import_round_trips_original_left_handed_axes():
    atoms = structure([[2, 3, 1], [4, 1, 1], [1, 0, 3]], [True, False, True])
    assert np.linalg.det(atoms.cell) < 0
    state = State()
    assert state.from_atoms(atoms) is state
    exported = state.to_atoms()
    np.testing.assert_array_equal(exported.cell, atoms.cell)
    np.testing.assert_array_equal(exported.pbc, atoms.pbc)
    np.testing.assert_array_equal(exported.positions, atoms.positions)
    _, transform = import_basis(atoms)
    np.testing.assert_array_equal(transform, IDENTITY)


@pytest.mark.parametrize("parity,right_handed", [(1, False), (-1, False), (-1, True)])
def test_niggli_metric_and_fractional_map_in_laboratory_frame(parity, right_handed):
    # Strict Niggli form: increasing lengths, obtuse angles, no boundary ties.
    reduced = np.array([[2., 0., 0.], [-.4, 3., 0.], [-.25, -.6, 4.]])
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3
    shear = np.array([[1, 2, -1], [0, 1, 1], [0, 0, 1]])
    atoms = structure(parity * shear @ reduced @ rotation)
    box, transform = import_basis(atoms, reduce_cell=True, right_handed=right_handed)
    np.testing.assert_allclose(box @ box.T, reduced @ reduced.T, atol=1e-12)
    assert np.sign(np.linalg.det(box)) == (1 if right_handed else parity)
    new_fractional = np.linalg.solve(box.T, atoms.positions.T).T
    np.testing.assert_allclose(new_fractional @ transform,
                               atoms.get_scaled_positions(wrap=False), atol=1e-12)


@pytest.mark.parametrize("reduce_cell", [False, True])
@pytest.mark.parametrize("right_handed", [False, True])
def test_already_reduced_left_handed_cube_has_independent_options(reduce_cell, right_handed):
    atoms = structure(8 * IDENTITY[[1, 0, 2]])
    box, transform = import_basis(atoms, reduce_cell=reduce_cell, right_handed=right_handed)
    assert np.linalg.det(box) == pytest.approx(512 if right_handed else -512)
    assert round(np.linalg.det(transform)) == (-1 if right_handed else 1)
    np.testing.assert_array_equal(box @ box.T, 64 * IDENTITY)


def test_right_handed_option_alone_preserves_unreduced_positive_cell():
    cell = np.array([[3., 0., 0.], [9., 2., 1.], [0., 0., 4.]])
    box, transform = import_basis(structure(cell), right_handed=True)
    np.testing.assert_array_equal(box, cell)
    np.testing.assert_array_equal(transform, IDENTITY)


def test_handedness_is_independent_of_nonperiodic_vector_length():
    atoms = structure([[0., 2., 0.], [3., 0., 0.], [0., 0., 1e-16]], [True, True, False])
    box, transform = import_basis(atoms, right_handed=True)
    assert np.linalg.det(box) > 0
    assert round(np.linalg.det(transform)) == -1
    np.testing.assert_array_equal(box[2], atoms.cell[2])


def test_reduction_requires_independent_periodic_rows():
    atoms = structure([[1., 2., 3.], [0., 1., 0.], [2., 4., 6.]], [True, False, True])
    with pytest.raises(ValueError):
        State().from_atoms(atoms, reduce_cell=True)


@pytest.mark.parametrize("vacuum_slot", range(3))
@pytest.mark.parametrize("right_handed", [False, True])
def test_gauss_reduces_only_periodic_rows_of_tilted_slab(vacuum_slot, right_handed):
    pbc = np.arange(3) != vacuum_slot
    a, b = np.array([1., 1., .5]), np.array([-.75, .5, 2.])
    cell = np.empty((3, 3))
    cell[pbc] = [a + 2*b, a + 3*b]
    cell[vacuum_slot] = [.5, -2.5, 1.]
    if np.linalg.det(cell) > 0:
        cell[vacuum_slot] *= -1
    box, transform = import_basis(structure(cell, pbc), reduce_cell=True, right_handed=right_handed)
    np.testing.assert_array_equal(box[vacuum_slot], cell[vacuum_slot])
    np.testing.assert_array_equal(transform[vacuum_slot], IDENTITY[vacuum_slot])
    short, long = box[pbc]
    np.testing.assert_allclose([short @ short, long @ long, abs(short @ long)],
                               [a @ a, b @ b, abs(a @ b)])
    assert round(np.linalg.det(transform)) == (-1 if right_handed else 1)


@pytest.mark.parametrize("third", [[0, 0, 0], [2, 2, 0]])
def test_rank_two_slab_reduces_but_cannot_be_right_handed(third):
    atoms = structure([[1, 1, 0], third, [3, 3, 2]], [True, False, True])
    box, transform = import_basis(atoms, reduce_cell=True)
    np.testing.assert_array_equal(box[1], third)
    assert round(np.linalg.det(transform)) == 1
    np.testing.assert_allclose(box[[0, 2]] @ box[[0, 2]].T, np.diag([2., 4.]))
    with pytest.raises(ValueError):
        State().from_atoms(atoms, reduce_cell=True, right_handed=True)


@pytest.mark.parametrize("pbc", [(False, True, False), (False, False, False)])
def test_lower_dimensional_reduction_leaves_axes_even_for_a_left_handed_cell(pbc):
    atoms = structure([[2, 3, 1], [4, 1, 1], [1, 0, 3]], pbc)
    _, transform = import_basis(atoms, reduce_cell=True)
    np.testing.assert_array_equal(transform, IDENTITY)
    box, transform = import_basis(atoms, right_handed=True)
    assert np.linalg.det(box) > 0 and round(np.linalg.det(transform)) == -1
    if any(pbc):
        np.testing.assert_array_equal(box[~atoms.pbc], atoms.cell[~atoms.pbc])


@pytest.mark.parametrize("pbc", [(False, False, False), (False, True, False), (True, True, True)])
def test_right_handed_conversion_requires_full_rank_even_without_reduction(pbc):
    atoms = structure([[0, 0, 0], [0, 4, 1], [0, 0, 0]], pbc)
    with pytest.raises(ValueError):
        State().from_atoms(atoms, right_handed=True)


def free_motion(state):
    ensemble = Ensemble()
    ensemble.op_list = [(PositionOp(), 1.)]
    return Simulation(state, SimulationContext(), .001, [], ensemble)


def test_copy_checkpoint_and_fixed_box_run_preserve_current_unreduced_cell(tmp_path):
    cell = np.array([[0., 4., 0.], [4., 12., 0.], [0., 0., 4.]])
    state = State().from_atoms(structure(cell), reduce_cell=True, right_handed=True)
    assert np.linalg.det(cp.asnumpy(state.box)) > 0
    # A trajectory may later expose any equivalent basis. A second reduction or
    # handedness correction here would be visible, unlike reducing an ideal cube twice.
    state.box[:] = cp.asarray(cell)
    copy = state.copy()
    np.testing.assert_array_equal(cp.asnumpy(copy.box), cell)
    sim = free_motion(copy)
    sim.run(1)
    np.testing.assert_array_equal(cp.asnumpy(sim.state.box), cell)

    frame = tmp_path / "checkpoint.xyz"
    CheckpointWriter(frame, components=True).observe(sim)
    saved = read_component_checkpoint(str(frame) + ".components.json")
    restored = free_motion(State().from_atoms(read(frame)))
    restored.time = saved["clock"]["time"]
    restored.step_count = saved["clock"]["step"]
    restored.initialize()
    restore_component_state(restored, saved)
    np.testing.assert_array_equal(cp.asnumpy(restored.state.box), cell)
    restored.step()
    assert restored.step_count == 2
    np.testing.assert_array_equal(cp.asnumpy(restored.state.box), cell)
