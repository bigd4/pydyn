"""Array-native cell basis conversion, including NumPy-only callers."""

import numpy as np
import pytest

from pydyn import transform_cell_basis


SLAB = np.array([[4., 0., 2.], [-6., -2., 12.], [7., 3., 4.]])
PBC = [True, False, True]


def test_default_returns_an_independent_cell_and_integer_identity():
    backing = np.arange(18, dtype=np.float32).reshape(3, 6)
    box = backing[:, ::2]
    saved = box.copy()
    new_box, u = transform_cell_basis(box, PBC)
    assert isinstance(new_box, np.ndarray) and new_box.dtype == np.float64
    assert isinstance(u, np.ndarray) and u.dtype == np.int64
    np.testing.assert_array_equal(new_box, saved)
    np.testing.assert_array_equal(u, np.eye(3, dtype=int))
    new_box[:] = 0
    np.testing.assert_array_equal(box, saved)


@pytest.mark.parametrize("periodic", [False, True])
def test_scalar_pbc_broadcasts_to_all_three_vectors(periodic):
    box = np.array([[2, 0, 0], [4, 3, 0], [1, -2, 4]])
    new_box, u = transform_cell_basis(box, np.bool_(periodic), reduce_cell=True)
    from_mask, mask_u = transform_cell_basis(box, [periodic] * 3, reduce_cell=True)
    np.testing.assert_array_equal(new_box, from_mask)
    np.testing.assert_array_equal(u, mask_u)
    assert np.array_equal(u, np.eye(3)) == (not periodic)
    np.testing.assert_array_equal(new_box, u @ box)


@pytest.mark.parametrize("box,pbc,error", [
    (np.ones(3), PBC, ValueError),
    (SLAB, [True, False], ValueError),
    (SLAB, np.ones((3, 1), dtype=bool), ValueError),
    (SLAB, [1, 2, 0], ValueError),
    (SLAB, [1., 0., 1.], TypeError),
    (SLAB.astype(complex) + 1j, PBC, TypeError),
    (SLAB.astype(str), PBC, TypeError),
])
def test_invalid_array_inputs_are_rejected(box, pbc, error):
    with pytest.raises(error):
        transform_cell_basis(box, pbc, reduce_cell=True)


@pytest.fixture
def cp():
    cupy = pytest.importorskip("cupy")
    if not cupy.is_available():
        pytest.skip("requires a CUDA device")
    return cupy


def test_mixed_pbc_backends_do_not_choose_the_output_backend(cp):
    flags = np.array([1, 0, 1], dtype=int)
    host_box, host_u = transform_cell_basis(SLAB, cp.asarray(flags), reduce_cell=True)
    gpu_box, gpu_u = transform_cell_basis(cp.asarray(SLAB), flags, reduce_cell=True)
    assert isinstance(host_box, np.ndarray) and isinstance(host_u, np.ndarray)
    assert isinstance(gpu_box, cp.ndarray) and isinstance(gpu_u, cp.ndarray)
    np.testing.assert_array_equal(host_box, gpu_box.get())
    np.testing.assert_array_equal(host_u, gpu_u.get())


def test_numpy_and_cupy_match_ase_when_building_a_state(cp):
    from ase import Atoms, units
    from pydyn import State

    atoms = Atoms("Si", cell=SLAB, pbc=PBC, positions=[[10., -2., 3.]],
                  momenta=[[1., 2., 3.]])
    options = dict(reduce_cell=True, right_handed=True)
    host_box, host_u = transform_cell_basis(atoms.cell.array, PBC, **options)
    expected, expected_u = State().from_atoms(atoms, return_transform=True, **options)
    # Finish the ASE reference on its producing stream before comparing on another.
    cp.cuda.get_current_stream().synchronize()

    with cp.cuda.Stream(non_blocking=True):
        source_box = cp.asarray(-SLAB)
        cp.negative(source_box, out=source_box)
        pbc = cp.asarray(PBC)
        box, u = transform_cell_basis(source_box, pbc, **options)
        assert isinstance(box, cp.ndarray) and isinstance(u, cp.ndarray)
        assert box.device.id == u.device.id == source_box.device.id
        assert box.dtype == cp.float64 and u.dtype == cp.int64
        momenta = cp.asarray(atoms.get_momenta() * (1000.0 * units.fs))
        state = State(r=cp.asarray(atoms.positions), p=momenta,
                      m=cp.asarray(atoms.get_masses()), box=box, pbc=pbc,
                      atomic_number=cp.asarray(atoms.numbers))
        np.testing.assert_array_equal(host_u, expected_u)
        cp.testing.assert_array_equal(u, cp.asarray(host_u))
        cp.testing.assert_allclose(state.box, u @ source_box)
        np.testing.assert_array_equal(host_box, box.get())
        cp.testing.assert_array_equal(state.box, expected.box)
        cp.testing.assert_array_equal(state.local.r, expected.local.r)
        cp.testing.assert_array_equal(state.local.p, expected.local.p)
        box[:] = 0
        cp.testing.assert_array_equal(source_box, cp.asarray(SLAB))


def test_outputs_follow_box_when_another_cuda_device_is_current(cp):
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("requires two CUDA devices")
    with cp.cuda.Device(0):
        source = cp.asarray(SLAB)
    with cp.cuda.Device(1):
        box, u = transform_cell_basis(source, PBC, right_handed=True)
        assert cp.cuda.Device().id == 1
        assert box.device.id == u.device.id == 0
    with cp.cuda.Device(0):
        cp.testing.assert_array_equal(box, u @ source)
