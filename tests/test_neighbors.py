"""Neighbor-list regression tests."""

import pytest
import numpy as np

cp = pytest.importorskip("cupy")

from ase import Atoms

from pydyn.state import State


def _require_cuda_device():
    try:
        if cp.cuda.runtime.getDeviceCount() <= 0:
            pytest.skip("CUDA device is not available")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA device is not available: {exc}")


def test_cuda_neighbor_searches_adjacent_nonperiodic_cells():
    """Nonperiodic directions still need adjacent-cell neighbor search."""
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")

    atoms = Atoms(
        symbols=["C", "C"],
        positions=[
            [5.0, 5.0, 2.99],
            [5.0, 5.0, 3.01],
        ],
        cell=[10.0, 10.0, 10.0],
        pbc=[True, True, False],
    )
    state = State().from_atoms(atoms)

    idx_i, idx_j, _ = cuda_neighbor.CudaNeighborList(
        state.local.n_owned,
        10,
        3.0,
    ).find_neighbor(state)
    cp.cuda.Stream.null.synchronize()

    pairs = set(zip(cp.asnumpy(idx_i).tolist(), cp.asnumpy(idx_j).tolist()))
    assert pairs == {(0, 1), (1, 0)}


@pytest.mark.parametrize(
    "args",
    [(0, 8, 1.0), (2, 0, 1.0), (2, 8, 0.0), (2, 8, float("nan"))],
)
def test_cuda_neighbor_rejects_invalid_constructor_values(args):
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")

    with pytest.raises(ValueError):
        cuda_neighbor.CudaNeighborList(*args)


def test_cuda_neighbor_rejects_small_periodic_cell():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "CC",
            positions=[[0.1, 1.0, 1.0], [1.4, 1.0, 1.0]],
            cell=[2.5, 10.0, 10.0],
            pbc=[True, False, False],
        )
    )

    with pytest.raises(ValueError, match="SmallCellNeighborList"):
        cuda_neighbor.CudaNeighborList(state.local.n_owned, 8, 1.5).find_neighbor(state)


def test_cuda_neighbor_allows_short_nonperiodic_cell():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "CC",
            positions=[[0.1, 1.0, 1.0], [1.4, 1.0, 1.0]],
            cell=[2.5, 10.0, 10.0],
            pbc=[False, True, True],
        )
    )

    cuda_neighbor.CudaNeighborList(state.local.n_owned, 8, 1.5).find_neighbor(state)


def test_cuda_neighbor_rejects_state_size_mismatch():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "CCC",
            positions=[[0, 0, 0], [1, 0, 0], [2, 0, 0]],
            cell=[10, 10, 10],
            pbc=True,
        )
    )

    with pytest.raises(ValueError, match="atom count"):
        cuda_neighbor.CudaNeighborList(2, 8, 1.5).find_neighbor(state)


def test_cuda_neighbor_grows_capacity_instead_of_truncating():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "CCC",
            positions=[[2, 2, 2], [2.5, 2, 2], [1.5, 2, 2]],
            cell=[10, 10, 10],
            pbc=True,
        )
    )
    neighbors = cuda_neighbor.CudaNeighborList(state.local.n_owned, 1, 1.1)

    idx_i, idx_j, _ = neighbors.find_neighbor(state)

    pairs = set(zip(cp.asnumpy(idx_i).tolist(), cp.asnumpy(idx_j).tolist()))
    assert pairs == {
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 2),
        (2, 0),
        (2, 1),
    }
    assert neighbors.capacity >= 2


def test_cuda_neighbor_two_periodic_bins_do_not_duplicate_pairs():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "CC",
            positions=[[0.2, 2, 2], [1.2, 2, 2]],
            cell=[2.5, 10, 10],
            pbc=[True, False, False],
        )
    )

    idx_i, idx_j, _ = cuda_neighbor.CudaNeighborList(
        state.local.n_owned, 8, 1.1
    ).find_neighbor(state)

    pairs = list(zip(cp.asnumpy(idx_i).tolist(), cp.asnumpy(idx_j).tolist()))
    assert sorted(pairs) == [(0, 1), (1, 0)]


def test_cuda_neighbor_capacity_is_read_only():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    neighbors = cuda_neighbor.CudaNeighborList(2, 8, 1.0)

    with pytest.raises(AttributeError):
        neighbors.capacity = 16


def test_cuda_neighbor_rejects_left_handed_cell():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "C",
            positions=[[1, 1, 1]],
            cell=[[-10, 0, 0], [0, 10, 0], [0, 0, 10]],
            pbc=True,
        )
    )

    with pytest.raises(ValueError, match="right-handed"):
        cuda_neighbor.CudaNeighborList(state.local.n_owned, 8, 1.0)._validate_state(state)


def test_cuda_neighbor_rejects_cell_that_collapses_in_float32():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "C",
            positions=[[0, 0, 0]],
            cell=[
                [1.0e8, 1.0e8, 0],
                [1.0e8, 1.0e8 + 3.0, 0],
                [0, 0, 10],
            ],
            pbc=True,
        )
    )

    with pytest.raises(ValueError, match="float32"):
        cuda_neighbor.CudaNeighborList(state.local.n_owned, 8, 1.0)._validate_state(state)


def test_cuda_neighbor_rejects_float32_determinant_cancellation():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "C",
            positions=[[0, 0, 0]],
            cell=[
                [1.0e8, 1.0e8, 0],
                [1.0e8, 1.0e8 + 8.0, 0],
                [0, 0, 10],
            ],
            pbc=True,
        )
    )

    with pytest.raises(ValueError, match="float32"):
        cuda_neighbor.CudaNeighborList(state.local.n_owned, 8, 1.0)._validate_state(state)


def _edge_set(indices_i, indices_j, offsets):
    return {
        (int(i), int(j), *(round(float(value), 7) for value in offset))
        for i, j, offset in zip(
            cp.asnumpy(indices_i),
            cp.asnumpy(indices_j),
            cp.asnumpy(offsets),
        )
    }


def test_verlet_cuda_neighbor_reuses_candidates_but_keeps_exact_cutoff():
    _require_cuda_device()
    cuda_neighbor = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    verlet_neighbor = pytest.importorskip("pydyn.neighbors.verlet_cuda_neighbor")
    state = State().from_atoms(
        Atoms(
            "CCC",
            positions=[[1.0, 1.0, 1.0], [2.5, 1.0, 1.0], [5.8, 1.0, 1.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=True,
        )
    )
    exact = cuda_neighbor.CudaNeighborList(state.local.n_owned, 16, 3.0)
    cached = verlet_neighbor.VerletCudaNeighborList(
        state.local.n_owned, 16, 3.0, skin=1.0
    )

    for displacement, expected_rebuilds in ((0.0, 1), (0.1, 1), (0.6, 2)):
        state.local.r[1, 0] += displacement
        direct_edges = exact.find_neighbor(state)
        cached_edges = cached.find_neighbor(state)
        assert _edge_set(*cached_edges) == _edge_set(*direct_edges)
        assert cached.rebuild_count == expected_rebuilds

    assert cached.reuse_count == 1


@pytest.mark.parametrize("pbc", [False, True, [True, False, True]])
def test_verlet_exact_pairs_on_random_moving_frames(pbc):
    """Filtering must preserve directed edges and offsets during reuse/rebuild."""
    _require_cuda_device()
    from pydyn.neighbors.cuda_neighbor import CudaNeighborList
    from pydyn.neighbors.verlet_cuda_neighbor import VerletCudaNeighborList

    rng = np.random.default_rng(20260908)
    state = State().from_atoms(Atoms(
        "C32", positions=rng.uniform(0, 10, (32, 3)), cell=[12, 13, 14], pbc=pbc,
    ))
    exact = CudaNeighborList(state.local.n_owned, 8, 2.0)
    cached = VerletCudaNeighborList(state.local.n_owned, 8, 2.0, skin=0.6)
    for _ in range(12):
        state.local.r += cp.asarray(rng.normal(0, 0.07, (32, 3)))
        found = cached.find_neighbor(state)
        expected = exact.find_neighbor(state)
        actual_pairs = list(zip(cp.asnumpy(found[0]), cp.asnumpy(found[1])))
        expected_pairs = list(zip(cp.asnumpy(expected[0]), cp.asnumpy(expected[1])))
        assert len(actual_pairs) == len(set(actual_pairs))
        assert set(actual_pairs) == set(expected_pairs)
        actual_offsets = dict(zip(actual_pairs, cp.asnumpy(found[2])))
        expected_offsets = dict(zip(expected_pairs, cp.asnumpy(expected[2])))
        # The backend reconstructs shifts from FP32 displacements. Those
        # roundoff remnants change on rebuild; compare image offsets with a
        # cell-scale FP32 tolerance, while requiring identical directed pairs.
        for pair in actual_pairs:
            np.testing.assert_allclose(actual_offsets[pair], expected_offsets[pair], rtol=0, atol=2e-6)
    assert cached.rebuild_count > 1
    assert cached.reuse_count > 0


def test_verlet_empty_edges_and_static_changes():
    _require_cuda_device()
    from pydyn.neighbors.verlet_cuda_neighbor import VerletCudaNeighborList

    state = State().from_atoms(Atoms("CC", positions=[[1, 1, 1], [6, 6, 6]], cell=[20, 20, 20], pbc=True))
    cached = VerletCudaNeighborList(state.local.n_owned, 8, 2.0, skin=0.5, cell_policy="rebuild")
    for expected in range(1, 5):
        i, j, offset = cached.find_neighbor(state)
        assert i.shape == j.shape == (0,)
        assert offset.shape == (0, 3)
        assert cached.rebuild_count == expected
        if expected == 1:
            state.box[0, 0] += 0.1
        elif expected == 2:
            state.local.atomic_number[0] = 7
        else:
            state.pbc[0] = ~state.pbc[0]


@pytest.mark.parametrize("cell", ["ase-empty", "missing", "singular"])
def test_small_cell_nonperiodic_pairs_are_cartesian(cell):
    from pydyn.neighbors import SmallCellNeighborList

    atoms = Atoms("H3", positions=[[0, 0, 0], [0.74, 0, 0], [-0.74, 0, 0]])
    if cell == "singular":
        atoms.set_cell([0.74, 0.0, 4.0])
    state = State().from_atoms(atoms)
    if cell == "missing":
        state.box = None

    i, j, offsets = SmallCellNeighborList(1.0).find_neighbor(state)

    cp.testing.assert_array_equal(i, [0, 0, 1, 2])
    cp.testing.assert_array_equal(j, [1, 2, 0, 0])
    cp.testing.assert_array_equal(offsets, cp.zeros((4, 3)))
    assert i.dtype == j.dtype == cp.int32
    assert offsets.dtype == cp.float64


def test_small_cell_mixed_boundaries_only_replicate_periodic_axes():
    from pydyn.neighbors import SmallCellNeighborList

    state = State().from_atoms(
        Atoms("H2", positions=[[0.1, 0, 0], [2.9, 0, 0]],
              cell=[3, 0.25, 0.25], pbc=[True, False, False])
    )
    i, j, offsets = SmallCellNeighborList(1.0).find_neighbor(state)

    cp.testing.assert_array_equal(i, [0, 1])
    cp.testing.assert_array_equal(j, [1, 0])
    cp.testing.assert_array_equal(offsets, [[-3, 0, 0], [3, 0, 0]])


def test_small_cell_periodic_box_must_be_nonsingular():
    from pydyn.neighbors import SmallCellNeighborList

    state = State().from_atoms(
        Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], pbc=True)
    )
    with pytest.raises(ValueError, match="nonsingular"):
        SmallCellNeighborList(1.0).find_neighbor(state)


def test_small_cell_neighbor_wraps_unwrapped_positions():
    """Unwrapped atoms must yield identical neighbor displacements without mutating state.local.r."""
    _require_cuda_device()
    from pydyn.neighbors.small_cell_neighbor import SmallCellNeighborList

    cell = np.array([[3.0, 0.0, 0.0], [0.8, 3.0, 0.0], [0.0, 0.0, 3.2]])
    base_pos = np.array([[0.2, 0.3, 0.4], [2.4, 2.7, 1.1]])
    state_ref = State().from_atoms(
        Atoms("CC", positions=base_pos, cell=cell, pbc=[True, True, False])
    )
    nb = SmallCellNeighborList(cutoff=2.2)
    i_ref, j_ref, off_ref = nb.find_neighbor(state_ref)
    dr_ref = cp.asnumpy(state_ref.local.r[j_ref] - state_ref.local.r[i_ref] + off_ref)
    edges_ref = sorted(
        (int(ii), int(jj), tuple(np.round(vec, 10)))
        for ii, jj, vec in zip(cp.asnumpy(i_ref), cp.asnumpy(j_ref), dr_ref)
    )
    shifts = np.array([3 * cell[0] - 2 * cell[1], -4 * cell[0] + 5 * cell[1]])
    unwrapped_pos = base_pos + shifts
    state_unwrapped = State().from_atoms(
        Atoms("CC", positions=unwrapped_pos, cell=cell, pbc=[True, True, False])
    )
    before_r = state_unwrapped.local.r.copy()
    i_got, j_got, off_got = nb.find_neighbor(state_unwrapped)
    cp.testing.assert_array_equal(state_unwrapped.local.r, before_r)
    dr_got = cp.asnumpy(state_unwrapped.local.r[j_got] - state_unwrapped.local.r[i_got] + off_got)
    edges_got = sorted(
        (int(ii), int(jj), tuple(np.round(vec, 10)))
        for ii, jj, vec in zip(cp.asnumpy(i_got), cp.asnumpy(j_got), dr_got)
    )
    assert edges_got == edges_ref

    # Self-images across periodic boundaries when cell < cutoff
    nb_self = SmallCellNeighborList(cutoff=3.5)
    si_ref, sj_ref, soff_ref = nb_self.find_neighbor(state_ref)
    si_got, sj_got, soff_got = nb_self.find_neighbor(state_unwrapped)
    self_ref = sorted(
        tuple(np.round(vec, 10))
        for ii, jj, vec in zip(
            cp.asnumpy(si_ref),
            cp.asnumpy(sj_ref),
            cp.asnumpy(state_ref.local.r[sj_ref] - state_ref.local.r[si_ref] + soff_ref),
        )
        if ii == jj
    )
    self_got = sorted(
        tuple(np.round(vec, 10))
        for ii, jj, vec in zip(
            cp.asnumpy(si_got),
            cp.asnumpy(sj_got),
            cp.asnumpy(state_unwrapped.local.r[sj_got] - state_unwrapped.local.r[si_got] + soff_got),
        )
        if ii == jj
    )
    assert len(self_ref) > 0
    assert self_got == self_ref
