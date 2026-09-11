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
        state.N,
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
        cuda_neighbor.CudaNeighborList(state.N, 8, 1.5).find_neighbor(state)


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

    cuda_neighbor.CudaNeighborList(state.N, 8, 1.5).find_neighbor(state)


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
    neighbors = cuda_neighbor.CudaNeighborList(state.N, 1, 1.1)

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
        state.N, 8, 1.1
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
        cuda_neighbor.CudaNeighborList(state.N, 8, 1.0)._validate_state(state)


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
        cuda_neighbor.CudaNeighborList(state.N, 8, 1.0)._validate_state(state)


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
        cuda_neighbor.CudaNeighborList(state.N, 8, 1.0)._validate_state(state)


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
    exact = cuda_neighbor.CudaNeighborList(state.N, 16, 3.0)
    cached = verlet_neighbor.VerletCudaNeighborList(
        state.N, 16, 3.0, skin=1.0
    )

    for displacement, expected_rebuilds in ((0.0, 1), (0.1, 1), (0.6, 2)):
        state.r[1, 0] += displacement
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
    exact = CudaNeighborList(state.N, 8, 2.0)
    cached = VerletCudaNeighborList(state.N, 8, 2.0, skin=0.6)
    for _ in range(12):
        state.r += cp.asarray(rng.normal(0, 0.07, (32, 3)))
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
    cached = VerletCudaNeighborList(state.N, 8, 2.0, skin=0.5, cell_policy="rebuild")
    for expected in range(1, 5):
        i, j, offset = cached.find_neighbor(state)
        assert i.shape == j.shape == (0,)
        assert offset.shape == (0, 3)
        assert cached.rebuild_count == expected
        if expected == 1:
            state.box[0, 0] += 0.1
        elif expected == 2:
            state.atomic_number[0] = 7
        else:
            state.pbc[0] = ~state.pbc[0]
