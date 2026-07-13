"""Neighbor-list regression tests."""

import pytest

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
