"""Capacity planning from ordinary shared neighbor views."""
import cupy as cp
import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.neighborlist import neighbor_list

from pydyn import State
from pydyn.neighbors import NeighborRequest, SharedNeighborList


def _reference(atoms, cutoff, half=False):
    i, j, shifts = neighbor_list("ijS", atoms, cutoff)
    edges = sorted((a, b, *s) for a, b, s in zip(i, j, shifts)
                   if not half or a < b or (a == b and tuple(s) > (0, 0, 0)))
    rows = np.bincount([a for a, *_ in edges], minlength=len(atoms))
    return edges, rows


def _check_edges(j, offsets, shifts, expected, counts):
    sizes = np.diff(cp.asnumpy(offsets))
    np.testing.assert_array_equal(sizes, counts)
    centers = np.repeat(np.arange(len(sizes)), sizes)
    actual = sorted((a, b, *s) for a, b, s in zip(centers, cp.asnumpy(j), cp.asnumpy(shifts)))
    assert actual == expected


@pytest.mark.parametrize("a", [4.0, 3.65])
def test_shared_demand_counts_every_row_and_image(a):
    atoms = bulk("Cu", "fcc", a=a, cubic=True)
    state = State().from_atoms(atoms)
    service = SharedNeighborList({"large": 4.3, "small": 3.1,
                                  "half": NeighborRequest(3.1, "half")},
                                 skin=0.4, initial_capacity=1)
    candidates, counts = _reference(atoms, 4.7)
    for name in ("large", "small", "half"):
        view = service.view(name)
        report = view.edge_demand(state)
        assert (report.n_owned, report.n_centers, report.n_slots) == (4, 4, 4)
        assert (report.candidate_edges, report.candidate_max_neighbors) == (len(candidates), counts.max())
        edges, rows = _reference(atoms, view.cutoff, name == "half")
        assert (report.n_edges, report.max_neighbors) == (len(edges), rows.max())
        j, offsets, _, _ = view.find_csr(state)
        _check_edges(j, offsets, view.last_image_shifts, edges, rows)
    j, offsets, shifts, _, _ = service.view("large").find_candidate_csr(state)
    _check_edges(j, offsets, shifts, candidates, counts)
    assert service.rebuild_count == 1


def test_overflow_without_rebuild_and_rebuild_without_overflow():
    atoms = Atoms("C3", positions=[[3, 3, 3], [4.45, 3, 3], [1.45, 3, 3]],
                  cell=[10, 10, 10], pbc=True)
    state = State().from_atoms(atoms)
    service = SharedNeighborList({"model": 1.5}, skin=0.4)
    view = service.view("model")
    initial = view.edge_demand(state)
    assert (initial.candidate_edges, initial.n_edges, initial.max_neighbors) == (4, 2, 1)

    # One more bond crosses the cutoff inside the retained skin.
    state.local.r[2, 0] += 0.1
    with pytest.raises(ValueError, match="model.*edges required 4, available 2"):
        view.edge_demand(state, edge_capacity=initial.n_edges)
    with pytest.raises(ValueError, match="model.*row required 2, available 1"):
        view.edge_demand(state, edge_capacity=4, row_capacity=1)
    peak = view.edge_demand(state, edge_capacity=4, row_capacity=2)
    assert (peak.n_edges, peak.max_neighbors) == (4, 2)
    assert service.rebuild_count == 1

    # Both bonds leave the cutoff. The original estimate still owns its counts.
    state.local.r[1, 0] += 0.6
    state.local.r[2, 0] -= 0.6
    empty = view.edge_demand(state, edge_capacity=0, row_capacity=0)
    assert service.rebuild_count == 2
    assert (empty.candidate_edges, empty.candidate_max_neighbors) == (0, 0)
    assert (empty.n_edges, empty.max_neighbors) == (0, 0)
    assert (initial.n_edges, initial.max_neighbors) == (2, 1)


@pytest.mark.parametrize("bad", [True, -1, 1.5])
def test_invalid_reserve_does_not_start_search(bad):
    state = State().from_atoms(bulk("Cu"))
    service = SharedNeighborList({"model": 3.0})
    with pytest.raises(ValueError, match="row_capacity"):
        service.view("model").edge_demand(state, row_capacity=bad)
    assert service.rebuild_count == 0


def test_measure_thermal_frames_against_ase():
    """Replay a warm trajectory before choosing a model graph size."""
    from ase import units
    from ase.calculators.emt import EMT
    from ase.md.verlet import VelocityVerlet

    atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    atoms.calc = EMT()
    rng = np.random.default_rng(42)
    atoms.set_velocities(rng.normal(size=(len(atoms), 3))
                         * np.sqrt(units.kB * 600 / atoms.get_masses()[:, None]))
    trajectory = VelocityVerlet(atoms, timestep=2 * units.fs)
    view = SharedNeighborList({"readout": 3.6, "other": 4.0}, skin=0.3).view("readout")
    totals = []
    for step in range(6):
        if step:
            trajectory.run(1)
        state = State().from_atoms(atoms)
        demand = view.edge_demand(state)
        edges, counts = _reference(atoms, view.cutoff)
        j, offsets, _, _ = view.find_csr(state)
        _check_edges(j, offsets, view.last_image_shifts, edges, counts)
        assert (demand.n_edges, demand.max_neighbors) == (len(edges), counts.max())
        totals.append(demand.n_edges)
    assert max(totals) > totals[0]
