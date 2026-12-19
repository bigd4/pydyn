"""HotPP bead graphs with real CUDA TorchScript, run outside the shared Torch mock."""

from typing import Dict, List

import cupy as cp
import numpy as np
import pytest
import torch

from pydyn.dynamics.pimd.beadforce import BeadForceEvaluator, BeadView
from pydyn.forces import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SharedNeighborList, SmallCellNeighborList, VerletCudaNeighborList
from pydyn.state import RingPolymerExtension, State

PROPS = (POTENTIAL_ENERGY, FORCES, VIRIAL)


class PairPotential(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cutoff", torch.tensor(2.3))

    def forward(self, inputs: Dict[str, torch.Tensor], properties: List[str],
                create_graph: bool = False) -> Dict[str, torch.Tensor]:
        r, i, j = inputs["coordinate"], inputs["idx_i"].long(), inputs["idx_j"].long()
        b = inputs["batch"][i]
        count = inputs["n_atoms"].numel()
        d = r[j] - r[i] + inputs["offset"]
        weight = 0.01 * (inputs["atomic_number"][i] + inputs["atomic_number"][j]).to(r)
        drive = weight[:, None] * d
        energy = r.new_zeros(count).index_add(0, b, (d * drive).sum(1) / 2)
        forces = torch.zeros_like(r).index_add(0, i, drive).index_add(0, j, -drive)
        virial = r.new_zeros((count, 3, 3)).index_add(0, b, -d[:, :, None] * drive[:, None, :])
        # Read independent frame metadata even when a graph has no edges.
        energy = energy + .001 * (inputs["volume"] + inputs["cell"][:, 0, 0] + inputs["scaling"][:, 2, 2])
        result: Dict[str, torch.Tensor] = {}
        if "energy" in properties:
            result["energy_p"] = energy
        if "forces" in properties:
            result["forces_p"] = forces
        if "virial" in properties:
            result["virial_p"] = virial
        return result


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    if not torch.cuda.is_available() or cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("requires real CUDA Torch and CuPy")
    path = tmp_path_factory.mktemp("hotpp_beads") / "ase-model.pt"
    torch.jit.save(torch.jit.script(PairPotential().eval()), str(path))
    return str(path)


def ring(p=5):
    coords = cp.asarray(np.random.default_rng(18).normal(0, .25, (p, 2, 3)))
    ring_polymer = RingPolymerExtension(coords, cp.zeros_like(coords), P=p, T_ref=300.)
    return State(r=coords.mean(0), p=cp.zeros((2, 3)), m=cp.ones(2),
                 box=cp.asarray([[1.7, 0., 0.], [.6, 2.0, 0.], [.1, .3, 2.6]]),
                 pbc=cp.asarray([True, False, True]), atomic_number=cp.asarray([1, 2]),
                 extensions=[ring_polymer])


def make(path, size=1, neighbor=None, **options):
    model = MiaoForceModel(SmallCellNeighborList(2.3) if neighbor is None else neighbor,
                           path, bead_batch_size=size, **options)
    evaluator = BeadForceEvaluator(ForceEvaluator.from_model(model), PROPS)
    return model, evaluator


def count_calls(model, monkeypatch):
    original = model.run_model
    calls = []
    def counted(data, properties):
        calls.append((data["n_atoms"].numel(), tuple(properties)))
        return original(data, properties)
    monkeypatch.setattr(model, "run_model", counted)
    return calls


def compare(actual, expected):
    assert actual.available == expected.available
    for prop in expected.available:
        cp.testing.assert_allclose(actual.require(prop), expected.require(prop), rtol=2e-6, atol=2e-6)


def periodic_pair():
    state = ring(2)
    state.box = cp.diag(cp.asarray([4., 10., 10.]))
    state.pbc = cp.asarray([True, False, False])
    coords = state.ring_polymer.bead_r
    coords[:] = 0.
    coords[:, 1, 0] = cp.asarray([1.9, 1.5])
    state.local.r = coords.mean(axis=0)
    return state


def test_legacy_minimum_image_cell_checked_before_thermostat(model_file):
    from pydyn import SimulationContext
    from pydyn.dynamics import NVTBerendsen, Simulation

    cuda = pytest.importorskip("pydyn.neighbors.cuda_neighbor")
    for height, neighbors in ((6., cuda.CudaNeighborList(2, 16, 2.3)),
                              (4., SmallCellNeighborList(2.3)),
                              (4., cuda.CudaNeighborList(2, 16, 2.3))):
        state = State(r=cp.asarray([[0., 0., 0.], [1.9, 0., 0.]]),
                      p=cp.asarray([[10., 1., 2.], [-10., -1., -2.]]), m=cp.ones(2),
                      box=cp.diag(cp.asarray([height, 10., 10.])), pbc=cp.ones(3, dtype=bool),
                      atomic_number=cp.asarray([1, 2]))
        model = MiaoForceModel(neighbors, model_file)
        sim = Simulation(state, SimulationContext(target_temp=300., constraints=[]),
                         .0001, [], NVTBerendsen(.1, ForceEvaluator.from_model(model)))
        if height == 4. and isinstance(neighbors, cuda.CudaNeighborList):
            r, p = state.local.r.copy(), state.local.p.copy()
            with pytest.raises(ValueError, match="periodic cell height"):
                sim.run(1)
            assert sim.step_count == sim.time == 0
            cp.testing.assert_array_equal(state.local.r, r)
            cp.testing.assert_array_equal(state.local.p, p)
        else:
            sim.run(1)
            assert sim.step_count == 1


def test_short_hotpp_view_fails_before_search_or_forward(model_file, monkeypatch):
    # The master and even the short radius plus skin cover the 2.1 A image.
    # The selected view itself would omit it.
    service = SharedNeighborList({"short": 2., "wide": 3.}, skin=.4)
    model, evaluator = make(model_file, 2, neighbor=service.view("short"))
    calls = count_calls(model, monkeypatch)
    state = periodic_pair()
    views = [BeadView(state, b) for b in range(2)]
    with pytest.raises(ValueError, match="cutoff"):
        model.compute(views[0], None, properties=PROPS)
    with pytest.raises(ValueError, match="cutoff"):
        model.compute_batch(views, None, properties=PROPS)
    with pytest.raises(ValueError, match="cutoff"):
        evaluator.evaluate(state)
    assert service.geometry_count == 0 and calls == []


@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.parametrize("source", ["matching", "wide", "verlet", "small-cell"])
def test_hotpp_physical_images_before_edge_budget(model_file, monkeypatch, size, source):
    model = MiaoForceModel(None, model_file, bead_batch_size=size,
                           bead_batch_max_edges=6 if size == 2 else None)
    if source in ("matching", "wide"):
        service = SharedNeighborList({"matching": model.neighbor_request(), "wide": 3.})
        model.neighbor_list = service.view(source)
    elif source == "verlet":
        model.neighbor_list = VerletCudaNeighborList(2, 16, 3., skin=.4)
    else:
        model.neighbor_list = SmallCellNeighborList(3.)
    evaluator = BeadForceEvaluator(ForceEvaluator.from_model(model), PROPS)
    forward = model.run_model
    edges = []

    def count_edges(data, properties):
        edges.append(data["idx_i"].numel())
        return forward(data, properties)

    monkeypatch.setattr(model, "run_model", count_edges)
    packet = evaluator.evaluate(periodic_pair())
    # The 4 A period gives displacements (1.9, -2.1) and (1.5, -2.5).
    # Only -2.5 lies outside the model radius. Each image contributes both
    # directions with weight 0.03. The cell term is .001 * (400 + 4 + 1).
    assert edges == ([4, 2] if size == 1 else [6])
    squared = np.array([1.9**2 + 2.1**2, 1.5**2])
    forces = np.zeros((2, 2, 3))
    forces[:, 0, 0] = .06 * np.array([1.9 - 2.1, 1.5])
    forces[:, 1, 0] = -forces[:, 0, 0]
    virials = np.zeros((2, 3, 3))
    virials[:, 0, 0] = -.06 * squared
    for prop, expected in zip(PROPS, (.03 * squared + .405, forces, virials)):
        np.testing.assert_allclose(cp.asnumpy(packet.require(prop)), expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("props", [PROPS, (FORCES,), (POTENTIAL_ENERGY,), (VIRIAL,)])
def test_skew_partial_pbc_shapes_subsets_and_tail(model_file, monkeypatch, props):
    state = ring()
    model, batch = make(model_file, 3)
    _, serial = make(model_file)
    calls = count_calls(model, monkeypatch)
    packet = batch.evaluate(state, properties=props)
    compare(packet, serial.evaluate(state, properties=props))
    assert [n for n, _ in calls] == [3, 2]
    assert all(request == tuple(model.map_properties(list(props))) for _, request in calls)
    assert batch.evaluate(state, properties=props) is packet
    assert not batch.evaluate(state, properties=()).available
    assert len(calls) == 2


def test_eight_bead_permutation_only_reorders_outputs(model_file):
    state = ring(8)
    _, batch = make(model_file, 3)
    _, serial = make(model_file)
    packet = batch.evaluate(state)
    compare(packet, serial.evaluate(state))
    order = cp.array([7, 0, 4, 1, 3, 6, 2, 5])
    coords = state.ring_polymer.bead_r
    coords[...] = coords[order]
    shuffled = batch.evaluate(state)
    for prop in PROPS:
        cp.testing.assert_allclose(shuffled.require(prop), packet.require(prop)[order], rtol=2e-6, atol=2e-6)


def borrowed_ring(p=5):
    """Realize the borrowed provider's 2, 4, 2, 0, 4 directed edge counts."""
    state = ring(p)
    state.box = cp.diag(cp.asarray([4., 10., 10.]))
    state.pbc = cp.asarray([True, False, False])
    coords = state.ring_polymer.bead_r
    coords[:] = 0.
    coords[:, 1, 0] = cp.asarray([1.2, 1.9, 1.5, 0., 1.8][:p])
    if p > 3:
        coords[3, 1, 1] = 3.
    state.local.r = coords.mean(axis=0)
    return state


class BorrowedEdges:
    """Return changing views into the same buffers, including two images of each pair."""
    list_type = "full"
    cutoff = 2.3

    def __init__(self):
        self.i = cp.empty(4, dtype=cp.int32)
        self.j = cp.empty_like(self.i)
        self.offset = cp.empty((4, 3), dtype=cp.float32)

    def find_neighbor(self, state):
        bead = state.bead_index
        count = (2, 4, 2, 0, 4)[bead]
        self.i[:] = cp.asarray([0, 1, 0, 1] if bead % 2 else [1, 0, 1, 0])
        self.j[:] = 1 - self.i
        self.offset.fill(0)
        self.offset[2:, 0] = cp.asarray([-4., 4.] if bead % 2 else [4., -4.])
        return self.i[:count], self.j[:count], self.offset[:count]


def test_edge_budget_empty_graph_borrowed_storage_and_two_streams(model_file, monkeypatch):
    torch_stream = torch.cuda.Stream()
    cupy_stream = cp.cuda.Stream(non_blocking=True)
    state = borrowed_ring()
    _, serial = make(model_file, neighbor=BorrowedEdges())
    expected = serial.evaluate(state)
    model, batch = make(model_file, 3, neighbor=BorrowedEdges(), bead_batch_max_edges=6)
    cupy_stream.wait_event(cp.cuda.get_current_stream().record())
    torch_stream.wait_stream(torch.cuda.current_stream())
    with cupy_stream:
        with torch.cuda.stream(torch_stream):
            calls = count_calls(model, monkeypatch)
            with torch.inference_mode():
                actual = batch.evaluate(state)
            assert torch.cuda.current_stream() == torch_stream
        compare(actual, expected)
        assert [n for n, _ in calls] == [2, 3]
        assert float(cp.max(cp.abs(actual.forces[3]))) == 0.0
        saved = actual.forces.copy()
        state.ring_polymer.bead_r[1, 1] += .2
        assert batch.evaluate(state) is not actual
        cp.testing.assert_array_equal(actual.forces, saved)


def test_cutoff_crossing_preserves_bead_isolation(model_file):
    state = ring(3)
    state.box = cp.eye(3) * 12.
    coords = state.ring_polymer.bead_r
    coords[:] = 0.
    coords[:, 1, 0] = cp.array([2.28, 2.29, 2.32])
    neighbor = VerletCudaNeighborList(2, 16, 2.3, skin=.4)
    _, batch = make(model_file, 2, neighbor=neighbor)
    _, serial = make(model_file, neighbor=SmallCellNeighborList(2.3))
    before = batch.evaluate(state)
    compare(before, serial.evaluate(state))
    assert float(cp.linalg.norm(before.forces[1])) > 0
    coords[1, 1, 0] = 2.31
    after = batch.evaluate(state)
    compare(after, serial.evaluate(state))
    cp.testing.assert_array_equal(after.forces[1], 0.)
    cp.testing.assert_array_equal(after.forces[[0, 2]], before.forces[[0, 2]])
    assert neighbor.rebuild_count == 1


@pytest.mark.parametrize(("batch_size", "forward_sizes"), [(1, [1, 1]), (2, [2])])
@pytest.mark.parametrize(("distances", "builds"), [
    pytest.param((2.60, 2.20), 2, id="outside-candidate-list"),
    pytest.param((2.32, 2.28), 1, id="within-half-skin"),
])
def test_unchecked_verlet_schedule_checks_each_bead(model_file, monkeypatch, batch_size,
                                                   forward_sizes, distances, builds):
    state = ring(2)
    state.box = cp.eye(3) * 12.0
    coords = state.ring_polymer.bead_r
    coords[:] = 0.0
    # Both rings cross the physical cutoff. Only the large jump needs a rebuild.
    coords[:, 1, 0] = cp.array(distances)
    state.local.r = coords.mean(axis=0)
    neighbor = VerletCudaNeighborList(2, 16, 2.3, skin=0.1, every=10, safety_check=False)
    model, evaluator = make(model_file, batch_size, neighbor=neighbor)
    calls = count_calls(model, monkeypatch)
    _, reference = make(model_file, neighbor=SmallCellNeighborList(2.3))

    expected = reference.evaluate(state)
    cp.testing.assert_array_equal(expected.forces[0], 0.0)
    assert float(expected.forces[1, 1, 0]) == pytest.approx(-0.06 * distances[1])
    actual = evaluator.evaluate(state)
    assert [size for size, _ in calls] == forward_sizes
    compare(actual, expected)
    assert neighbor.rebuild_count == builds
    assert neighbor.reuse_count == 2 - builds


def test_direct_hotpp_batch_uses_geometry_and_restores_singleton_schedule(model_file):
    state = ring(2)
    coords = state.ring_polymer.bead_r
    coords[1] = coords[0] + 0.01
    views = [BeadView(state, index) for index in range(2)]
    neighbor = VerletCudaNeighborList(2, 16, 2.3, skin=0.1, every=1, check=False)
    model, _ = make(model_file, 2, neighbor=neighbor)

    model.compute_batch(views, None, properties=PROPS)
    assert neighbor.rebuild_count == 1 and neighbor.reuse_count == 1
    model.compute_batch(views[:1], None, properties=PROPS)
    assert neighbor.rebuild_count == 2 and neighbor.last_rebuild_reason == "scheduled"


def test_reject_standard_compact_species_embedding_before_forward(model_file, tmp_path):
    embeddings = pytest.importorskip("hotpp.layer.embedding")
    module = PairPotential()
    module.register_buffer("all_elements", torch.tensor([1, 2]))
    module.embedding_layer = embeddings.AtomicEmbedding([1, 2], 3)
    module.embedding_layer.z_weights = torch.nn.Embedding(2, 3)
    path = str(tmp_path / "compact.pt")
    torch.jit.save(torch.jit.script(module), path)
    with pytest.raises(ValueError, match="atomic-number-indexed"):
        make(path, 4)


def test_p1_and_custom_scalar_route_use_original_dispatch(model_file, monkeypatch):
    model, batch = make(model_file, 3)
    calls = count_calls(model, monkeypatch)
    one = ring(1)
    batch.evaluate(one)
    assert [n for n, _ in calls] == [1] and model.results
    def scalar(view, context, properties):
        model.results = {FORCES: cp.full_like(view.r, 7.)}
    monkeypatch.setattr(model, "compute_fresh", scalar, raising=False)
    cp.testing.assert_array_equal(batch.evaluate(ring(), properties=(FORCES,)).forces, 7.)
    assert len(calls) == 1


@pytest.mark.parametrize("size", [0, -1, False, 2.5])
def test_invalid_batch_size_is_rejected(model_file, size):
    with pytest.raises(ValueError, match="positive integer"):
        make(model_file, size)


def test_budget_and_spin_configuration_errors(model_file):
    with pytest.raises(ValueError, match="non-spin"):
        make(model_file, 3, spin=True)
    with pytest.raises(ValueError, match="requires"):
        make(model_file, 1, bead_batch_max_edges=4)
    with pytest.raises(ValueError, match="positive integer"):
        make(model_file, 2, bead_batch_max_edges=-1)
    _, model = make(model_file, 3, neighbor=BorrowedEdges(), bead_batch_max_edges=3)
    with pytest.raises(ValueError, match="bead 1 has 4 edges"):
        model.evaluate(borrowed_ring())


@pytest.mark.parametrize("problem", ["local-index", "nonfinite-offset", "virial-shape", "second-forward"])
def test_failure_keeps_scalar_results_and_no_partial_packet(model_file, monkeypatch, problem):
    state = borrowed_ring()
    neighbors = BorrowedEdges()
    model, batch = make(model_file, 3, neighbor=neighbors)
    model.compute(BeadView(state, 0), None, list(PROPS))
    scalar_results, scalar_state = model.results, model.state
    original_graph = neighbors.find_neighbor
    original_run = model.run_model
    calls = []
    def graph(view):
        i, j, offset = original_graph(view)
        if view.bead_index == 4 and problem == "local-index":
            j[0] = view.N
        if view.bead_index == 4 and problem == "nonfinite-offset":
            offset[0, 0] = cp.nan
        return i, j, offset
    def forward(inputs, properties):
        calls.append(inputs["n_atoms"].numel())
        if len(calls) == 2 and problem == "second-forward":
            raise RuntimeError("second forward")
        values = original_run(inputs, properties)
        if len(calls) == 2 and problem == "virial-shape":
            values["virial_p"] = values["virial_p"].transpose(0, 1)
        return values
    with monkeypatch.context() as changes:
        changes.setattr(neighbors, "find_neighbor", graph)
        changes.setattr(model, "run_model", forward)
        error = {"local-index": "indices are outside the state atom range",
                 "nonfinite-offset": "offsets must be finite",
                 "virial-shape": "virial_p", "second-forward": "second forward"}
        with pytest.raises((ValueError, RuntimeError), match=error[problem]):
            batch.evaluate(state)
    assert calls == ([3] if problem in ("local-index", "nonfinite-offset") else [3, 2])
    assert model.results is scalar_results and model.state is scalar_state
    _, reference = make(model_file, neighbor=BorrowedEdges())
    compare(batch.evaluate(state), reference.evaluate(state))


def test_single_bead_rejects_an_oversized_scalar_graph_before_forward(model_file, monkeypatch):
    model, evaluator = make(model_file, 4, neighbor=BorrowedEdges(), bead_batch_max_edges=1)
    calls = count_calls(model, monkeypatch)
    with pytest.raises(ValueError, match="bead 0 has 2 edges, exceeding bead_batch_max_edges=1"):
        evaluator.evaluate(borrowed_ring(1))
    assert calls == []
