"""HotPP bead graphs with real CUDA TorchScript, run outside the shared Torch mock."""

from typing import Dict, List

import cupy as cp
import numpy as np
import pytest
import torch

from pydyn.dynamics.pimd import BeadForceEvaluator, capture_simulation, restore_simulation
from pydyn.dynamics.pimd.beadforce import BeadView
from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
from pydyn.forces import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SmallCellNeighborList, VerletCudaNeighborList
from pydyn.state import RingPolymerExtension, State, use_backend
from tests.test_pimd_resume_end_to_end import _atoms, _driver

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


@pytest.fixture(autouse=True)
def use_cuda():
    with use_backend("cupy"):
        yield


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
        self.offset[2:, 0] = cp.asarray([1.7, -1.7])
        return self.i[:count], self.j[:count], self.offset[:count]


def test_edge_budget_empty_graph_borrowed_storage_and_two_streams(model_file, monkeypatch):
    torch_stream = torch.cuda.Stream()
    cupy_stream = cp.cuda.Stream(non_blocking=True)
    state = ring()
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


def test_cutoff_crossing_preserves_bead_isolation_and_centroid_bias(model_file):
    state = ring(3)
    state.box = cp.eye(3) * 12.
    coords = state.ring_polymer.bead_r
    coords[:] = 0.
    coords[:, 1, 0] = cp.array([2.28, 2.29, 2.32])
    neighbor = VerletCudaNeighborList(2, 16, 2.3, skin=.4)
    _, batch = make(model_file, 2, neighbor=neighbor)
    _, serial = make(model_file, neighbor=SmallCellNeighborList(2.3))
    biased = CentroidBiasBeadEvaluator(batch, HarmonicUmbrella(k=.7))
    reference = CentroidBiasBeadEvaluator(serial, HarmonicUmbrella(k=.7))
    before = batch.evaluate(state)
    compare(before, serial.evaluate(state))
    assert float(cp.linalg.norm(before.forces[1])) > 0
    coords[1, 1, 0] = 2.31
    after = batch.evaluate(state)
    compare(after, serial.evaluate(state))
    cp.testing.assert_array_equal(after.forces[1], 0.)
    cp.testing.assert_array_equal(after.forces[[0, 2]], before.forces[[0, 2]])
    assert neighbor.rebuild_count == 1
    combined = biased.evaluate(state)
    expected = reference.evaluate(state)
    compare(combined, expected)
    assert combined.bias_energy == expected.bias_energy and combined.bias_energy > 0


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
    state.r = coords.mean(axis=0)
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
    def scalar(state, context, properties):
        model.results = {FORCES: cp.full_like(state.r, 7.)}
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
        model.evaluate(ring())


@pytest.mark.parametrize("problem", ["local-index", "nonfinite-offset", "virial-shape", "second-forward"])
def test_failure_keeps_scalar_results_and_no_partial_packet(model_file, monkeypatch, problem):
    state = ring()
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
        with pytest.raises((ValueError, RuntimeError), match="atom index|virial_p|second forward"):
            batch.evaluate(state)
    assert calls == ([3] if problem in ("local-index", "nonfinite-offset") else [3, 2])
    assert model.results is scalar_results and model.state is scalar_state
    _, reference = make(model_file, neighbor=BorrowedEdges())
    compare(batch.evaluate(state), reference.evaluate(state))


@pytest.mark.parametrize("ensemble_name", ["nvt", "npt"])
def test_strict_restart_and_scalar_reference(model_file, ensemble_name):
    def driver(size, initialize):
        _, evaluator = make(model_file, size)
        return _driver(_atoms(), initialize=initialize, ensemble_name=ensemble_name, force_evaluator=evaluator)[0]
    sim, serial = driver(3, True), driver(1, True)
    sim.run(2)
    serial.run(2)
    payload = capture_simulation(sim, require_weights=True)
    restored = driver(3, False)
    restore_simulation(payload, restored)
    with pytest.raises(ValueError, match="bead_batch|identity|digest|signature|model"):
        restore_simulation(payload, driver(2, False))
    sim.run(2)
    restored.run(2)
    serial.run(2)
    for field in ("bead_r", "bead_p"):
        target = getattr(sim.state.ring_polymer, field)
        cp.testing.assert_array_equal(target, getattr(restored.state.ring_polymer, field))
        cp.testing.assert_allclose(target, getattr(serial.state.ring_polymer, field), atol=2e-5, rtol=2e-5)
    cp.testing.assert_allclose(sim.state.box, serial.state.box, atol=2e-6, rtol=2e-6)
    observed = sim.ensemble.get_estimators(sim.state, sim.context)
    expected = serial.ensemble.get_estimators(serial.state, serial.context)
    for key in ("p_cv", "stress_cv"):
        cp.testing.assert_allclose(observed[key], expected[key], atol=2e-6, rtol=2e-6)


def test_single_bead_rejects_an_oversized_scalar_graph_before_forward(model_file, monkeypatch):
    model, evaluator = make(model_file, 4, neighbor=BorrowedEdges(), bead_batch_max_edges=1)
    calls = count_calls(model, monkeypatch)
    with pytest.raises(ValueError, match="bead 0 has 2 edges, exceeding bead_batch_max_edges=1"):
        evaluator.evaluate(ring(1))
    assert calls == []


def test_default_strict_restart_checks_enabled_chunks_without_model_provenance(model_file):
    def driver(size, cap, initialize=False):
        _, evaluator = make(model_file, size, bead_batch_max_edges=cap)
        return _driver(_atoms(), initialize=initialize, force_evaluator=evaluator)[0]

    source = driver(3, 200, initialize=True)
    snapshot = capture_simulation(source)
    assert "bead_batch" in snapshot["signature"] and "provider" not in snapshot["signature"]
    restore_simulation(snapshot, driver(3, 200))
    for size, cap in ((3, 100), (2, 200), (3, None), (1, None)):
        target = driver(size, cap)
        with pytest.raises(ValueError, match="bead_batch"):
            restore_simulation(snapshot, target)
        assert target.state.ring_polymer.bead_r is None

    scalar_snapshot = capture_simulation(driver(1, None, initialize=True))
    assert "bead_batch" not in scalar_snapshot["signature"]
    restore_simulation(scalar_snapshot, driver(1, None))
    with pytest.raises(ValueError, match="bead_batch"):
        restore_simulation(scalar_snapshot, driver(3, 200))

    # The preceding writer included chunk settings in the full HotPP provider identity.
    previous_strong = capture_simulation(source, require_weights=True)
    del previous_strong["signature"]["bead_batch"]
    restore_simulation(previous_strong, driver(3, 200))
    with pytest.raises(ValueError, match="provider"):
        restore_simulation(previous_strong, driver(3, 100))

    def opaque_driver(initialize):
        provider, evaluator = make(model_file, 3, bead_batch_max_edges=200)
        provider.checkpoint_model_identity = lambda: None
        return _driver(_atoms(), initialize=initialize, force_evaluator=evaluator)[0]

    old_opaque = capture_simulation(opaque_driver(True), provenance=True)
    del old_opaque["signature"]["bead_batch"]
    with pytest.raises(ValueError, match="cannot verify.*bead_batch"):
        restore_simulation(old_opaque, opaque_driver(False))


def test_opaque_scalar_dispatch_cannot_hide_configured_edge_limits(model_file):
    class LoggedEvaluator(ForceEvaluator):
        def compute_fresh(self, state, context, properties):
            return super().compute_fresh(state, context, properties)

    def driver(size, cap, initialize):
        provider, _ = make(model_file, size, bead_batch_max_edges=cap)
        evaluator = BeadForceEvaluator(LoggedEvaluator.from_model(provider), PROPS)
        return _driver(_atoms(), initialize=initialize, force_evaluator=evaluator)[0]

    source = driver(3, 200, True)
    source.run(1)
    with pytest.raises(ValueError, match="bead_batch.*unresolved"):
        capture_simulation(source)

    scalar = capture_simulation(driver(1, None, True))
    restore_simulation(scalar, driver(1, None, False))
    target = driver(3, 1, False)
    with pytest.raises(ValueError, match="bead_batch.*unresolved"):
        restore_simulation(scalar, target)
    assert target.state.ring_polymer.bead_r is None
