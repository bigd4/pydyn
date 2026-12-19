"""Exercise real provider cache paths with analytic GPU inference boundaries."""
from types import SimpleNamespace

import cupy as cp
import pytest
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Torch CUDA unavailable")

from pydyn.state import State
from pydyn.forces.base import ForceModel
from pydyn.forces.hotpp_force import OptimizedMiaoForceModel
from pydyn.forces.dpa4c_force import DPA4CForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


@pytest.fixture
def mock_state():
    return State(r=cp.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                 p=cp.zeros((3, 3)), m=cp.ones(3), box=10 * cp.eye(3),
                 atomic_number=cp.ones(3, dtype=cp.int64), pbc=cp.ones(3, dtype=bool))


@pytest.fixture(params=['hotpp', 'dpa4c'])
def provider(request, mock_state):
    if request.param == 'hotpp':
        model = OptimizedMiaoForceModel.__new__(OptimizedMiaoForceModel)
        ForceModel.__init__(model)
        class Runtime:
            graph = None
            def __call__(self, inputs):
                x = inputs['coordinate']
                return {'energy_p': (0.5 * (x*x).sum()).reshape(1),
                        'forces_p': -x, 'virial_p': (-x.T @ x).reshape(1, 3, 3)}
        model.runtime = Runtime()
        model.runtime_properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)
        model.implemented_properties = list(model.runtime_properties)
        model.model = object()
        model.neighbor_list = SimpleNamespace(list_type='full', cutoff=3.0,
            find_neighbor=lambda state: (cp.empty(0, dtype=cp.int64),
                cp.empty(0, dtype=cp.int64), cp.empty((0, 3))))
        model._static_inputs = model._static_numbers = None
    else:
        model = DPA4CForceModel.__new__(DPA4CForceModel)
        ForceModel.__init__(model)
        def runner(*args):
            x = args[4]
            return {'energy': 0.5 * (x*x).sum(), 'force': -x, 'virial': -x.T @ x}
        def graph(coords, types, box, n_nodes, **kwargs):
            indices = torch.arange(n_nodes, device='cuda')
            return SimpleNamespace(n_node=n_nodes, edge_index=indices,
                edge_vec=coords.reshape(n_nodes, 3), edge_mask=indices,
                destination_order=indices, destination_row_ptr=indices,
                source_order=indices, source_row_ptr=indices)
        model._backend = SimpleNamespace(_pt2_runner=runner)
        model._make_graph = graph
        model.metadata = {'lower_input_kind': 'graph'}
        model._type_lookup = torch.zeros(119, dtype=torch.long, device='cuda')
        model._fast_arrays = None
        model._batch_active = False
        model._pending_finite = None
        model._deterministic = torch.are_deterministic_algorithms_enabled()
        model.neighbor_skin = 0.0
        model.physical_id = 'analytic-test'
    model.cutoff = 3.0
    model.evaluation_count = 0
    model.publish_fresh_cache = True
    return model


def test_fresh_cache_reuses_energy_and_detects_tiny_change(provider, mock_state):
    provider.compute_fresh(mock_state, None, [FORCES, POTENTIAL_ENERGY])
    provider.compute(mock_state, None, [POTENTIAL_ENERGY])
    assert provider.evaluation_count == 1
    mock_state.local.r[0, 0] += 1e-12
    provider.compute(mock_state, None, [POTENTIAL_ENERGY])
    assert provider.evaluation_count == 2
    cp.testing.assert_allclose(provider.results[POTENTIAL_ENERGY], 0.5 * cp.sum(mock_state.local.r**2))


@pytest.mark.parametrize("fresh", [False, True])
def test_reimported_frame_uses_current_coordinates(provider, mock_state, fresh):
    """A frame reader can reuse a State while replacing its atom storage."""
    frame = mock_state.to_atoms()
    state = State().from_atoms(frame)
    provider.publish_fresh_cache = False
    props = [FORCES, POTENTIAL_ENERGY, VIRIAL]
    provider.compute(state, None, props)
    state.from_atoms(frame)
    provider.compute(state, None, props)
    assert provider.evaluation_count == 1

    # Only coordinates change. A fresh call may reuse static species and cell.
    state.local.r[1, 0] += .25
    evaluate = provider.compute_fresh if fresh else provider.compute
    evaluate(state, None, props)
    assert provider.evaluation_count == 2
    r = state.local.r
    cp.testing.assert_array_equal(provider.results[FORCES], -r)
    cp.testing.assert_allclose(provider.results[POTENTIAL_ENERGY], .5 * cp.sum(r**2))
    cp.testing.assert_allclose(provider.results[VIRIAL], -r.T @ r)


def test_fresh_cache_disabled_preserves_default(provider, mock_state):
    provider.publish_fresh_cache = False
    provider.compute_fresh(mock_state, None, [FORCES, POTENTIAL_ENERGY])
    provider.compute(mock_state, None, [POTENTIAL_ENERGY])
    assert provider.evaluation_count == 2


def test_fresh_cache_trial_revert_and_invalidation(provider, mock_state):
    original = mock_state.local.r.copy()
    mock_state.local.r += 1
    provider.compute_fresh(mock_state, None, [FORCES, POTENTIAL_ENERGY])
    mock_state.local.r[:] = original
    provider.compute(mock_state, None, [FORCES])
    cp.testing.assert_array_equal(provider.results[FORCES], -original)
    provider.invalidate_results()
    assert not provider.results and provider.state is None


def test_fresh_cache_only_publishes_materialized_properties(provider, mock_state):
    provider.compute_fresh(mock_state, None, [FORCES])
    if isinstance(provider, DPA4CForceModel):
        assert POTENTIAL_ENERGY not in provider.results
        provider.compute(mock_state, None, [POTENTIAL_ENERGY])
        assert provider.evaluation_count == 2
    else:
        provider.compute(mock_state, None, [POTENTIAL_ENERGY])
        assert provider.evaluation_count == 1


def test_nonfinite_fresh_is_not_published_even_in_batch(provider, mock_state):
    provider.compute(mock_state, None, [FORCES])
    if isinstance(provider, DPA4CForceModel):
        provider.begin_batch()
        original = provider._backend._pt2_runner
        def broken(*args):
            outputs = original(*args)
            outputs['force'].fill_(float('nan'))
            return outputs
        provider._backend._pt2_runner = broken
    else:
        original = provider.runtime
        class Broken:
            graph = None
            def __call__(self, inputs):
                outputs = original(inputs)
                outputs['forces_p'].fill_(float('nan'))
                return outputs
        provider.runtime = Broken()
    with pytest.raises(ValueError, match='nonfinite'):
        provider.compute_fresh(mock_state, None, [FORCES])
    assert provider.state is None and not provider.results
    if isinstance(provider, DPA4CForceModel):
        provider.end_batch()


def test_cache_rejects_changed_geometry_dtype(provider, mock_state):
    provider.compute_fresh(mock_state, None, [FORCES])
    mock_state.local.r = mock_state.local.r.astype(cp.float32)
    with pytest.raises(ValueError, match='FP64|float64'):
        provider.compute(mock_state, None, [FORCES])
    assert provider.state is None and not provider.results
