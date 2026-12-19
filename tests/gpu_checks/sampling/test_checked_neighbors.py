"""Shared checked inputs versus the strict adapter, with real Torch/CuPy."""
import cupy as cp
import pytest
import torch

from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.neighbors import SharedNeighborList
from ._frame import assert_frame_equal
from .engine import make_sim, ENSEMBLES
from .models import MODES, fixture_config
from .test_native import model_for


def make(mode, ensemble='nve', debug=False):
    sim, bias, physical = make_sim(model_for(mode), fixture_config(mode), ensemble)
    bias.debug_neighbor_checks = debug
    SharedNeighborList.bind({'sampling': bias})
    return sim, bias, physical


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('ensemble', ENSEMBLES)
@pytest.mark.parametrize('pair_mode', ['candidate', 'filtered'])
def test_checked_inputs_match_strict_and_restart(mode, ensemble, tmp_path, pair_mode):
    from tools._sampling_pairs_reference import pair_path
    with pair_path(pair_mode):
        _checked_inputs_match_strict_and_restart(mode, ensemble, tmp_path)


def _checked_inputs_match_strict_and_restart(mode, ensemble, tmp_path):
    fast, bias, _ = make(mode, ensemble)
    strict, reference_bias, _ = make(mode, ensemble, debug=True)
    fast.run(4); strict.run(4)
    assert bias._checked_inputs and not reference_bias._checked_inputs
    assert_frame_equal(fast.state, strict.state)
    for name in bias.runtime.current:
        torch.testing.assert_close(bias.runtime.current[name], reference_bias.runtime.current[name], rtol=0, atol=0)
    path = fast.save_checkpoint(tmp_path / "checkpoint.npz")
    fast.run(2)
    resumed, second, _ = make(mode, ensemble)
    resumed.restore_checkpoint(path)
    resumed.run(2)
    assert_frame_equal(fast.state, resumed.state)
    for descriptor, ext in fast.state.iter_extensions():
        other = resumed.state.get_extension(descriptor)
        for key, value in vars(ext).items():
            if isinstance(value, cp.ndarray):
                cp.testing.assert_array_equal(value, getattr(other, key))
    for name in bias.runtime.state:
        torch.testing.assert_close(bias.runtime.state[name], second.runtime.state[name], rtol=0, atol=0)


def test_metad_rechecks_geometry_after_same_layout_ase_import():
    sim, bias, physical = make("metad")
    control, reference_bias, reference_physical = make("metad", debug=True)
    sim.run(4)
    control.run(4)
    state = sim.state

    def reimport(shift):
        atoms = state.to_atoms()
        atoms.set_momenta(cp.asnumpy(state.local.p))
        atoms.positions[0, 0] += shift
        state.from_atoms(atoms, momentum_units="pydyn")
        sim.invalidate_caches({"local.r"})

    # Replacing storage at the same geometry must retain the pre-deposition packet.
    reimport(0.0)
    properties = [FORCES, POTENTIAL_ENERGY, VIRIAL]
    expected = control.ensemble.force_evaluator.compute(control.state, control.conditions, properties)
    actual = sim.ensemble.force_evaluator.compute(state, sim.conditions, properties)
    # Recompute the raw harmonic reference separately from bias addition.
    reference_physical.compute(control.state, control.conditions, properties)
    for name in properties:
        cp.testing.assert_array_equal(actual[name], expected[name])
        cp.testing.assert_array_equal(physical.results[name], reference_physical.results[name])
        cp.testing.assert_array_equal(bias.results[name], reference_bias.results[name])
    assert bias.runtime.model_calls == reference_bias.runtime.model_calls == 5
    assert bias.runtime.state["saved_cv_nums"].item() == 2
    sim.step()
    control.step()
    assert_frame_equal(state, control.state)
    torch.testing.assert_close(bias.runtime.current, reference_bias.runtime.current, atol=0, rtol=0)

    # Importing displaced coordinates between steps cannot carry over the old force.
    reimport(0.01)
    momentum = state.local.p.copy()
    with pytest.raises(ValueError, match="Geometry changed"):
        sim.step()
    cp.testing.assert_array_equal(state.local.p, momentum)
    assert sim.step_count == bias.runtime.last_step == 5
    assert bias.runtime.model_calls == 6
    torch.testing.assert_close(bias.runtime.state, reference_bias.runtime.state, atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="[Ff]ailed"):
        sim.step()


def test_shared_inputs_avoid_species_download_and_sort(monkeypatch):
    sim, bias, _ = make('static')
    original = cp.asnumpy
    def download(value, *args, **kwargs):
        assert value is not sim.state.local.atomic_number, 'species downloaded again'
        return original(value, *args, **kwargs)
    def no_sort(*args, **kwargs):
        raise AssertionError('trusted sorted edges sorted again')
    monkeypatch.setattr(cp, 'asnumpy', download)
    monkeypatch.setattr(torch, 'argsort', no_sort)
    sim.run(3)
    sim.state.local.atomic_number[0] = 7
    with pytest.raises(ValueError, match='species'):
        bias._inputs(sim.state)


@pytest.mark.parametrize('failure', ['cell', 'pbc', 'nonfinite'])
def test_shared_inputs_still_reject_geometry_changes(failure):
    sim, bias, _ = make('static')
    bias._inputs(sim.state)
    if failure == 'cell':
        sim.state.box *= .1
    elif failure == 'pbc':
        sim.state.pbc[0] = False
    else:
        sim.state.local.r[0, 0] = cp.nan
    with pytest.raises(ValueError):
        bias._inputs(sim.state)


def test_unknown_provider_and_public_runtime_remain_checked():
    sim, bias, _ = make('static')
    view = bias.neighbor_list
    class Opaque:
        cutoff = view.cutoff
        # A similarly named method must not be accepted as a trust certificate.
        def find_minimum_pairs(self, state):
            raise AssertionError('opaque provider trusted')
        def find_neighbor(self, state):
            i, j, offsets = view.find_neighbor(state)
            return cp.concatenate((i, i)), cp.concatenate((j, j)), cp.concatenate((offsets, offsets))
    bias.neighbor_list = Opaque()
    with pytest.raises(ValueError, match='Duplicate'):
        bias._inputs(sim.state)
    bias.neighbor_list = view
    pos, cell, pairs = bias._inputs(sim.state)
    invalid = pairs.clone(); invalid[0, 0] = 100
    with pytest.raises(ValueError, match='bounds'):
        bias.runtime.evaluate(pos, cell, invalid, step=0)


def test_minimum_image_sampling_rejects_small_cell_before_constraints():
    sim, bias, _ = make("metad", ensemble="berendsen")
    # A nonzero global momentum would change under RemoveCOMMomentum.
    sim.state.local.p[0, 0] += .1
    sim.state.box = cp.eye(3) * 5.5
    initial = sim.state.local.p.copy()
    with pytest.raises(ValueError, match="heights"):
        sim.run(1)
    cp.testing.assert_array_equal(sim.state.local.p, initial)
    assert sim.step_count == bias.runtime.model_calls == 0


@pytest.mark.parametrize("direction, radius, diagnostic", [
    ("half", 3., "full"),
    ("full", 2.5, "cutoff"),
])
def test_sampling_rejects_wrong_view_before_initial_deposition(direction, radius, diagnostic):
    from pydyn.neighbors import NeighborRequest

    sim, bias, _ = make("metad", ensemble="berendsen")
    service = SharedNeighborList({
        "selected": NeighborRequest(radius, direction), "other": 4.0,
    })
    bias.neighbor_list = service.view("selected")
    initial = sim.state.local.p.copy()
    calls = bias.runtime.model_calls
    with pytest.raises(ValueError, match=diagnostic):
        sim.run(1)
    assert sim.step_count == 0 and bias.runtime.model_calls == calls
    cp.testing.assert_array_equal(sim.state.local.p, initial)
