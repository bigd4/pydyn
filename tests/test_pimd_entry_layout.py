"""Ring-polymer layout and mass checks at live state boundaries."""
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.state import use_backend
from tests.test_pimd_ops import N_ATOMS, _make_system
from tests.test_pimd_resume_end_to_end import DT_PS, _atoms, _driver


@pytest.mark.parametrize("write", ["sync_from_beads", "broadcast_centroid"])
@pytest.mark.parametrize("name,layout", [
    ("bead_p", (4, 1, 3)), ("bead_r", (1, N_ATOMS, 3)), ("bead_p", (N_ATOMS, 3)),
    ("bead_r", (4, N_ATOMS, 1)), ("bead_p", (4, N_ATOMS, 1, 3)),
])
def test_invalid_bead_shape_does_not_rewrite_centroids(write, name, layout):
    state, ext = _make_system(4)
    setattr(ext, name, np.zeros(layout))
    original = (state.r, state.p, ext.bead_r, ext.bead_p)
    with pytest.raises(ValueError, match=name):
        if write == "sync_from_beads":
            ext.sync_from_beads(state)
        else:
            ext.broadcast_centroid(state, p=state.p)
    assert all(a is b for a, b in zip(original, (state.r, state.p, ext.bead_r, ext.bead_p)))


def test_wrong_second_broadcast_target_leaves_both_bead_fields_intact():
    state, ext = _make_system(4)
    original = (state.r, state.p, ext.bead_r, ext.bead_p)
    with pytest.raises(ValueError, match="centroid p"):
        ext.broadcast_centroid(state, r=state.r + 3, p=state.p[:1])
    assert all(a is b for a, b in zip(original, (state.r, state.p, ext.bead_r, ext.bead_p)))


@pytest.mark.parametrize("edit,error", [
    ("bead_shape", "bead_p"), ("nonunit", "nm_factor"), ("wrong_length", "nm_factor"),
    ("missing", "nm_factor"), ("unsupported", "coupling"),
])
@pytest.mark.parametrize("entry", ["direct", "before_hook", "hook_edit", "prepared_hook_edit"])
def test_step_refuses_invalid_live_ring_before_force_or_noise(edit, error, entry):
    with use_backend("numpy"):
        sim, ensemble, beads = _driver(_atoms(), initialize=True)
        provider = ensemble.force_evaluator._evaluator
        original = (sim.state.r, sim.state.p, sim.state.box)
        hook_calls = []

        def mutate():
            if edit == "bead_shape":
                beads.bead_p = beads.bead_p[:, :1]
            elif edit == "nonunit":
                beads.nm_factor[1] = 4
            elif edit == "wrong_length":
                beads.nm_factor = beads.nm_factor[:1]
            elif edit == "missing":
                beads.nm_factor = None
            else:
                beads.coupling = "cmd"

        def before_step(_):
            hook_calls.append(True)
            mutate()

        if entry != "direct":
            sim.hooks = [SimpleNamespace(before_step=before_step)]
        if entry == "prepared_hook_edit":
            sim.prepare()
        if entry in ("direct", "before_hook"):
            mutate()
        exception = ValueError
        if entry == "prepared_hook_edit" and edit in ("bead_shape", "wrong_length", "missing"):
            exception, error = RuntimeError, "Prepared simulation structure/layout changed"
        with pytest.raises(exception, match=error):
            if entry == "direct":
                ensemble.step(sim.state, sim.conditions, DT_PS)
            else:
                sim.step()
        assert hook_calls == ([True] if "hook_edit" in entry else [])
        assert (ensemble.thermostat.draws, provider.calls, sim.step_count) == (0, 0, 0)
        assert all(a is b for a, b in zip(original, (sim.state.r, sim.state.p, sim.state.box)))
