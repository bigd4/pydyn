"""Ring-polymer layout and mass checks at live state boundaries."""
from operator import attrgetter
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest

from pydyn import ForceEvaluator, SimulationContext, TargetStress
from pydyn.dynamics import (
    BarostatConfig, BeadForceEvaluator, PIMDMTKNPH, PIMDMTKNPT,
    RingPolymerInitializer, Simulation,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.observers import TableLogger
from pydyn.state import RingPolymerExtension
from tests.test_classical_nph import gas_state
from tests.test_pimd_ops import N_ATOMS, _make_system
from tests.test_pimd_piston_binding import FreeSpins, add_ring, make_sim
from tests.test_pimd_thermal_observables import DT_PS, _pimd_driver


@pytest.mark.parametrize("write", ["sync_from_beads", "broadcast_centroid"])
@pytest.mark.parametrize("name,layout", [
    ("bead_p", (4, 1, 3)), ("bead_r", (1, N_ATOMS, 3)), ("bead_p", (N_ATOMS, 3)),
    ("bead_r", (4, N_ATOMS, 1)), ("bead_p", (4, N_ATOMS, 1, 3)),
])
def test_invalid_bead_shape_does_not_rewrite_centroids(write, name, layout):
    state, ext = _make_system(4)
    setattr(ext, name, np.zeros(layout))
    original = (state.local.r, state.local.p, ext.bead_r, ext.bead_p)
    with pytest.raises(ValueError, match=name):
        if write == "sync_from_beads":
            ext.sync_from_beads(state)
        else:
            ext.broadcast_centroid(state, p=state.local.p)
    assert all(a is b for a, b in zip(original, (state.local.r, state.local.p, ext.bead_r, ext.bead_p)))


def test_wrong_second_broadcast_target_leaves_both_bead_fields_intact():
    state, ext = _make_system(4)
    original = (state.local.r, state.local.p, ext.bead_r, ext.bead_p)
    with pytest.raises(ValueError, match="centroid p"):
        ext.broadcast_centroid(state, r=state.local.r + 3, p=state.local.p[:1])
    assert all(a is b for a, b in zip(original, (state.local.r, state.local.p, ext.bead_r, ext.bead_p)))


@pytest.mark.parametrize("edit,error", [
    ("bead_shape", "bead_p"), ("nonunit", "nm_factor"), ("wrong_length", "nm_factor"),
    ("missing", "nm_factor"), ("unsupported", "coupling"),
])
@pytest.mark.parametrize("entry", ["direct", "before_hook", "hook_edit", "prepared_hook_edit"])
def test_step_refuses_invalid_live_ring_before_force_or_noise(edit, error, entry, numpy_state):
    sim = _pimd_driver((FORCES, POTENTIAL_ENERGY, VIRIAL))
    sim.initialize()
    ensemble, beads = sim.ensemble, sim.state.ring_polymer
    provider = ensemble.force_evaluator._evaluator
    original = (sim.state.local.r, sim.state.local.p, sim.state.box)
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
    assert all(a is b for a, b in zip(original, (sim.state.local.r, sim.state.local.p, sim.state.box)))


@pytest.mark.parametrize("backend", [None, "auto", "checked"])
def test_driver_projects_only_the_centroid_on_initialization_and_step(backend, numpy_state):
    from pydyn.constraints import RemoveCOMMomentum

    properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)
    control = _pimd_driver(properties)
    control.initialize()
    sim = _pimd_driver(properties)
    sim.context.constraints = [RemoveCOMMomentum()]
    if backend:
        sim.prepare(backend=backend)
    else:
        sim.initialize()
    beads = sim.state.ring_polymer
    np.testing.assert_allclose(sim.state.local.p.sum(axis=0), 0, atol=2e-14)
    np.testing.assert_allclose(
        beads.bead_p - sim.state.local.p,
        control.state.ring_polymer.bead_p - control.state.local.p,
        atol=1e-13,
    )
    box = sim.state.box.copy()
    sim.run(2)
    np.testing.assert_allclose(sim.state.local.p.sum(axis=0), 0, atol=2e-14)
    assert beads.centroid_mismatch(sim.state) == (0, 0)
    np.testing.assert_array_equal(sim.state.box, box)


def test_component_companion_owns_ring_phase_space(numpy_state):
    from pydyn.checkpoint import collect_component_state

    sim = _pimd_driver((FORCES, POTENTIAL_ENERGY))
    sim.initialize()
    saved = collect_component_state(sim)
    (ring,) = [payload for descriptor, payload in zip(saved["layout"], saved["payloads"])
               if ["extension", "ring_polymer"] in descriptor["slots"]]
    for name in ("bead_r", "bead_p", "nm_factor"):
        live = getattr(sim.state.ring_polymer, name)
        np.testing.assert_array_equal(ring[name], live)
        assert not np.shares_memory(ring[name], live)


def _mtk_sim(state, ensemble_type, root, initializers):
    forces = BeadForceEvaluator(
        ForceEvaluator.from_model(FreeSpins()), (FORCES, POTENTIAL_ENERGY, VIRIAL),
    )
    pressure = TargetStress.constant(dict.fromkeys("xyz", 0.), unit="GPa")
    return Simulation(
        state, SimulationContext(300., pressure), .0005, initializers,
        ensemble_type(forces, BarostatConfig.iso(.5)), trajectory_seed=root,
    )


@pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("root", [None, 42])
def test_mtk_initializes_p_only_ring_before_binding_piston(ensemble_type, root):
    def run(retry):
        # The unseeded initializer and PILE startup draw from CuPy's global stream.
        cp.random.set_random_state(cp.random.RandomState(11))
        state = gas_state()
        state.register_extension(RingPolymerExtension(P=4))
        ring = state.ring_polymer
        sim = _mtk_sim(state, ensemble_type, root, [] if retry else [RingPolymerInitializer()])
        if retry:
            before = state.copy()
            with pytest.raises(ValueError, match="bead arrays are not populated") as error:
                sim.initialize()
            assert "RingPolymerInitializer()" in str(error.value)
            assert not state.has_extension("mttk_barostat")
            assert ring.bead_r is ring.bead_p is None
            assert sim.step_count == 0 and sim.time == 0
            for name in ("local.r", "local.p", "box"):
                cp.testing.assert_array_equal(attrgetter(name)(state), attrgetter(name)(before))
            sim.initializer.append(RingPolymerInitializer())

        sim.initialize()
        assert ring.bead_r.shape == ring.bead_p.shape == (4, state.local.n_owned, 3)
        assert state.has_extension("mttk_barostat")
        frames = []
        for step in range(3):
            if step:
                sim.run(1)
            assert sim.step_count == step and sim.time == step * sim.dt
            frames.extend(a.copy() for a in (state.local.r, state.local.p, state.box, ring.bead_r, ring.bead_p))
        if ensemble_type is PIMDMTKNPT and root is not None:
            assert sim.ensemble.thermostat.draws == 4
        return frames, cp.random.standard_normal(8)

    previous = cp.random.get_random_state()
    try:
        direct, next_direct = run(False)
        corrected, next_corrected = run(True)
    finally:
        cp.random.set_random_state(previous)
    for actual, expected in zip(corrected, direct, strict=True):
        cp.testing.assert_array_equal(actual, expected)
    cp.testing.assert_array_equal(next_corrected, next_direct)


@pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")
def test_mtk_log_open_failure_after_bead_initialization_locks_trajectory(tmp_path):
    state = gas_state()
    state.register_extension(RingPolymerExtension(P=4))
    sim = _mtk_sim(state, PIMDMTKNPT, 42, [RingPolymerInitializer()])
    sim.observers.append(TableLogger(tmp_path, {}))  # A directory was given as the log filename.
    with pytest.raises(OSError, match="Failed to open log file"):
        sim.initialize()
    assert state.ring_polymer.bead_p is not None and state.has_extension("mttk_barostat")
    assert sim.step_count == 0 and sim.time == 0
    with pytest.raises(RuntimeError, match="fresh checkpoint"):
        sim.step()


@pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")
def test_mtk_refuses_prefilled_beads_for_a_different_atom_count():
    state = gas_state()
    assert state.local.n_owned == 4
    state.register_extension(RingPolymerExtension(
        bead_r=cp.zeros((4, 1, 3)), bead_p=cp.zeros((4, 1, 3)),
    ))
    sim = make_sim("ring", BarostatConfig.iso(.5), state)

    with pytest.raises(ValueError, match=r"bead_r has shape .*expected \(4, 4, 3\)"):
        sim.initialize()
    assert not state.has_extension("mttk_barostat")
    assert sim.step_count == 0


@pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("ensemble_type", [PIMDMTKNPT, PIMDMTKNPH])
@pytest.mark.parametrize("root", [None, 42])
def test_mtk_accepts_prefilled_beads_without_resampling(ensemble_type, root):
    state = gas_state()
    add_ring(state, reference=300.)
    ring = state.ring_polymer
    offsets = cp.array([-0.3, -0.1, 0.1, 0.3])[:, None, None]
    ring.bead_r += offsets
    ring.bead_p -= offsets
    ring.sync_from_beads(state)
    expected_r, expected_p = ring.bead_r.copy(), ring.bead_p.copy()
    sim = _mtk_sim(state, ensemble_type, root, [])

    sim.initialize()
    cp.testing.assert_array_equal(ring.bead_r, expected_r)
    cp.testing.assert_array_equal(ring.bead_p, expected_p)
    sim.step()
    assert sim.step_count == 1
