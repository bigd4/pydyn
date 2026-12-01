"""Trajectory-local initialization and OU streams through Simulation and restart."""

import numpy as np
import pytest

from pydyn import Constant, SimulationContext
from pydyn.dynamics import (
    BeadForceEvaluator,
    PILELangevinOp,
    PIMDNPT,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
    capture_simulation,
    load_checkpoint,
    restore_simulation_checkpoint,
    save_checkpoint,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension, State, use_backend
from tests.test_import_surface import run_import_check
from tests.test_pimd_ops import HarmonicProvider
from tests.test_pimd_resume_end_to_end import _atoms


@pytest.fixture(autouse=True)
def numpy_backend():
    with use_backend("numpy"):
        yield


def _driver(root, *, kind="nvt", initializers=None, seed=None, rng=None):
    state = State().from_atoms(_atoms())
    state.register_extension(RingPolymerExtension(P=4, T_ref=300.0))
    evaluator = BeadForceEvaluator(HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL))
    ensemble_type = PIMDNVT if kind == "nvt" else PIMDNPT
    ensemble = ensemble_type(evaluator, seed=seed, rng=rng)
    if initializers is None:
        initializers = [RingPolymerInitializer()]
    return Simulation(
        state, SimulationContext(300.0), 5e-4, initializers, ensemble, trajectory_seed=root
    )


def _beads(simulation):
    return simulation.state.get_extension(RingPolymerExtension.descriptor)


def _assert_same_state(first, second):
    assert (first.step_count, first.time) == (second.step_count, second.time)
    for field in ("r", "p", "box"):
        np.testing.assert_array_equal(getattr(first.state, field), getattr(second.state, field))
    for field in ("bead_r", "bead_p"):
        np.testing.assert_array_equal(getattr(_beads(first), field), getattr(_beads(second), field))
    if isinstance(first.ensemble, PIMDNPT):
        first_piston, second_piston = first.ensemble.barostat, second.ensemble.barostat
        assert (first_piston.mass, first_piston.velocity, first_piston.draws) == (
            second_piston.mass, second_piston.velocity, second_piston.draws
        )


@pytest.mark.parametrize("root", [True, np.bool_(False), 1.0, "1"])
def test_trajectory_seed_rejects_non_integral_roots(root):
    with pytest.raises(TypeError, match="trajectory_seed.*nonnegative integer"):
        Simulation(None, None, 0.1, [], None, trajectory_seed=root)


def test_trajectory_seed_rejects_negative_roots():
    with pytest.raises(ValueError, match="trajectory_seed.*nonnegative integer"):
        Simulation(None, None, 0.1, [], None, trajectory_seed=np.int64(-1))


def test_trajectory_seed_is_keyword_only():
    with pytest.raises(TypeError):
        Simulation(None, None, 0.1, [], None, None, None, None, 0)


@pytest.mark.parametrize("kind", ["nvt", "npt"])
@pytest.mark.parametrize("explicit_init", [False, True], ids=["default-init", "explicit-init"])
def test_interleaving_trajectories_leaves_local_and_global_streams_independent(kind, explicit_init):
    def build(root):
        initializer = RingPolymerInitializer(rng=np.random.default_rng(0) if explicit_init else None)
        simulation = _driver(root, kind=kind, initializers=[initializer])
        simulation.initialize()
        return simulation

    global_state = np.random.get_state()
    reference, first, other = (build(root) for root in (np.uint64(0), 0, 1 << 17000))
    # Explicit initialization isolates the effect of high root bits on OU draws.
    assert np.array_equal(_beads(first).bead_p, _beads(other).bead_p) == explicit_init
    reference.run(5)
    for _ in range(5):
        first.run(1)
        other.step()
    _assert_same_state(reference, first)
    assert first.ensemble.thermostat.draws == other.ensemble.thermostat.draws == 10
    assert first.ensemble.thermostat.seed != other.ensemble.thermostat.seed
    assert not np.array_equal(_beads(first).bead_p, _beads(other).bead_p)
    if kind == "npt":
        assert first.ensemble.barostat.velocity != other.ensemble.barostat.velocity
    np.testing.assert_equal(np.random.get_state(), global_state)


@pytest.mark.parametrize("noise", ["zero seed", "opaque rng", "both"])
def test_explicit_component_settings_take_precedence(noise):
    seed = None if noise == "opaque rng" else 0

    def build(root):
        rng = None if noise == "zero seed" else np.random.default_rng(0)
        initializer = RingPolymerInitializer(rng=np.random.default_rng(0))
        simulation = _driver(root, kind="npt", initializers=[initializer], seed=seed, rng=rng)
        simulation.ensemble.thermostat.stream_id = 9
        simulation.run(3)
        assert simulation.initializer[0] is initializer
        for operator in (simulation.ensemble.thermostat, simulation.ensemble.barostat):
            assert operator.seed == seed
            assert operator.rng is rng
            assert operator.draws == (0 if seed is None else 6)
        assert simulation.ensemble.thermostat.stream_id == 9
        return simulation

    _assert_same_state(build(5), build(None))


def test_no_root_uses_the_legacy_global_stream(monkeypatch):
    simulation = _driver(None, kind="npt")
    global_state = np.random.get_state()

    def unexpected_generator(*args):
        pytest.fail("an unseeded trajectory constructed a local generator")

    monkeypatch.setattr(np.random, "default_rng", unexpected_generator)
    try:
        simulation.run(2)
        assert simulation.initializer[0].rng is None
        assert simulation.ensemble.thermostat.draws == simulation.ensemble.barostat.draws == 0
        _, keys, position, _, _ = np.random.get_state()
        assert position != global_state[2] or not np.array_equal(keys, global_state[1])
    finally:
        np.random.set_state(global_state)


def test_shared_initializer_is_reproducible_and_simulation_initializes_once(monkeypatch):
    initializer = RingPolymerInitializer()
    nvt = _driver(13, initializers=[initializer])
    npt = _driver(13, kind="npt", initializers=[initializer])
    rng_calls = []
    default_rng = np.random.default_rng

    def record_generator(seed):
        rng_calls.append(seed)
        return default_rng(seed)

    monkeypatch.setattr(np.random, "default_rng", record_generator)
    nvt.initialize()
    nvt.initialize()
    npt.initialize()
    npt.initialize()
    assert len(rng_calls) == 2
    initializer_seed, rebuilt_seed = rng_calls
    assert initializer_seed == rebuilt_seed
    assert initializer.rng is None
    np.testing.assert_array_equal(_beads(nvt).bead_r, _beads(npt).bead_r)
    np.testing.assert_array_equal(_beads(nvt).bead_p, _beads(npt).bead_p)

    npt.run(1)
    npt.initialize()
    npt.run(2)
    assert len(rng_calls) == 2 + 3 * 4
    assert (npt.ensemble.thermostat.draws, npt.ensemble.barostat.draws) == (6, 6)
    assert len({initializer_seed, npt.ensemble.thermostat.seed, npt.ensemble.barostat.seed}) == 3


def _active_thermostats(simulation, independent):
    ensemble = simulation.ensemble
    if not independent:
        return [ensemble.thermostat]
    slots = [i for i, (op, _) in enumerate(ensemble.op_list) if op is ensemble.thermostat]
    thermostats = [PILELangevinOp(), PILELangevinOp()]
    for slot, op in zip(slots, thermostats):
        ensemble.op_list[slot] = (op, ensemble.op_list[slot][1])
    return thermostats


@pytest.mark.parametrize("kind", ["nvt", "npt"])
@pytest.mark.parametrize("independent", [False, True], ids=["aliased", "independent"])
def test_root_seeded_checkpoint_continues_each_active_stream(tmp_path, kind, independent):
    root = 1 << 17000
    reference, split = (_driver(root, kind=kind) for _ in range(2))
    resumed = _driver(root, kind=kind, initializers=[])
    reference.initialize()
    # Edits on both sides of initialize() must resolve to the same actual slots.
    ref_pile, split_pile, resumed_pile = (
        _active_thermostats(simulation, independent) for simulation in (reference, split, resumed)
    )
    reference.run(3)
    split.run(3)
    payload = capture_simulation(split, model_fingerprint="harmonic", provenance=True)
    blocks = payload["operator_state"]["streams"]
    active_ids = {(block["state"]["seed"], block["state"]["stream_id"]) for block in blocks}
    assert len(active_ids) == len(blocks) == len(split_pile) + (kind == "npt")
    slot_counts = [1, 1] if independent else [2]
    if kind == "npt":
        slot_counts.append(2)
    assert sorted(len(block["slots"]) for block in blocks) == slot_counts
    if independent:
        assert split.ensemble.thermostat.seed is None
    save_checkpoint(payload, tmp_path)
    loaded = load_checkpoint(tmp_path)

    # Stage 4 accepts the equivalent constant schedule on a rebuilt driver.
    resumed.context = SimulationContext(Constant(300.0))
    restore_simulation_checkpoint(loaded, resumed, model_fingerprint="harmonic", provenance=True)
    assert [op.seed for op in resumed_pile] == [op.seed for op in split_pile]
    draws_per_step = 1 if independent else 2
    for step in range(3, 7):
        _assert_same_state(reference, resumed)
        assert [op.draws for op in resumed_pile] == [op.draws for op in ref_pile] == [
            step * draws_per_step
        ] * len(ref_pile)
        if step < 6:
            reference.step()
            resumed.run(1)


def test_step_zero_capture_and_failed_restore_leave_prospective_seeds_unbound():
    source = _driver(0)
    source.initialize()
    checkpoint = capture_simulation(source)
    assert checkpoint["operator_state"]["streams"][0]["state"]["draws"] == 0
    assert source.ensemble.thermostat.seed is None

    wrong = _driver(1, initializers=[])
    with pytest.raises(ValueError, match="checkpoint seed .* differs"):
        restore_simulation_checkpoint(checkpoint, wrong)
    assert _beads(wrong).bead_r is None
    assert wrong.ensemble.thermostat.seed is None
    assert wrong.ensemble.thermostat.draws == wrong.step_count == 0

    resumed = _driver(0, initializers=[])
    restore_simulation_checkpoint(checkpoint, resumed)
    source.step()
    resumed.step()
    _assert_same_state(source, resumed)


def test_explicit_opaque_rng_still_blocks_checkpoint_capture_and_restore():
    rooted = _driver(37)
    rooted.step()
    checkpoint = capture_simulation(rooted)

    rng = np.random.default_rng(0)
    target = _driver(37, initializers=[], rng=rng)
    rng_state = rng.bit_generator.state
    with pytest.raises(ValueError, match="opaque random source"):
        restore_simulation_checkpoint(checkpoint, target)
    assert _beads(target).bead_r is None
    assert target.ensemble.thermostat.seed is None
    assert rng.bit_generator.state == rng_state

    opaque = _driver(37, rng=np.random.default_rng(0))
    opaque.step()
    with pytest.raises(ValueError, match="opaque random source"):
        capture_simulation(opaque)


def test_an_implicitly_seeded_operator_cannot_be_rebound_to_another_trajectory():
    first = _driver(0)
    first.step()
    second = _driver(1)
    original = first.ensemble.thermostat
    second.ensemble.op_list[0] = (original, 0.5)
    seed, draws = original.seed, original.draws
    with pytest.raises(ValueError, match="belongs to one Simulation"):
        second.step()
    assert (original.seed, original.draws) == (seed, draws)


def test_core_seed_argument_does_not_import_pimd_or_seed_classical_components():
    run_import_check(
        """
        import random
        import sys
        from types import SimpleNamespace
        from pydyn import SimulationContext
        from pydyn.dynamics import Ensemble, Simulation

        class ClassicalInitializer:
            rng = None
            def initialize(self, state, conditions):
                state.draw = random.random()

        classical = Ensemble()
        classical.op_list = []
        random.seed(27)
        initial = ClassicalInitializer()
        state = SimpleNamespace()
        Simulation(state, SimulationContext(), 0.1, [initial], classical, trajectory_seed=0).step()
        assert state.draw == random.Random(27).random()
        assert initial.rng is None
        assert not any(name.startswith(("pydyn.dynamics.pimd.", "torch"))
                       for name in sys.modules)
        """
    )
