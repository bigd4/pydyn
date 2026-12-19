"""Trajectory-local PIMD random streams through the public Simulation driver."""

from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest

from pydyn import ForceEvaluator, SimulationContext, State, TargetStress
from pydyn.constants import Constants
from pydyn.dynamics import (
    BarostatConfig,
    BeadForceEvaluator,
    PILELangevinOp,
    PIMDMTKNPH,
    PIMDMTKNPT,
    PIMDNVE,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.dynamics.pimd.ringpolymer import bead_to_mode, build_mode_matrix, mode_frequencies
from pydyn.forces.base import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension


TEMPERATURE = 300.0
PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)
requires_cuda = pytest.mark.skipif(not cp.is_available(), reason="requires a CUDA device")


@pytest.fixture(params=[np, pytest.param(cp, marks=requires_cuda)], ids=["numpy", "cupy"])
def xp(request):
    if request.param is np:
        request.getfixturevalue("numpy_state")
    return request.param


class HarmonicWell(ForceModel):
    implemented_properties = PROPERTIES
    cache_state_fields = frozenset({"r"})
    cache_context_fields = frozenset()

    def __init__(self, xp, k):
        super().__init__()
        self.xp = xp
        self.k = k

    def cache_parameter_key(self):
        return self.k

    def compute(self, view, context, properties=None):
        r = view.r
        forces = -self.k * r
        self.results = {FORCES: forces, POTENTIAL_ENERGY: 0.5 * self.k * self.xp.sum(r**2),
                        VIRIAL: r.T @ forces}


def _simulation(xp, root=None, *, ensemble_type=PIMDNVT, initial_rng=None,
                seed=None, rng=None, k=0.1):
    state = State(
        r=xp.array([[0.3, 0.7, 0.1], [0.9, 0.5, 0.4]]), p=xp.zeros((2, 3)),
        m=xp.array([1., 4.]), box=6.0 * xp.eye(3),
        atomic_number=xp.array([1, 2]), pbc=xp.ones(3, dtype=bool),
        extensions=[RingPolymerExtension(P=4, nm_factor=xp.ones(4))],
    )
    evaluator = BeadForceEvaluator(
        ForceEvaluator.from_model(HarmonicWell(xp, k)), PROPERTIES
    )
    pressure = None
    if ensemble_type in (PIMDMTKNPT, PIMDMTKNPH):
        pressure = TargetStress.constant(dict.fromkeys("xyz", 1.0), unit="GPa")
        config = BarostatConfig.iso(p_tau=0.2)
        if ensemble_type is PIMDMTKNPT:
            ensemble = PIMDMTKNPT(evaluator, config, seed=seed, kind="cayley")
        else:
            ensemble = PIMDMTKNPH(evaluator, config, kind="cayley")
    elif ensemble_type is PIMDNVT:
        ensemble = PIMDNVT(evaluator, seed=seed, rng=rng, kind="cayley")
    else:
        ensemble = PIMDNVE(evaluator, kind="cayley")
    kwargs = {} if root is None else {"trajectory_seed": root}
    return Simulation(
        state, SimulationContext(TEMPERATURE, pressure), 0.0005,
        [RingPolymerInitializer(rng=initial_rng)], ensemble, **kwargs,
    )


def _frame(sim):
    state, ring = sim.state, sim.state.ring_polymer
    return tuple(array.copy() for array in (state.local.r, state.local.p, state.box, ring.bead_r, ring.bead_p))


def _assert_same_frame(xp, first, second):
    for a, b in zip(first, second, strict=True):
        xp.testing.assert_array_equal(a, b)


def test_four_bead_nvt_reproduces_each_trajectory_when_interleaved(xp):
    def record(root):
        sim = _simulation(xp, root)
        frames = []
        sim.attach(lambda driver: frames.append(_frame(driver)))
        sim.initialize()
        frames.append(_frame(sim))
        assert sim.initializer[0].rng is None
        return sim, frames

    reference_a, frames_a = record(np.int64(0))
    reference_b, frames_b = record(27)
    interleaved_a, other_frames_a = record(0)
    interleaved_b, other_frames_b = record(27)
    assert not bool(xp.array_equal(frames_a[0][-2], frames_b[0][-2]))
    assert not bool(xp.array_equal(frames_a[0][-1], frames_b[0][-1]))

    reference_a.run(5)
    reference_b.run(5)
    for _ in range(5):
        interleaved_b.run(1)
        interleaved_a.step()

    for expected, observed in ((frames_a, other_frames_a), (frames_b, other_frames_b)):
        assert len(expected) == len(observed) == 6
        for first, second in zip(expected, observed, strict=True):
            _assert_same_frame(xp, first, second)
    assert not bool(xp.array_equal(frames_a[-1][-1], frames_b[-1][-1]))
    # Both half steps advance the same operator's stream.
    for sim in (reference_a, reference_b, interleaved_a, interleaved_b):
        assert sim.step_count == 5
        assert sim.ensemble.thermostat.draws == 10


@pytest.mark.parametrize("reuse_seed", [False, True], ids=["root", "reused-component-seed"])
def test_initial_coordinates_and_first_pile_noise_have_distinct_draws(xp, reuse_seed):
    seed = 39
    if reuse_seed:
        # Reproduce the old setup with two generators started at the same seed.
        sim = _simulation(xp, initial_rng=xp.random.default_rng(seed),
                          rng=xp.random.default_rng(seed), k=0.0)
    else:
        sim = _simulation(xp, seed, k=0.0)
    first_momentum = []

    def observe_first_drift(state, context, fields):
        # The first force kick is zero, and centroid drift leaves momenta intact.
        if not first_momentum:
            first_momentum.append(state.ring_polymer.bead_p.copy())

    sim.hooks.append(SimpleNamespace(geometry_changed=observe_first_drift))
    sim.initialize()
    state, ring = sim.state, sim.state.ring_polymer
    matrix = build_mode_matrix(ring.P, xp=xp)
    omega = mode_frequencies(ring.P, TEMPERATURE, xp=xp)[1:, None, None]
    mass = state.local.m[:, None]
    sigma_p = xp.sqrt(mass * Constants.kB * ring.P * TEMPERATURE * Constants.e_to_mv2)
    q = bead_to_mode(ring.bead_r - state.local.r, matrix)[1:]
    p_before = bead_to_mode(ring.bead_p, matrix)[1:]

    sim.step()
    p_after = bead_to_mode(first_momentum[0], matrix)[1:]
    decay = xp.exp(-sim.dt * omega)  # Default internal damping is 2*omega for a half step.
    position_draw = q * mass * omega / sigma_p
    first_pile_draw = (p_after - decay * p_before) / (xp.sqrt(1.0 - decay**2) * sigma_p)
    assert bool(xp.allclose(position_draw, first_pile_draw, atol=1e-12, rtol=0.0)) == reuse_seed


def test_changing_root_changes_pile_noise_from_the_same_initial_frame(xp):
    first, second = (
        _simulation(xp, root, initial_rng=xp.random.default_rng(28)) for root in (12, 13)
    )
    first.initialize()
    second.initialize()
    _assert_same_frame(xp, _frame(first), _frame(second))
    first.step()
    second.step()
    assert not bool(xp.array_equal(first.state.ring_polymer.bead_p, second.state.ring_polymer.bead_p))


def test_root_seeds_only_the_active_pile_operators(numpy_state):
    sim = _simulation(np, 12)
    sim.initialize()
    ensemble = sim.ensemble
    active = iter([PILELangevinOp(), PILELangevinOp()])
    ensemble.op_list = [
        (next(active) if op is ensemble.thermostat else op, duration)
        for op, duration in ensemble.op_list
    ]
    sim.step()
    first, last = ensemble.op_list[0][0], ensemble.op_list[-1][0]
    assert first.seed is not None and last.seed is not None
    assert first.seed != last.seed
    assert first.draws == last.draws == 1
    assert ensemble.thermostat.seed is None and ensemble.thermostat.draws == 0


@pytest.mark.parametrize("noise", ["seed", "rng", "both"])
def test_explicit_initializer_rng_and_pile_source_take_precedence(xp, noise):
    def run(root):
        sim = _simulation(
            xp, root, initial_rng=xp.random.default_rng(26),
            seed=0 if noise != "rng" else None,
            rng=xp.random.default_rng(27) if noise != "seed" else None,
        )
        sim.initialize()
        initial = _frame(sim)
        sim.run(3)
        return initial, _frame(sim)

    for root_seeded, explicit in zip(run(73), run(None), strict=True):
        _assert_same_frame(xp, root_seeded, explicit)


def test_omitting_root_keeps_using_the_numpy_global_stream(numpy_state):
    saved_random_state = np.random.get_state()
    try:
        np.random.seed(84)
        legacy = _simulation(np)
        legacy.step()
        legacy_random_state = np.random.get_state()
        np.random.seed(84)
        explicit = _simulation(np, initial_rng=np.random, rng=np.random)
        explicit.step()
        _assert_same_frame(np, _frame(legacy), _frame(explicit))
        np.testing.assert_equal(np.random.get_state(), legacy_random_state)
        _simulation(np, 84).step()
        np.testing.assert_equal(np.random.get_state(), legacy_random_state)
    finally:
        np.random.set_state(saved_random_state)


@requires_cuda
@pytest.mark.parametrize("explicit", [False, True], ids=["root", "explicit-components"])
def test_mtk_npt_reproduces_a_changing_cell(explicit):
    def build(root):
        return _simulation(
            cp, root, ensemble_type=PIMDMTKNPT,
            initial_rng=cp.random.default_rng(26) if explicit else None,
            seed=0 if explicit else None,
        )

    first, second = build(23), build(None if explicit else 23)
    first.prepare()
    second.initialize()
    initial = _frame(first)
    _assert_same_frame(cp, initial, _frame(second))
    for _ in range(3):
        first.step()
        second.run(1)
        _assert_same_frame(cp, _frame(first), _frame(second))
    assert not bool(cp.array_equal(initial[2], first.state.box))


@pytest.mark.parametrize("backend, ensemble_type", [
    (np, PIMDNVE),
    pytest.param(cp, PIMDMTKNPH, marks=requires_cuda),
], ids=["nve", "mtk-nph"])
def test_root_reproduces_initialization_without_a_pile_bath(request, backend, ensemble_type):
    if backend is np:
        request.getfixturevalue("numpy_state")
    first, second = (_simulation(backend, 17, ensemble_type=ensemble_type) for _ in range(2))
    first.initialize()
    second.initialize()
    _assert_same_frame(backend, _frame(first), _frame(second))
    first.step()
    second.run(1)
    _assert_same_frame(backend, _frame(first), _frame(second))


@pytest.mark.parametrize("root, error", [(-1, ValueError), (1.0, TypeError), (True, TypeError)])
def test_root_must_be_a_nonnegative_integer(root, error):
    with pytest.raises(error, match="trajectory_seed must be a nonnegative integer"):
        _simulation(np, root)
