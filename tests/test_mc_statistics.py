import math

import cupy as cp
import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.context import SimulationContext
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.landau_heisenberg_force import LandauHeisenbergForceModel
from pydyn.forces.properties import MAGNETIC_ENERGY
from pydyn.mc.driver import MonteCarlo
from pydyn.mc.energy import ForceEvaluatorEnergy
from pydyn.mc.moves import CartesianSpinMove, SpinRotationMove
from pydyn.mc.sampler import MetropolisSampler
from pydyn.mc.targets import CanonicalTarget
from pydyn.state import CanonicalSpinExtension, State


class FixedPairLandauHeisenberg(LandauHeisenbergForceModel):
    def __init__(self, *args, pair_i=(), pair_j=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.pair_i = cp.asarray(pair_i, dtype=int)
        self.pair_j = cp.asarray(pair_j, dtype=int)

    def _neighbor_pairs(self, state):
        return self.pair_i, self.pair_j


def simple_cubic_pairs(size):
    sites = np.arange(size**3).reshape((size, size, size))
    left = []
    right = []
    for axis in range(3):
        left.append(sites.ravel())
        right.append(np.roll(sites, -1, axis=axis).ravel())
    return np.concatenate(left), np.concatenate(right)


def spin_state(spins, size=None):
    spins = np.asarray(spins, dtype=float)
    n_sites = len(spins)
    if size is None:
        positions = np.arange(n_sites, dtype=float)[:, None] * np.asarray(
            [[2.0, 0.0, 0.0]]
        )
        box = np.eye(3) * max(10.0, 2.0 * n_sites)
        pbc = [False, False, False]
    else:
        positions = np.indices((size, size, size)).reshape(3, -1).T * 2.0
        box = np.eye(3) * (2.0 * size)
        pbc = [True, True, True]
    state = State(
        r=cp.asarray(positions),
        p=cp.zeros((n_sites, 3)),
        m=cp.ones(n_sites),
        box=cp.asarray(box),
        atomic_number=cp.ones(n_sites, dtype=int),
        pbc=cp.asarray(pbc),
    )
    state.register_extension(CanonicalSpinExtension(spins, inertias=1.0))
    return state


def make_mc(state, model, move, temperature, seed):
    evaluator = ForceEvaluator.from_model(model)
    sampler = MetropolisSampler(
        moves=[move],
        energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
        target=CanonicalTarget(),
        seed=seed,
    )
    return MonteCarlo(
        state=state,
        context=SimulationContext(target_temp=temperature),
        sampler=sampler,
    )


def block_mean_and_se(values, block_size):
    values = np.asarray(values, dtype=float)
    n_blocks = len(values) // block_size
    if n_blocks < 2:
        raise ValueError("at least two complete blocks are required")
    means = values[: n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)
    return float(means.mean()), float(means.std(ddof=1) / np.sqrt(n_blocks))


def test_soft_spin_quartic_radial_second_moment_matches_analytic_distribution():
    temperature = 500.0
    n_sites = 64
    initial = np.zeros((n_sites, 3))
    initial[:, 0] = 1.0
    state = spin_state(initial)
    positions = state.local.r.copy()
    mc = make_mc(
        state,
        FixedPairLandauHeisenberg(a=0.0, b=1.0, J=0.0),
        CartesianSpinMove(width=0.25),
        temperature,
        seed=20260904,
    )

    mc.run(250)
    samples = []
    for _ in range(500):
        mc.step()
        samples.append(float(cp.mean(cp.sum(state.spin.spins**2, axis=1))))

    estimate, standard_error = block_mean_and_se(samples, block_size=25)
    expected = (
        math.sqrt(4.0 * Constants.kB * temperature)
        * math.gamma(5.0 / 4.0)
        / math.gamma(3.0 / 4.0)
    )
    relative_error = abs(estimate - expected) / expected

    print(
        f"soft_spin mean_r2={estimate:.8e} se={standard_error:.3e} "
        f"analytic={expected:.8e} relative_error={relative_error:.3%} "
        f"acceptance={mc.acceptance_rate:.6f}"
    )

    assert abs(estimate - expected) <= 4.0 * standard_error
    assert relative_error < 0.10
    assert 0.20 <= mc.acceptance_rate <= 0.80
    cp.testing.assert_array_equal(state.local.r, positions)


def run_fixed_heisenberg(size, reduced_temperature, seed):
    rng = np.random.default_rng(seed)
    if reduced_temperature < 1.0:
        spins = np.zeros((size**3, 3))
        spins[:, 2] = 1.0
    else:
        spins = rng.normal(size=(size**3, 3))
        spins /= np.linalg.norm(spins, axis=1, keepdims=True)
    state = spin_state(spins, size=size)
    initial_positions = state.local.r.copy()
    pair_i, pair_j = simple_cubic_pairs(size)
    exchange = 0.01
    temperature = reduced_temperature * exchange / Constants.kB
    mc = make_mc(
        state,
        FixedPairLandauHeisenberg(
            a=0.0,
            b=0.0,
            J=exchange,
            pair_i=pair_i,
            pair_j=pair_j,
        ),
        SpinRotationMove(theta_max=1.0),
        temperature,
        seed=seed,
    )
    mc.run(180)
    magnetization = []
    energy = []
    m2 = []
    max_length_error = 0.0
    for _ in range(180):
        mc.step()
        current = cp.linalg.norm(state.spin.spins, axis=1)
        max_length_error = max(
            max_length_error, float(cp.max(cp.abs(current - 1.0)))
        )
        vector = cp.mean(state.spin.spins, axis=0)
        squared = float(cp.dot(vector, vector))
        magnetization.append(math.sqrt(squared))
        m2.append(squared)
        energy.append(mc.sampler.current_energy / state.n_global)
    mean_m2 = float(np.mean(m2))
    binder = 1.0 - float(np.mean(np.asarray(m2) ** 2)) / (3.0 * mean_m2**2)
    cp.testing.assert_array_equal(state.local.r, initial_positions)
    return {
        "magnetization": float(np.mean(magnetization)),
        "energy": float(np.mean(energy)),
        "binder": binder,
        "acceptance": mc.acceptance_rate,
        "length_error": max_length_error,
    }


def test_fixed_length_heisenberg_has_reproducible_low_high_temperature_trend():
    low = [run_fixed_heisenberg(3, 0.35, seed) for seed in (13, 29)]
    high = [run_fixed_heisenberg(3, 3.0, seed) for seed in (13, 29)]

    print(f"fixed_heisenberg low={low} high={high}")

    assert np.mean([item["magnetization"] for item in low]) > np.mean(
        [item["magnetization"] for item in high]
    ) + 0.20
    for item in low + high:
        assert item["length_error"] < 2e-12
        assert math.isfinite(item["energy"])
        assert math.isfinite(item["binder"])
        assert 0.0 < item["acceptance"] < 1.0
