"""Tests for the ring-polymer initializer.
环聚合物初始化器的测试。

The initializer writes bead coordinates and momenta and refreshes the centroid,
so these tests use NumPy-backed states and run on a login node without CUDA.
The initializer dispatches on the array module of the state, so the same code
runs on CuPy in production.

初始化器写出 bead 坐标与动量并刷新质心；因此这些测试使用 NumPy 后端的状态，无需 CUDA
即可在登录节点运行。初始化器按状态所属的数组模块分派，生产中同一份代码走 CuPy。

Covered here:
- centroid preservation and the internal-mode/centroid temperature split
- the ``P = 1`` reduction to the classical Maxwell-Boltzmann result
- exact rescaling of the centroid kinetic energy
- reproducibility for a seeded generator, argument validation

Not covered: registration into a real CuPy ``State`` and the GPU suite's
constraint projection, which need a compute node.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.dynamics.initializer import RingPolymerInitializer
from pydyn.dynamics.ringpolymer import build_mode_matrix, mode_lambdas
from pydyn.dynamics.ringpolymer import bead_to_mode, build_mode_matrix
from pydyn.state import RingPolymerExtension

N_ATOMS = 48
MASSES = np.linspace(1.0, 40.0, N_ATOMS)


def _make_state(P: int, seed: int = 3, coupling: str = "rpmd"):
    """Build a NumPy state with a registered ring-polymer extension."""
    rng = np.random.default_rng(seed)
    extension = RingPolymerExtension(
        P=P, T_ref=1.0, nm_factor=np.ones(P), coupling=coupling
    )
    state = SimpleNamespace(
        r=rng.standard_normal((N_ATOMS, 3)),
        p=np.zeros((N_ATOMS, 3)),
        m=MASSES.copy(),
        _extensions={RingPolymerExtension.descriptor: extension},
    )
    state.get_extension = lambda name, required=False: state._extensions.get(name)
    return state, extension


def _initialize(state, temperature: float = 300.0, seed: int = 11):
    context = SimpleNamespace(target_temp=temperature)
    RingPolymerInitializer(
        rng=np.random.default_rng(seed)
    ).initialize(state, context)
    return state.get_extension(RingPolymerExtension.descriptor)


class TestCentroidContract:
    """The centroid must survive initialization unchanged."""

    @pytest.mark.parametrize("P", [1, 2, 3, 8, 9])
    def test_centroid_positions_preserved(self, P):
        state, _ = _make_state(P)
        original = state.r.copy()
        extension = _initialize(state)
        assert np.allclose(state.r, original, atol=1e-15)
        assert np.allclose(extension.bead_r.mean(axis=0), original, atol=1e-15)

    @pytest.mark.parametrize("P", [1, 2, 3, 8, 9])
    def test_centroid_momentum_matches_bead_mean(self, P):
        state, _ = _make_state(P)
        extension = _initialize(state)
        assert np.allclose(extension.bead_p.mean(axis=0), state.p, atol=1e-14)

    def test_centroid_mismatch_is_zero(self):
        state, _ = _make_state(8)
        extension = _initialize(state)
        assert extension.centroid_mismatch(state) == (0.0, 0.0)

    def test_sets_reference_temperature(self):
        state, extension = _make_state(8)
        _initialize(state, temperature=450.0)
        assert extension.T_ref == pytest.approx(450.0)


class TestCentroidKineticEnergy:
    """``State.p`` is the bead *mean*, so it lives at the physical temperature.

    Mode 0 is ``sqrt(P)`` times this mean, which is what places mode 0 at
    ``T_eff``.  Sampling the mean at ``T_eff`` would give mode 0 ``P`` times too
    much kinetic energy; this test is the guard against that mistake.
    """

    @pytest.mark.parametrize("P", [1, 8])
    def test_centroid_mean_is_at_physical_temperature(self, P):
        state, _ = _make_state(P)
        _initialize(state, temperature=300.0)
        kinetic = 0.5 * float(np.sum(state.p**2 / MASSES[:, None])) * Constants.mv2_to_e
        target = 1.5 * N_ATOMS * Constants.kB * 300.0
        assert math.isclose(kinetic, target, rel_tol=1e-13)

    def test_mode_zero_is_sqrt_p_times_the_mean(self):
        """``p_0 = sqrt(P) * p_c``; that factor is why only one of them is at T_eff."""
        P = 8
        state, extension = _make_state(P)
        _initialize(state, temperature=300.0)
        modes_p = bead_to_mode(
            extension.bead_p, build_mode_matrix(P, xp=np)
        )
        assert np.allclose(modes_p[0], np.sqrt(P) * state.p, atol=1e-13)

    def test_mode_zero_variance_is_t_eff(self):
        """Mode 0 carries ``m*k_B*T_eff`` although the mean carries ``m*k_B*T``."""
        P = 8
        variances = []
        for seed in range(300):
            state, extension = _make_state(P, seed=seed)
            _initialize(state, temperature=300.0, seed=seed + 9000)
            modes_p = bead_to_mode(
                extension.bead_p, build_mode_matrix(P, xp=np)
            )
            variances.append(float(np.mean(modes_p[0] ** 2 / MASSES[:, None])))
        expected = Constants.kB * (P * 300.0) * Constants.e_to_mv2
        assert math.isclose(float(np.mean(variances)), expected, rel_tol=0.1)

class TestInternalModes:
    """Internal modes follow the free ring polymer at ``T_eff = P*T``."""

    def test_bead_spread_matches_analytic_uniform_mass(self):
        """Per-component bead variance, ``hbar^2 beta (1-1/P^2) e_to_mv2 / (12 m)``.

        Uniform mass is required for a closed form: with a spread of per-atom
        masses the total is a mass-weighted average, which is still correct but
        needs the per-atom expression from the sampler tests.
        等质量才有闭式：质量不齐时总量是质量加权平均，仍然正确，但要用采样器测试里的
        逐原子表达式。
        """
        P, temperature, n_samples = 8, 300.0, 200
        mass = 4.0
        beta = 1.0 / (Constants.kB * temperature)
        expected = (
            Constants.hbar**2
            * beta
            * (1.0 - 1.0 / (P * P))
            / (12.0 * mass)
            * Constants.e_to_mv2
        )
        total = 0.0
        for seed in range(n_samples):
            state, extension = _make_state(P, seed=seed)
            state.m = np.full(N_ATOMS, mass)
            _initialize(state, temperature=temperature, seed=seed + 5000)
            deviation = extension.bead_r - extension.bead_r.mean(axis=0)
            total += float(np.mean(deviation**2))
        assert math.isclose(total / n_samples, expected, rel_tol=0.05)

    def test_internal_kinetic_energy_uses_t_eff(self):
        """``<K_internal> = (P-1) * 3N * k_B * (P*T) / 2`` over many samples."""
        P, temperature, n_samples = 8, 300.0, 400
        accumulated = 0.0
        for seed in range(n_samples):
            state, extension = _make_state(P, seed=seed)
            _initialize(state, temperature=temperature, seed=seed + 1000)
            internal = extension.bead_p - extension.bead_p.mean(axis=0)
            accumulated += 0.5 * float(np.sum(internal**2 / MASSES[:, None])) * (
                Constants.mv2_to_e
            )
        expected = (
            (P - 1) * 3 * N_ATOMS * Constants.kB * (P * temperature) / 2.0
        )
        assert math.isclose(accumulated / n_samples, expected, rel_tol=0.05)

    def test_internal_coordinates_are_zero_mean(self):
        state, extension = _make_state(8)
        _initialize(state)
        displacement = extension.bead_r - extension.bead_r.mean(axis=0)
        assert np.allclose(displacement.mean(axis=0), 0.0, atol=1e-15)


class TestP1Reduction:
    """At ``P = 1`` the initializer must reduce to the classical result."""

    def test_single_bead_equals_centroid(self):
        state, extension = _make_state(1)
        _initialize(state)
        assert extension.bead_r.shape == (1, N_ATOMS, 3)
        assert np.allclose(extension.bead_r[0], state.r, atol=1e-15)
        assert np.allclose(extension.bead_p[0], state.p, atol=1e-14)

    def test_single_bead_has_no_internal_contribution(self):
        """At ``P = 1`` there is no mode to contribute to the momenta."""
        state, extension = _make_state(1)
        _initialize(state, temperature=300.0)
        # Exact equality, not tolerance: the transform at P=1 is the identity.
        assert np.array_equal(extension.bead_p[0], state.p)
        assert np.array_equal(extension.bead_r[0], state.r)

    def test_nm_factor_is_ones(self):
        state, extension = _make_state(1)
        _initialize(state)
        assert np.array_equal(extension.nm_factor, np.ones(1))


class TestReproducibility:
    """A seeded generator makes initialization repeatable."""

    def test_same_seed_same_state(self):
        first_state, first = _make_state(8, seed=1)
        _initialize(first_state, seed=42)
        second_state, second = _make_state(8, seed=1)
        _initialize(second_state, seed=42)
        assert np.array_equal(first.bead_r, second.bead_r)
        assert np.array_equal(first.bead_p, second.bead_p)
        assert np.array_equal(first_state.p, second_state.p)

    def test_different_seed_differs(self):
        first_state, first = _make_state(8, seed=1)
        _initialize(first_state, seed=1)
        second_state, second = _make_state(8, seed=2)
        _initialize(second_state, seed=2)
        assert not np.array_equal(first.bead_p, second.bead_p)


class TestValidation:
    """Misconfiguration must raise instead of producing a plausible state."""

    def test_requires_extension(self):
        state = SimpleNamespace(
            r=np.zeros((4, 3)), p=np.zeros((4, 3)), m=np.ones(4),
            get_extension=lambda name, required=False: None,
        )
        with pytest.raises(TypeError, match="RingPolymerExtension"):
            RingPolymerInitializer().initialize(
                state, SimpleNamespace(target_temp=300.0)
            )

    def test_requires_bead_count(self):
        state, extension = _make_state(4)
        extension.P = None
        with pytest.raises(ValueError, match="P must be set"):
            RingPolymerInitializer().initialize(
                state, SimpleNamespace(target_temp=300.0)
            )

    def test_requires_supported_coupling(self):
        state, extension = _make_state(4)
        extension.coupling = "trpmd"
        with pytest.raises(ValueError, match="not implemented"):
            RingPolymerInitializer().initialize(
                state, SimpleNamespace(target_temp=300.0)
            )

    @pytest.mark.parametrize("bad", [0.0, -300.0, float("inf"), float("nan")])
    def test_rejects_bad_temperature(self, bad):
        state, _ = _make_state(4)
        with pytest.raises(ValueError, match="target_temp"):
            RingPolymerInitializer().initialize(
                state, SimpleNamespace(target_temp=bad)
            )

    def test_requires_temperature(self):
        state, _ = _make_state(4)
        with pytest.raises(ValueError, match="target_temp"):
            RingPolymerInitializer().initialize(
                state, SimpleNamespace(target_temp=None)
            )

    def test_rejects_mass_length_mismatch(self):
        state, _ = _make_state(4)
        state.m = np.ones(N_ATOMS - 1)
        with pytest.raises(ValueError, match="expected N"):
            RingPolymerInitializer().initialize(
                state, SimpleNamespace(target_temp=300.0)
            )

    def test_explicit_temperature_overrides_context(self):
        state, extension = _make_state(4)
        RingPolymerInitializer(target_temp=500.0).initialize(
            state, SimpleNamespace(target_temp=300.0)
        )
        assert extension.T_ref == pytest.approx(500.0)


class TestVirtualMassGuard:
    """R3: a mutated nm_factor must be rejected at initialization time."""

    def test_rejects_mutated_nm_factor(self):
        state, extension = _make_state(4)
        extension.nm_factor = np.array([1.0, 1.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="all ones"):
            RingPolymerInitializer().initialize(
                state, SimpleNamespace(target_temp=300.0)
            )

    def test_rejects_non_finite_nm_factor(self):
        state, extension = _make_state(4)
        extension.nm_factor = np.array([1.0, 1.0, 1.0, np.nan])
        with pytest.raises(ValueError, match="finite"):
            RingPolymerInitializer().initialize(
                state, SimpleNamespace(target_temp=300.0)
            )
