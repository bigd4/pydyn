"""Tests for the ring-polymer normal-mode utilities.
环聚合物简正模工具的测试。

These run on the CPU with NumPy only, so they execute on a login node without
CUDA.  The functions under test are array-module agnostic; CuPy takes the same
code path in production.
这些测试只用 NumPy 在 CPU 上运行，因此无需 CUDA 即可在登录节点执行。被测函数与
数组模块无关；生产中 CuPy 走同一套代码。

The analytic references are independent of the implementation:

* ``C @ C.T == I`` for every ``P`` (the mode matrix is orthonormal).
* ``lambda_k = 4 sin^2(pi k / P)`` and ``sum_{k>=1} 1/lambda_k = (P^2-1)/12``.
* ``beta*hbar*omega_k = P*sqrt(lambda_k)``.
* Per-component bead variance ``<(r_b - r_c)^2> = hbar^2 beta (1 - 1/P^2) e_to_mv2 / (12 m)``;
  the three-dimensional squared modulus ``<|r_b - r_c|^2>`` is three times this value.
* Harmonic equipartition: ``<V_spring> = <K_modes> = (P-1) * 3N * k_B * (P*T) / 2``.
* ``spring_forces == -grad spring_energy`` by central differences.
"""

import math

import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.dynamics.pimd import ringpolymer as rp

ALL_P = list(range(1, 25))

# A small mixed-mass system; masses in amu.
MASSES = np.array([1.008, 16.0, 12.011])
N_ATOMS = MASSES.size


class TestValidateBeadCount:
    """``validate_bead_count`` accepts any ``P >= 1`` including odd values."""

    @pytest.mark.parametrize("P", [1, 2, 3, 8, 9, 128])
    def test_accepts_positive_integers(self, P):
        assert rp.validate_bead_count(P) == P

    @pytest.mark.parametrize("P", [0, -1, -8])
    def test_rejects_non_positive(self, P):
        with pytest.raises(ValueError):
            rp.validate_bead_count(P)

    @pytest.mark.parametrize("P", [1.5, 2.0, "8", None])
    def test_rejects_non_integers(self, P):
        with pytest.raises(TypeError):
            rp.validate_bead_count(P)

    def test_rejects_bool(self):
        """``True`` is an ``int`` subclass but must not be treated as ``P=1``."""
        with pytest.raises(TypeError):
            rp.validate_bead_count(True)


class TestModeMatrix:
    """The bead->mode transform must be orthonormal for both parities."""

    @pytest.mark.parametrize("P", ALL_P)
    def test_orthonormal(self, P):
        C = rp.build_mode_matrix(P, xp=np)
        assert C.shape == (P, P)
        assert np.allclose(C @ C.T, np.eye(P), atol=1e-14)
        assert np.allclose(C.T @ C, np.eye(P), atol=1e-14)

    @pytest.mark.parametrize("P", ALL_P)
    def test_first_row_is_centroid(self, P):
        C = rp.build_mode_matrix(P, xp=np)
        assert np.allclose(C[0], 1.0 / math.sqrt(P), atol=1e-15)

    @pytest.mark.parametrize("P", ALL_P)
    def test_internal_rows_sum_to_zero(self, P):
        """Orthogonality to the centroid row means every ``k >= 1`` row sums to 0."""
        C = rp.build_mode_matrix(P, xp=np)
        if P > 1:
            assert np.allclose(C[1:].sum(axis=1), 0.0, atol=1e-14)

    def test_even_nyquist_row_alternates(self):
        P = 8
        C = rp.build_mode_matrix(P, xp=np)
        expected = np.array([1.0, -1.0] * (P // 2)) / math.sqrt(P)
        assert np.allclose(C[P // 2], expected, atol=1e-15)

    def test_dtype_is_float64(self):
        C = rp.build_mode_matrix(8, xp=np)
        assert C.dtype == np.float64


class TestLambdas:
    """``lambda_k = 4 sin^2(pi k / P)`` with ``lambda_0 == 0``."""

    @pytest.mark.parametrize("P", ALL_P)
    def test_matches_closed_form(self, P):
        lambdas = rp.mode_lambdas(P, xp=np)
        k = np.arange(P)
        expected = 2.0 - 2.0 * np.cos(2.0 * math.pi * k / P)
        assert np.allclose(lambdas, expected, atol=1e-14)

    @pytest.mark.parametrize("P", ALL_P)
    def test_centroid_mode_is_free(self, P):
        assert rp.mode_lambdas(P, xp=np)[0] == 0.0

    @pytest.mark.parametrize("P", [2, 3, 8, 9, 16, 17])
    def test_reciprocal_sum_identity(self, P):
        """``sum_{k>=1} 1/lambda_k = (P^2 - 1)/12``.

        This identity is what turns the per-mode variances into the bead-spread
        formula used below, so it is checked on its own.
        """
        lambdas = rp.mode_lambdas(P, xp=np)[1:]
        assert math.isclose(
            float(np.sum(1.0 / lambdas)), (P * P - 1) / 12.0, rel_tol=1e-13
        )


class TestFrequencies:
    """``beta*hbar*omega_k = P*sqrt(lambda_k)``."""

    @pytest.mark.parametrize("P", [1, 2, 8, 9, 16])
    @pytest.mark.parametrize("temperature", [50.0, 300.0, 2400.0])
    def test_matches_lambda_relation(self, P, temperature):
        omega = rp.mode_frequencies(P, temperature, xp=np)
        lambdas = rp.mode_lambdas(P, xp=np)
        beta_hbar = Constants.hbar / (Constants.kB * temperature)
        assert np.allclose(beta_hbar * omega, P * np.sqrt(lambdas), atol=1e-12)

    @pytest.mark.parametrize("P", [2, 8, 9])
    def test_centroid_frequency_is_zero(self, P):
        assert rp.mode_frequencies(P, 300.0, xp=np)[0] == 0.0

    def test_rejects_non_positive_temperature(self):
        with pytest.raises(ValueError):
            rp.mode_frequencies(8, 0.0, xp=np)


class TestTransforms:
    """Round trip, centroid preservation and shape handling."""

    @pytest.mark.parametrize("P", [1, 2, 3, 8, 9, 16])
    def test_round_trip_beads(self, P):
        rng = np.random.default_rng(7)
        bead = rng.standard_normal((P, N_ATOMS, 3))
        C = rp.build_mode_matrix(P, xp=np)
        assert np.allclose(rp.mode_to_bead(rp.bead_to_mode(bead, C), C), bead, atol=1e-14)

    @pytest.mark.parametrize("P", [4, 8, 9])
    def test_round_trip_flat(self, P):
        """A ``(P,)`` array must work as well as ``(P, N, 3)``."""
        rng = np.random.default_rng(11)
        flat = rng.standard_normal(P)
        C = rp.build_mode_matrix(P, xp=np)
        assert np.allclose(rp.mode_to_bead(rp.bead_to_mode(flat, C), C), flat, atol=1e-14)

    @pytest.mark.parametrize("P", [1, 2, 3, 8, 9])
    def test_centroid_is_mean(self, P):
        """``mode_0 / sqrt(P)`` must equal the bead mean exactly (to rounding)."""
        rng = np.random.default_rng(13)
        bead = rng.standard_normal((P, N_ATOMS, 3))
        C = rp.build_mode_matrix(P, xp=np)
        modes = rp.bead_to_mode(bead, C)
        assert np.allclose(modes[0] / math.sqrt(P), bead.mean(axis=0), atol=1e-14)

    def test_internal_modes_leave_centroid_unchanged(self):
        """Rotating internal modes does not change the bead mean.

        This is the invariant the design relies on: the centroid is exactly
        preserved by the free-ring propagation.
        """
        P, rng = 8, np.random.default_rng(17)
        C = rp.build_mode_matrix(P, xp=np)
        bead = rng.standard_normal((P, N_ATOMS, 3))
        modes = rp.bead_to_mode(bead, C)
        rotated = modes.copy()
        rotated[1:] = rng.standard_normal((P - 1, N_ATOMS, 3))
        new_bead = rp.mode_to_bead(rotated, C)
        assert np.allclose(new_bead.mean(axis=0), bead.mean(axis=0), atol=1e-14)


class TestSprings:
    """Spring energy, forces and equipartition."""

    def test_energy_matches_explicit_sum(self):
        P, temperature = 8, 300.0
        rng = np.random.default_rng(19)
        modes = rng.standard_normal((P, N_ATOMS, 3)) * 0.1
        modes[0] = 0.0
        omega = rp.mode_frequencies(P, temperature, xp=np)
        expected = 0.0
        for k in range(1, P):
            expected += 0.5 * np.sum(MASSES[:, None] * omega[k] ** 2 * modes[k] ** 2)
        expected *= Constants.mv2_to_e
        assert math.isclose(float(rp.spring_energy(modes, P, temperature, MASSES, xp=np)),
                            float(expected), rel_tol=1e-13)

    def test_centroid_contributes_nothing(self):
        P, temperature = 8, 300.0
        modes = np.zeros((P, N_ATOMS, 3))
        modes[0] = 5.0  # centroid only
        assert float(rp.spring_energy(modes, P, temperature, MASSES, xp=np)) == 0.0
        assert np.allclose(rp.spring_forces(modes, P, temperature, MASSES, xp=np), 0.0)

    def test_forces_are_negative_gradient(self):
        """Central differences of the energy must reproduce the analytic forces."""
        P, temperature, h = 6, 300.0, 1e-6
        rng = np.random.default_rng(23)
        modes = rng.standard_normal((P, N_ATOMS, 3)) * 0.05
        modes[0] = 0.0
        forces = rp.spring_forces(modes, P, temperature, MASSES, xp=np)

        for k in range(1, P):
            for i in range(N_ATOMS):
                for axis in range(3):
                    plus = modes.copy()
                    minus = modes.copy()
                    plus[k, i, axis] += h
                    minus[k, i, axis] -= h
                    numeric = -(
                        float(rp.spring_energy(plus, P, temperature, MASSES, xp=np))
                        - float(rp.spring_energy(minus, P, temperature, MASSES, xp=np))
                    ) / (2.0 * h)
                    assert math.isclose(
                        numeric, float(forces[k, i, axis]), rel_tol=1e-6, abs_tol=1e-12
                    )

    def test_bead_force_transform_round_trip(self):
        """Mode-basis spring forces transform back to bead space consistently."""
        P, temperature = 8, 300.0
        rng = np.random.default_rng(29)
        modes = rng.standard_normal((P, N_ATOMS, 3)) * 0.05
        modes[0] = 0.0
        C = rp.build_mode_matrix(P, xp=np)
        bead_forces = rp.mode_to_bead(
            rp.spring_forces(modes, P, temperature, MASSES, xp=np), C
        )
        # Total force (sum over beads) vanishes: the springs are internal.
        assert np.allclose(bead_forces.sum(axis=0), 0.0, atol=1e-12)


@pytest.fixture(scope="module")
def sampled():
    """Draw a large sample once and reuse it across the statistical tests."""
    P, temperature, n_samples = 8, 300.0, 20_000
    rng = np.random.default_rng(20261108)
    modes_q = np.empty((n_samples, P, N_ATOMS, 3))
    modes_p = np.empty((n_samples, P, N_ATOMS, 3))
    for s in range(n_samples):
        q, p = rp.sample_modes(P, temperature, MASSES, xp=np, rng=rng)
        modes_q[s] = q
        modes_p[s] = p
    return P, temperature, modes_q, modes_p


class TestSampling:
    """Sampling must reproduce the ring-polymer variances in pydyn units."""

    def test_centroid_mode_is_exactly_zero(self, sampled):
        P, _, modes_q, modes_p = sampled
        assert np.all(modes_q[:, 0] == 0.0)
        assert np.all(modes_p[:, 0] == 0.0)

    def test_coordinate_variance(self, sampled):
        """``sigma_q^2 = hbar^2 e_to_mv2 / (m P lambda_k k_B T)``."""
        P, temperature, modes_q, _ = sampled
        lambdas = rp.mode_lambdas(P, xp=np)
        var = np.mean(modes_q**2, axis=(0, 3))  # (P, N)
        for k in range(1, P):
            expected = (
                Constants.hbar**2
                * Constants.e_to_mv2
                / (MASSES * P * lambdas[k] * Constants.kB * temperature)
            )
            assert np.allclose(var[k], expected, rtol=0.03)

    def test_momentum_variance(self, sampled):
        """``sigma_p^2 = m k_B (P T) e_to_mv2``."""
        P, temperature, _, modes_p = sampled
        var = np.mean(modes_p**2, axis=(0, 3))
        expected = MASSES * Constants.kB * (P * temperature) * Constants.e_to_mv2
        for k in range(1, P):
            assert np.allclose(var[k], expected, rtol=0.03)

    def test_momentum_variance_is_mode_independent(self, sampled):
        """The bead mass is ``m``, so every mode sees the same ``T_eff``."""
        P, _, _, modes_p = sampled
        var = np.mean(modes_p**2, axis=(0, 3))
        reference = var[1]
        for k in range(2, P):
            assert np.allclose(var[k], reference, rtol=0.03)

    def test_per_component_variance_matches_analytic(self, sampled):
        """``<(r_b - r_c)^2> = hbar^2 beta (1 - 1/P^2) e_to_mv2 / (12 m)`` per Cartesian component.

        The average below is taken over the Cartesian axes, so it is a
        per-component variance; the three-dimensional squared modulus
        ``<|r_b - r_c|^2>`` would be three times larger.  Keep this convention
        explicit when R_g2 is introduced.
        下面的平均是对三个笛卡尔分量做的，因此得到的是每分量方差；三维平方模
        ``<|r_b - r_c|^2>`` 会大 3 倍。引入 R_g2 时必须明确这一约定。

        This is the R3 check from the design review: it exercises the coordinate
        variance, the reciprocal-lambda sum and the transform in one number.
        """
        P, temperature, modes_q, _ = sampled
        C = rp.build_mode_matrix(P, xp=np)
        deviation = np.empty_like(modes_q)
        for s in range(modes_q.shape[0]):
            bead = rp.mode_to_bead(modes_q[s], C)
            deviation[s] = bead - bead.mean(axis=0)
        measured = np.mean(deviation**2, axis=(0, 1, 3))  # per atom
        beta = 1.0 / (Constants.kB * temperature)
        expected = (
            Constants.hbar**2
            * beta
            * (1.0 - 1.0 / (P * P))
            / (12.0 * MASSES)
            * Constants.e_to_mv2
        )
        assert np.allclose(measured, expected, rtol=0.03)

    def test_equipartition(self, sampled):
        """Harmonic virial: ``<V_spring> = <K_modes> = (P-1) 3N k_B (P T) / 2``."""
        P, temperature, modes_q, modes_p = sampled
        n_samples = modes_q.shape[0]
        spring = np.empty(n_samples)
        kinetic = np.empty(n_samples)
        for s in range(n_samples):
            spring[s] = float(rp.spring_energy(modes_q[s], P, temperature, MASSES, xp=np))
            kinetic[s] = float(rp.mode_kinetic_energy(modes_p[s], MASSES, xp=np))
        expected = (P - 1) * 3 * N_ATOMS * Constants.kB * (P * temperature) / 2.0
        assert math.isclose(float(spring.mean()), expected, rel_tol=0.03)
        assert math.isclose(float(kinetic.mean()), expected, rel_tol=0.03)


def _ring_laplacian(P: int) -> np.ndarray:
    """Cycle-graph Laplacian ``2I - S - S^T`` for ``P`` beads.
    ``P`` 个 bead 的环图拉普拉斯 ``2I - S - S^T``。

    For ``P == 1`` the shift loops onto itself, so ``L == 0`` and the only
    eigenvalue is zero; for ``P == 2`` the two neighbours coincide and
    ``L == [[2, -2], [-2, 2]]``.  Both limits are handled by the same
    construction, which is exactly why the test parametrises them.
    ``P == 1`` 时位移回到自身，``L == 0``，唯一特征值为零；``P == 2`` 时两个邻居重合，
    ``L == [[2, -2], [-2, 2]]``。两种极限由同一构造覆盖，这正是测试要参数化的原因。
    """
    shift = np.zeros((P, P))
    for b in range(P):
        shift[b, (b + 1) % P] = 1.0
    return 2.0 * np.eye(P) - shift - shift.T


class TestRingLaplacian:
    """Independent reference: the bead adjacency matrix diagonalised by ``C``.

    These tests do not reuse :func:`mode_frequencies`.  They construct the ring
    difference operator directly, so a permuted internal-mode row with an
    unchanged ``lambda`` would be caught even though orthogonality and round
    trip still hold.
    这些测试不复用 :func:`mode_frequencies`。它们直接构造环差分算符，因此即使内部模
    的行被错误置换而 ``lambda`` 未同步，也会被抓到——正交性与往返都抓不到这种情况。
    """

    @pytest.mark.parametrize("P", [1, 2, 3, 5, 8, 17, 32])
    def test_diagonalises_laplacian(self, P):
        """``C L C^T == diag(lambda)`` pins the row-to-mode pairing."""
        C = rp.build_mode_matrix(P, xp=np)
        L = _ring_laplacian(P)
        lambdas = rp.mode_lambdas(P, xp=np)
        assert np.allclose(C @ L @ C.T, np.diag(lambdas), atol=1e-13)

    @pytest.mark.parametrize("P", [2, 3, 5, 8, 17])
    def test_ring_difference_energy_matches(self, P):
        """``V_spring == 0.5 * (P/(beta*hbar))^2 * sum m (x_b - x_{b+1})^2``."""
        temperature = 300.0
        rng = np.random.default_rng(41)
        modes = rng.standard_normal((P, N_ATOMS, 3)) * 0.05
        modes[0] = 0.0
        C = rp.build_mode_matrix(P, xp=np)

        bead = rp.mode_to_bead(modes, C)
        difference = bead - np.roll(bead, -1, axis=0)
        prefactor = (P / (Constants.hbar / (Constants.kB * temperature))) ** 2
        expected = (
            0.5 * prefactor * float(np.sum(MASSES[None, :, None] * difference**2))
        ) * Constants.mv2_to_e

        measured = float(rp.spring_energy(modes, P, temperature, MASSES, xp=np))
        assert math.isclose(measured, expected, rel_tol=1e-12)

    @pytest.mark.parametrize("P", [2, 3, 5, 8, 17])
    def test_ring_difference_forces_match(self, P):
        """``F_b == -c (2 x_b - x_{b+1} - x_{b-1})`` in bead space."""
        temperature = 300.0
        rng = np.random.default_rng(43)
        modes = rng.standard_normal((P, N_ATOMS, 3)) * 0.05
        modes[0] = 0.0
        C = rp.build_mode_matrix(P, xp=np)

        bead = rp.mode_to_bead(modes, C)
        prefactor = (P / (Constants.hbar / (Constants.kB * temperature))) ** 2
        expected = (
            -prefactor
            * MASSES[None, :, None]
            * (2.0 * bead - np.roll(bead, -1, axis=0) - np.roll(bead, 1, axis=0))
        ) * Constants.mv2_to_e

        measured = rp.mode_to_bead(
            rp.spring_forces(modes, P, temperature, MASSES, xp=np), C
        )
        assert np.allclose(measured, expected, atol=1e-10)


class TestInvalidInput:
    """Invalid inputs must raise instead of being silently broadcast.
    非法输入必须报错，而不是被静默广播。
    """

    @pytest.mark.parametrize("P,shape", [(1, (8, 2, 3)), (8, (1, 2, 3)), (4, (8, 2, 3))])
    def test_leading_axis_must_equal_p(self, P, shape):
        with pytest.raises(ValueError, match="leading axis"):
            rp.spring_energy(np.ones(shape), P, 300.0, np.ones(2), xp=np)
        with pytest.raises(ValueError, match="leading axis"):
            rp.spring_forces(np.ones(shape), P, 300.0, np.ones(2), xp=np)

    @pytest.mark.parametrize("shape", [(8, 2), (8, 2, 3, 1)])
    def test_rank_must_be_three(self, shape):
        with pytest.raises(ValueError, match="rank 3"):
            rp.spring_energy(np.ones(shape), 8, 300.0, np.ones(2), xp=np)

    def test_mass_length_must_equal_n(self):
        with pytest.raises(ValueError, match="expected N"):
            rp.spring_energy(np.ones((8, 2, 3)), 8, 300.0, np.ones(3), xp=np)

    def test_length_one_mass_vector_is_not_a_scalar(self):
        """A one-element mass vector must not silently act as a scalar."""
        with pytest.raises(ValueError, match="expected N"):
            rp.spring_energy(np.ones((8, 2, 3)), 8, 300.0, np.ones(1), xp=np)

    def test_scalar_mass_still_broadcasts(self):
        energy = rp.spring_energy(np.ones((8, 3, 3)), 8, 300.0, 12.0, xp=np)
        assert float(energy) > 0.0

    @pytest.mark.parametrize("bad", [-1.0, 0.0, float("inf"), float("nan")])
    def test_sample_modes_rejects_bad_mass(self, bad):
        with pytest.raises(ValueError, match="mass must be finite"):
            rp.sample_modes(8, 300.0, np.array([bad]), xp=np)

    def test_sample_modes_rejects_mixed_bad_mass(self):
        with pytest.raises(ValueError, match="strictly positive"):
            rp.sample_modes(8, 300.0, np.array([1.0, -1.0]), xp=np)

    def test_validate_mass_helper(self):
        rp.validate_mass(np.array([1.0, 2.0]), xp=np)
        with pytest.raises(ValueError):
            rp.validate_mass(np.array([1.0, 0.0]), xp=np)

    @pytest.mark.parametrize("bad", [0.0, -300.0, float("inf"), float("nan")])
    def test_rejects_bad_temperature(self, bad):
        for fn in (
            lambda: rp.mode_frequencies(8, bad, xp=np),
            lambda: rp.sample_modes(8, bad, np.ones(2), xp=np),
            lambda: rp.spring_energy(np.ones((8, 2, 3)), 8, bad, np.ones(2), xp=np),
        ):
            with pytest.raises(ValueError, match="temperature"):
                fn()

    def test_opt_in_mass_check_on_hot_path(self):
        """``check_mass=True`` catches a negative mass on the hot path too."""
        with pytest.raises(ValueError, match="strictly positive"):
            rp.spring_energy(
                np.ones((8, 2, 3)), 8, 300.0, np.array([-1.0, 1.0]),
                xp=np, check_mass=True,
            )


class TestP1Degeneracy:
    """``P == 1`` must collapse to the classical single-bead case."""

    def test_mode_matrix_is_identity(self):
        assert np.allclose(rp.build_mode_matrix(1, xp=np), [[1.0]])

    def test_no_spring(self):
        assert np.array_equal(rp.mode_lambdas(1, xp=np), np.zeros(1))
        assert np.array_equal(rp.mode_frequencies(1, 300.0, xp=np), np.zeros(1))

    def test_transform_is_identity(self):
        bead = np.arange(6.0).reshape(1, 2, 3)
        C = rp.build_mode_matrix(1, xp=np)
        assert np.array_equal(rp.bead_to_mode(bead, C), bead)
        assert np.array_equal(rp.mode_to_bead(bead, C), bead)

    def test_sampling_returns_zero_modes(self):
        rng = np.random.default_rng(3)
        q, p = rp.sample_modes(1, 300.0, MASSES, xp=np, rng=rng)
        assert q.shape == (1, N_ATOMS, 3)
        assert np.all(q == 0.0) and np.all(p == 0.0)

    def test_spring_energy_is_zero(self):
        modes = np.ones((1, N_ATOMS, 3))
        assert float(rp.spring_energy(modes, 1, 300.0, MASSES, xp=np)) == 0.0
        assert np.all(rp.spring_forces(modes, 1, 300.0, MASSES, xp=np) == 0.0)


class TestUnits:
    """A sanity band on absolute magnitudes, in Angstrom and amu*Angstrom/ps."""

    def test_coordinate_scale_is_physical(self):
        """Light hydrogen at room temperature delocalises by ~0.1 Angstrom.

        A missing ``e_to_mv2`` would be off by ``sqrt(e_to_mv2) ~ 98``, so this
        coarse band already catches the unit error.
        """
        q, _ = rp.sample_modes(16, 300.0, np.array([1.008]), xp=np,
                               rng=np.random.default_rng(31))
        spread = float(np.sqrt(np.mean((q[1:] ** 2))))
        assert 0.02 < spread < 1.0

    def test_momentum_scale_is_physical(self):
        """``sqrt(<p^2>)`` for hydrogen at 300 K is a few amu*Angstrom/ps."""
        _, p = rp.sample_modes(8, 300.0, np.array([1.008]), xp=np,
                               rng=np.random.default_rng(37))
        rms = float(np.sqrt(np.mean(p[1:] ** 2)))
        assert 1.0 < rms < 100.0


class TestComponentCount:
    """The Cartesian axis must be exactly 3; 2 or 4 components are not modes."""

    @pytest.mark.parametrize("last", [2, 4])
    def test_rejects_wrong_last_axis(self, last):
        modes = np.zeros((4, N_ATOMS, last))
        for call in (
            lambda: rp.spring_energy(modes, 4, 300.0, MASSES, xp=np),
            lambda: rp.spring_forces(modes, 4, 300.0, MASSES, xp=np),
            lambda: rp.mode_kinetic_energy(modes, MASSES, xp=np),
        ):
            with pytest.raises(ValueError, match="last axis is|shape"):
                call()

    def test_accepts_three_components(self):
        modes = np.zeros((4, N_ATOMS, 3))
        assert float(rp.spring_energy(modes, 4, 300.0, MASSES, xp=np)) == 0.0
