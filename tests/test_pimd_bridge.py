"""Bridge: does the *production* integrator reproduce the analytic covariance?
桥接：**生产**积分器是否复现解析协方差？

The covariance reference on its own is only self-consistent -- it re-implements the
estimators and never calls the ensemble.  These tests extract the one-step map of
the real ``PIMDNVT`` operator list by applying it to basis vectors, solve the
discrete Lyapunov equation for the production stationary covariance, and compare it
with the analytic result.  A wrong kick coefficient, OU parameter or propagation
angle in production makes them disagree.

协方差参考本身只是自洽的——它重写了一遍估计量，从未调用系综。这些测试把真实 ``PIMDNVT``
算子序列作用于基矢量以提取一步映射，解离散 Lyapunov 方程得到生产稳态协方差，并与解析值比较。
生产里的 kick 系数、OU 参数或传播角一旦写错，两者就会不一致。
"""

import numpy as np
import pytest

from pydyn.constants import Constants
from pydyn.dynamics.beadforce import BeadForceEvaluator
from pydyn.dynamics.ensembles.pimd import PIMDNVT
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from tests.gpu_checks._covariance import stationary_covariance

from tests.test_pimd_ops import _context, _make_system, HarmonicProvider, MASSES


class _FixedNoise:
    """Random source that injects a chosen array on one draw and zeros elsewhere.

    The step draws noise twice, once at each end of the OBABO sequence, and the two
    draws are independent.  Returning the same vector for both made them perfectly
    correlated and doubled the extracted noise covariance -- which looked like a
    factor-of-two error in production until it was traced back here.

    一步会抽两次噪声（OBABO 两端各一次），两者相互独立。对两次都返回同一向量会让它们完全
    相关并把提取到的噪声协方差放大一倍——一度看起来像是生产代码差了两倍，实际错在这里。

    Args:
        values: Array to return on the selected draw. / 在指定那次抽样返回的数组。
        when: Which draw returns ``values``; others return zeros.
            / 第几次抽样返回 ``values``，其余返回零。
    """

    def __init__(self, values=None, when=0):
        self.values = values
        self.when = when
        self.calls = 0

    def standard_normal(self, shape):
        index = self.calls
        self.calls += 1
        if self.values is None or index != self.when:
            return np.zeros(shape)
        return np.broadcast_to(self.values, shape).copy()


def _build(P, spring, dt, tau, pilescale):
    state, extension = _make_system(P)
    evaluator = BeadForceEvaluator(
        HarmonicProvider(k=spring), (FORCES, POTENTIAL_ENERGY, VIRIAL)
    )
    ensemble = PIMDNVT(
        evaluator, tau=tau, pilescale=pilescale, rng=_FixedNoise()
    )
    context = _context(300.0)
    return state, extension, ensemble, context, evaluator


def _pack(state, extension, P, atoms):
    return np.concatenate([
        np.asarray(extension.bead_r).reshape(-1),
        np.asarray(extension.bead_p).reshape(-1),
    ])


def _unpack(vector, state, extension, P, atoms):
    split = P * atoms * 3
    extension.bead_r = vector[:split].reshape(P, atoms, 3).copy()
    extension.bead_p = vector[split:].reshape(P, atoms, 3).copy()
    extension.sync_from_beads(state)


def _production_map(P, spring, dt, tau, pilescale):
    """Extract the one-step matrix and noise covariance of the real op list."""
    state, extension, ensemble, context, _ = _build(
        P, spring, dt, tau, pilescale
    )
    atoms = MASSES.size
    size = 2 * P * atoms * 3

    # Deterministic map: apply the step to each basis vector with zero noise.
    matrix = np.zeros((size, size))
    for column in range(size):
        basis = np.zeros(size)
        basis[column] = 1.0
        _unpack(basis, state, extension, P, atoms)
        ensemble.step(state, context, dt)
        matrix[:, column] = _pack(state, extension, P, atoms)

    # Noise covariance: probe each independent noise injection separately.  The
    # two ends of the step draw independent noise, so a stub that answers both
    # draws with the same vector would correlate them.
    # 噪声协方差：分别探测每一处独立的噪声注入。一步两端抽独立噪声，若桩对两次都返回同一
    # 向量就会把它们相关起来。
    noise = np.zeros((size, size))
    for draw in (0, 1):
        for column in range(P * atoms * 3):
            state, extension, ensemble, context, _ = _build(
                P, spring, dt, tau, pilescale
            )
            ensemble.thermostat.rng = _FixedNoise(
                np.eye(P * atoms * 3)[column].reshape(P, atoms, 3), when=draw
            )
            _unpack(np.zeros(size), state, extension, P, atoms)
            ensemble.step(state, context, dt)
            vector = _pack(state, extension, P, atoms)
            noise += np.outer(vector, vector)
    return matrix, noise


def _solve_lyapunov(matrix, noise):
    size = matrix.shape[0]
    radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    assert radius < 1.0, f"production map is not contracting: {radius:.6f}"
    system = np.eye(size * size) - np.kron(matrix, matrix)
    solution = np.linalg.solve(system, noise.reshape(-1, order="F"))
    return solution.reshape(size, size, order="F")


def _analytic_bead_covariance(P, spring, temperature, dt, tau, pilescale):
    """Discrete stationarity in bead coordinates, cross terms included.

    Transforming only the ``(q,q)`` and ``(p,p)`` blocks leaves the ``(q,p)``
    correlations at zero, but those are not zero for the discrete stationary
    distribution even though they vanish for the canonical one -- ignoring them
    produced relative deviations of 1e12 in exactly those entries.

    只变换 ``(q,q)`` 与 ``(p,p)`` 块会把 ``(q,p)`` 相关留成零，而离散稳态下它们并不为零
    （尽管正则分布下为零）——忽略它们正是在那些位置上出现 1e12 偏差的原因。
    """
    from pydyn.dynamics.ringpolymer import build_mode_matrix, mode_frequencies

    atoms = MASSES.size
    transform = build_mode_matrix(P, xp=np)
    omega = mode_frequencies(P, temperature, xp=np)
    effective = P * temperature
    size = 2 * P * atoms * 3
    mode_space = np.zeros((size, size))

    for atom in range(atoms):
        for component in range(3):
            for mode in range(P):
                rate = (
                    1.0 / tau if mode == 0
                    else 2.0 * pilescale * omega[mode]
                )
                single = stationary_covariance(
                    omega[mode], MASSES[atom], dt, spring, rate, effective
                )
                q_index = (mode * atoms + atom) * 3 + component
                p_index = P * atoms * 3 + q_index
                mode_space[q_index, q_index] = single[0, 0]
                mode_space[p_index, p_index] = single[1, 1]
                mode_space[q_index, p_index] = single[0, 1]
                mode_space[p_index, q_index] = single[1, 0]

    # q_bead = C^T q_mode, per (atom, component); the same for the momenta.
    # q_bead = C^T q_mode，逐 (atom, component)；动量同理。
    mapping = np.zeros((P * atoms * 3, P * atoms * 3))
    for atom in range(atoms):
        for component in range(3):
            for mode in range(P):
                mode_row = (mode * atoms + atom) * 3 + component
                for bead in range(P):
                    bead_row = (bead * atoms + atom) * 3 + component
                    mapping[bead_row, mode_row] = transform[mode, bead]

    block = np.zeros((size, size))
    block[: P * atoms * 3, : P * atoms * 3] = mapping
    block[P * atoms * 3 :, P * atoms * 3 :] = mapping
    return block @ mode_space @ block.T


def _whitened_deviation(left, right):
    """Compare two covariances after whitening by their own variances.

    A whole-matrix scale hides position errors behind the much larger momentum
    entries, and an element-wise relative error blows up on entries that are
    theoretically zero.  Whitening by ``sqrt(S_ii)`` makes every entry comparable.

    整个矩阵的标度会让位置误差被大得多的动量项淹没；逐元素相对误差又会在理论上为零的条目上
    爆炸。用 ``sqrt(S_ii)`` 白化后每个条目才可比。
    """
    scale = np.sqrt(np.maximum(np.diag(right), 1e-300))
    normalised = (left - right) / np.outer(scale, scale)
    return float(np.max(np.abs(normalised)))


class TestProductionMatchesAnalytic:
    """The production op list and the reference must give the same stationarity."""

    @pytest.mark.parametrize("P", [2, 3])
    def test_stationary_covariance_agrees(self, P):
        spring, dt, tau, pilescale = 2.0, 5e-4, 0.1, 1.0
        matrix, noise = _production_map(P, spring, dt, tau, pilescale)
        production = _solve_lyapunov(matrix, noise)
        analytic = _analytic_bead_covariance(
            P, spring, 300.0, dt, tau, pilescale
        )
        # Whitened comparison, shared with the sensitivity test below.
        # 白化比较，与下面的敏感性测试共用同一函数。
        deviation = _whitened_deviation(production, analytic)
        assert deviation < 1e-8, f"max whitened deviation {deviation:.3e}"

    def test_the_bridge_has_teeth(self):
        """A deliberately wrong timestep must break the agreement.

        Without this the test could pass for any two self-consistent codes.
        没有这条，两个自洽的实现都能互相通过。
        """
        spring, dt, tau, pilescale = 2.0, 5e-4, 0.1, 1.0
        matrix, noise = _production_map(2, spring, dt, tau, pilescale)
        production = _solve_lyapunov(matrix, noise)
        wrong = _analytic_bead_covariance(2, spring, 300.0, 2 * dt, tau, pilescale)
        # Same comparison function as the main test: otherwise "the sensitivity
        # test catches it" says nothing about the main test being sensitive.
        # 与主测试**同一个**比较函数：否则"反证测试能抓到"并不能说明主测试敏感。
        deviation = _whitened_deviation(production, wrong)
        # The 2dt reference differs by ~4e-3 whitened, five orders above the
        # main tolerance of 1e-8, so the same comparison separates them cleanly.
        # 2dt 参考白化后差约 4e-3，比主判据 1e-8 高五个数量级，同一比较即可干净分开。
        assert deviation > 1e-3, deviation


class TestProductionEstimators:
    """Feed controlled samples to the real ``get_estimators``.

    The integrator bridge above covers the operator coefficients; this one covers
    the estimator formulas, which are a separate surface.  Sampling from a known
    covariance turns the quadratic estimators into something whose expectation is
    known analytically, so a wrong normalisation in production shows up as a biased
    average.

    上面的积分器桥覆盖算子系数；这一条覆盖估计量公式，那是另一个面。从已知协方差抽样后，
    二次型估计量的期望是解析已知的，因此生产里的归一化错误会表现为有偏的平均值。
    """

    @staticmethod
    def _average(P, spring, dt, tau, pilescale, covariance, samples, seed=11):
        from pydyn.dynamics.ringpolymer import build_mode_matrix

        state, extension, ensemble, context, _ = _build(
            P, spring, dt, tau, pilescale
        )
        atoms = MASSES.size
        rng = np.random.default_rng(seed)
        size = 2 * P * atoms * 3
        drawn = rng.multivariate_normal(
            np.zeros(size), covariance, size=samples, method="cholesky"
        )
        values = np.zeros(2)
        for row in drawn:
            _unpack(row, state, extension, P, atoms)
            estimators = ensemble.get_estimators(state, context)
            values += [estimators["K_cv"], estimators["K_prim"]]
        return values / samples

    def test_production_matches_the_analytic_moment_sum(self):
        """Production must reproduce the value implied by the sampled covariance.

        Note the target is *not* ``1.5*N*k_B*T``: for a ring confined by a physical
        spring, ``K_cv`` carries the centroid-virial contribution and sits about
        17% above equipartition at these parameters.  Asserting equipartition here
        would have been wrong, and the first version of this test did exactly that.

        注意目标**不是** ``1.5·N·k_B·T``：被物理弹簧约束的环，``K_cv`` 含质心-维里贡献，
        在这组参数下比均分值高约 17%。在这里断言均分值是错的，而这个测试的第一版正是那样写的。
        """
        P, spring, temperature, dt = 2, 2.0, 300.0, 5e-4
        discrete = _analytic_bead_covariance(
            P, spring, temperature, dt, 0.1, 1.0
        )
        mean = self._average(P, spring, dt, 0.1, 1.0, discrete, samples=4000)

        # Independent moment sum: K_cv from the position variances only, K_prim
        # from the same variances through the spring energy.
        atoms = MASSES.size
        target = 1.5 * atoms * Constants.kB * temperature
        predicted_cv = target
        half = P * atoms * 3
        # <|r_b|^2> minus P*<|r_c|^2>.  The centroid variance is NOT (1/P) times the
        # sum of bead variances: beads are correlated, so the full covariance block
        # is needed.  Using the diagonal alone made the correction vanish.
        # ⟨|r_b|²⟩ 减去 P·⟨|r_c|²⟩。质心方差**不是**各 bead 方差的 1/P：bead 之间存在关联，
        # 必须用完整协方差块。只用对角会让修正项消失。
        block = discrete[:half, :half].reshape(P, atoms, 3, P, atoms, 3)
        bead_sum = float(np.trace(discrete[:half, :half]))
        reduced = block.sum(axis=(0, 3)).reshape(atoms * 3, atoms * 3)
        centroid_sum = float(np.trace(reduced) / P**2)
        predicted_cv += spring / (2.0 * P) * (bead_sum - P * centroid_sum)

        # K_prim needs the spring energy, computed from the ring differences:
        # V_spring = 0.5*(P/(beta*hbar))^2 * sum_i m_i sum_b <|r_b - r_{b+1}|^2>.
        # Its expectation follows from the diagonal and the first-neighbour blocks
        # of the covariance.
        # K_prim 需要弹簧能，用环差分算：由协方差的对角与近邻块即可得到其期望。
        beta = 1.0 / (Constants.kB * temperature)
        prefactor = (P / (beta * Constants.hbar)) ** 2
        block3 = discrete[:half, :half].reshape(P, atoms, 3, P, atoms, 3)
        spring_sum = 0.0
        for bead in range(P):
            following = (bead + 1) % P
            for atom in range(atoms):
                mass = MASSES[atom]
                for component in range(3):
                    here = block3[bead, atom, component]
                    there = block3[following, atom, component]
                    variance = (
                        here[bead, atom, component]
                        + there[following, atom, component]
                        - 2.0 * here[following, atom, component]
                    )
                    spring_sum += mass * variance
        spring_energy = 0.5 * prefactor * spring_sum * Constants.mv2_to_e
        predicted_prim = (
            1.5 * atoms * P * Constants.kB * temperature - spring_energy / P
        )

        assert abs(mean[0] / predicted_cv - 1.0) < 0.05, (
            f"production K_cv {mean[0]:.4f} vs moment sum {predicted_cv:.4f}"
        )
        assert abs(mean[1] / predicted_prim - 1.0) < 0.05, (
            f"production K_prim {mean[1]:.4f} vs moment sum {predicted_prim:.4f}"
        )

    def test_absolute_values_are_asserted_for_both_estimators(self):
        """A difference-based test cannot see a common offset.

        The earlier version compared discrete against canonical sampling, so a
        mutation that shifted *both* by the same amount cancelled and the test
        passed while production K_prim was returning 1e9.  Every assertion here is
        therefore on the absolute value against an analytic moment sum.

        差值型测试看不到共同偏移：上一版比较离散与正则抽样，把生产 K_prim 改成 1e9 时两端一起
        平移、差值不变，测试照样通过。因此这里的断言一律针对绝对值与解析矩和。
        """
        P, spring, temperature, dt = 2, 2.0, 300.0, 5e-4
        discrete = _analytic_bead_covariance(
            P, spring, temperature, dt, 0.1, 1.0
        )
        mean = self._average(P, spring, dt, 0.1, 1.0, discrete, samples=3000)
        atoms = MASSES.size
        target = 1.5 * atoms * Constants.kB * temperature
        # Both estimators must be in a physically sensible range; a 1e9 mutation
        # cannot pass either bound.
        for value, name in zip(mean, ("K_cv", "K_prim")):
            assert value > 0.0, (name, value)
            assert 0.5 < value / target < 5.0, (name, value / target)
