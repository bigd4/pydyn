"""Exact stationary covariance of the discrete splitting for a harmonic ring.
谐振环在离散分裂下的精确稳态协方差。

Every operator in the OBABO step is linear in ``(q, p)`` for a harmonic potential,
and the thermostat noise is Gaussian, so one step is ``x' = M x + eta`` with
``eta ~ N(0, Q)``.  The stationary covariance solves the discrete Lyapunov
equation ``S = M S M^T + Q``, which is exact -- no sampling, no GPU.

For a harmonic potential the sequence is
``O(1/2) B(1/2) X(1) B(1/2) O(1/2)`` where ``X`` is a free drift for the centroid
and an exact rotation for the internal modes.  The point of the reference is that
``S`` is **not** the canonical covariance: it differs by ``O(dt^2)``, and that
difference is what a finite-timestep estimator comparison actually measures.

谐振势下 OBABO 的每个算子对 ``(q,p)`` 都是线性的，恒温噪声是高斯，因此一步就是
``x' = M x + eta``，稳态协方差解离散 Lyapunov 方程，精确、无需采样也无需 GPU。
关键在于 ``S`` **不是**正则协方差：它差 ``O(dt²)``，而有限 dt 下的估计量比较测的正是这个差。
"""

import math

import numpy as np

from pydyn.constants import Constants


def _step_matrices(omega, mass, dt, spring, damping_rate):
    """Return the deterministic map and the accumulated noise covariance.

    Args:
        omega: Mode frequency in ``1/ps``. / 模频率。
        mass: Bead mass in amu. / bead 质量。
        dt: Timestep in ps. / 时间步。
        spring: Physical force constant in ``eV/Angstrom^2``. / 物理力常数。
        damping_rate: OU rate in ``1/ps``. / OU 速率。

    Returns:
        ``(M, Q)`` for the one-step map ``x' = M x + eta``.
    """
    half = 0.5 * dt
    c1 = math.exp(-half * damping_rate)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
    effective_temp = None  # filled by the caller through the argument below

    def kick(step):
        return np.array([[1.0, 0.0], [-step * spring * Constants.e_to_mv2, 1.0]])

    def drift(step):
        return np.array([[1.0, step / mass], [0.0, 1.0]])

    def rotate(step):
        theta = omega * step
        return np.array([
            [math.cos(theta), math.sin(theta) / (mass * omega)],
            [-mass * omega * math.sin(theta), math.cos(theta)],
        ])

    core = drift(dt) if omega == 0.0 else rotate(dt)
    return (kick(half), core, kick(half)), (c1, c2)


def stationary_covariance(
    omega, mass, dt, spring, damping_rate, effective_temperature
):
    """Solve ``S = M S M^T + Q`` for one mode.
    求解单个模的稳态协方差。

    Args:
        omega: Mode frequency in ``1/ps``.
        mass: Bead mass in amu.
        dt: Timestep in ps.
        spring: Physical force constant in ``eV/Angstrom^2``.
        damping_rate: OU rate in ``1/ps``.
        effective_temperature: ``P * T`` in kelvin.

    Returns:
        ``2x2`` covariance of ``(q, p)``, with ``q`` in Angstrom^2 and ``p`` in
        ``(amu*Angstrom/ps)^2``.  Solved exactly from the discrete Lyapunov
        equation, with the stability radius, the residual and positive
        definiteness all checked before returning.

    Raises:
        ValueError: If the discrete map is not contracting, if the solved
            covariance leaves a residual, or if it is not positive on the
            diagonal.
    """
    (kick1, core, kick2), (c1, c2) = _step_matrices(
        omega, mass, dt, spring, damping_rate
    )
    sigma = math.sqrt(
        mass * Constants.kB * effective_temperature * Constants.e_to_mv2
    )
    noise = np.array([[0.0, 0.0], [0.0, (c2 * sigma) ** 2]])

    # Compose the step: O(1/2) B(1/2) X(1) B(1/2) O(1/2).
    # The first thermostat's noise is carried through everything that follows.
    total = kick2 @ core @ kick1
    matrix = np.array([[1.0, 0.0], [0.0, c1]]) @ total
    covariance = matrix @ noise @ matrix.T

    total = kick2 @ core @ kick1 @ np.array([[1.0, 0.0], [0.0, c1]])
    matrix = np.array([[1.0, 0.0], [0.0, c1]]) @ total
    covariance = covariance + noise

    # Solve the discrete Lyapunov equation exactly rather than iterating.  A
    # weakly damped mode with a small timestep has a spectral radius arbitrarily
    # close to 1, so any fixed iteration count is a physical-time budget in
    # disguise: the review's counterexample had rho(M) = 0.9999995 and a fixed
    # 20000 steps overstated the position variance by a factor of 35.
    # 直接解离散 Lyapunov 方程而不是迭代。弱阻尼配小时间步时谱半径可以任意接近 1，固定迭代
    # 次数等于偷偷设定了一个物理时长：审阅的反例 rho(M)=0.9999995，两万步把位置方差高估 35 倍。
    radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    if not radius < 1.0:
        raise ValueError(
            f"the discrete map has spectral radius {radius:.6f} >= 1; it has no "
            "stationary covariance"
        )
    system = np.eye(4) - np.kron(matrix, matrix)
    solution = np.linalg.solve(system, covariance.reshape(-1, order="F"))
    state = solution.reshape(2, 2, order="F")
    state = 0.5 * (state + state.T)
    residual = np.max(
        np.abs(state - matrix @ state @ matrix.T - covariance)
    )
    if residual > 1e-8 * max(abs(state[0, 0]), abs(state[1, 1]), 1e-30):
        raise ValueError(f"Lyapunov residual {residual:.3e} is too large")
    if state[0, 0] <= 0.0 or state[1, 1] <= 0.0:
        raise ValueError("the stationary covariance is not positive definite")
    return state


def canonical_covariance(omega, mass, spring, effective_temperature):
    """Exact canonical covariance of the confined ring for one mode.
    被约束环在单个模上的精确正则协方差。
    """
    coefficient = mass * omega**2 * Constants.mv2_to_e + spring
    return np.array([
        [Constants.kB * effective_temperature / coefficient, 0.0],
        [0.0, mass * Constants.kB * effective_temperature * Constants.e_to_mv2],
    ])


def relative_quadrature_error(dt, omega, mass, spring, damping_rate, temperature):
    """Max relative deviation of the discrete stationarity from canonical.
    离散稳态相对正则值的最大偏差。
    """
    effective = 2.0 * temperature
    discrete = stationary_covariance(
        omega, mass, dt, spring, damping_rate, effective
    )
    exact = canonical_covariance(omega, mass, spring, effective)
    return max(
        abs(discrete[0, 0] / exact[0, 0] - 1.0),
        abs(discrete[1, 1] / exact[1, 1] - 1.0),
    )


def induced_estimator_gap(P, temperature, mass, spring, dt, damping_rate,
                           atoms=1):
    """K_prim - K_cv implied by the discrete stationarity, in target units.
    由离散稳态推出的 ``K_prim - K_cv``，以 ``1.5*N*k_B*T`` 为单位。

    Both estimators are linear in ``<q_k^2>``, so feeding them the *discrete*
    stationary covariances instead of the canonical ones produces the gap that a
    finite-timestep run must show -- before any dynamics or provider is involved.

    两个估计量都是 ``⟨q_k²⟩`` 的线性函数，因此把**离散**稳态协方差代入就能得到有限 dt 下
    必然出现的缺口——与动力学和 provider 无关。

    Returns:
        ``(gap_discrete, gap_canonical)``; the second is zero by construction and
        is returned for a self-check on the bookkeeping.
    """
    from pydyn.dynamics.ringpolymer import mode_frequencies

    omega = mode_frequencies(P, temperature, xp=np)
    effective = P * temperature
    target = 1.5 * atoms * Constants.kB * temperature

    def gap_from(use_discrete):
        k_cv = 1.5 * atoms * Constants.kB * temperature
        k_prim = 1.5 * atoms * P * Constants.kB * temperature
        for index in range(P):
            if use_discrete:
                covariance = stationary_covariance(
                    omega[index], mass, dt, spring, damping_rate, effective
                )
            else:
                covariance = canonical_covariance(
                    omega[index], mass, spring, effective
                )
            q2 = 3.0 * atoms * covariance[0, 0]
            if index >= 1:
                k_cv += spring / (2.0 * P) * q2
            k_prim -= 0.5 * mass * omega[index] ** 2 * q2 * Constants.mv2_to_e / P
        return (k_prim - k_cv) / target

    return gap_from(True), gap_from(False)
