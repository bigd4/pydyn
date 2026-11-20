"""Ring-polymer normal-mode utilities for path-integral molecular dynamics.
路径积分分子动力学的环聚合物简正模工具。

These are **pure, stateless functions**: no ``State`` dependency, no force
routing, no ensemble logic.  They accept both NumPy and CuPy arrays so that the
same formulas can be verified on a CPU-only login node, while production paths
pass CuPy arrays and stay on the device.

这些是**纯函数**：不依赖 ``State``，不涉及力路由与系综逻辑。同时接受 NumPy 与
CuPy 数组，因此同一套公式既能在无 GPU 的登录节点验证，也能在生产路径上直接留在
设备上。

Units follow the rest of pydyn: length Angstrom, mass amu, time ps, energy eV.
Momenta therefore live in ``amu*Angstrom/ps`` while energies live in eV, so
several formulas need ``Constants.e_to_mv2``.  Every conversion is called out
explicitly at the point where it appears.

单位沿用 pydyn 其余部分：长度 Å、质量 amu、时间 ps、能量 eV。动量因此是
``amu*Å/ps``，而能量是 eV，多个公式需要 ``Constants.e_to_mv2``；每处换算都在
出现处显式标注。

Conventions / 约定
------------------
* Bead mass is the physical mass ``m`` (not ``m/P``), the internal-mode
  thermostat target is ``T_eff = P*T``, and the spring frequency is
  ``omega_k = P*sqrt(lambda_k)/(beta*hbar)``.
  每个 bead 的质量是物理质量 ``m``（不是 ``m/P``），内部模的恒温目标是
  ``T_eff = P*T``，弹簧频率是 ``omega_k = P*sqrt(lambda_k)/(beta*hbar)``。
* ``lambda_k = 4*sin^2(pi*k/P)`` so ``lambda_0 == 0``: the centroid has no
  spring.  The centroid itself is stored in ``State``, never as mode 0.
  ``lambda_k = 4*sin^2(pi*k/P)``，因此 ``lambda_0 == 0``：质心没有弹簧。质心本身
  存在 ``State`` 里，不作为第 0 模参与内部模运算。
* The mode matrix ``C`` is orthonormal (``C @ C.T == I``), so
  ``mean(bead) == mode_0 / sqrt(P)`` exactly.
  模矩阵 ``C`` 是正交的（``C @ C.T == I``），因此 ``mean(bead) == mode_0/sqrt(P)``
  严格成立。
"""

from __future__ import annotations

import math
from typing import Any, Optional

import cupy as cp
import numpy as np

from pydyn.constants import Constants

__all__ = [
    "build_mode_matrix",
    "mode_lambdas",
    "mode_frequencies",
    "bead_to_mode",
    "mode_to_bead",
    "spring_energy",
    "spring_forces",
    "mode_kinetic_energy",
    "sample_modes",
    "validate_bead_count",
    "validate_mass",
]


def _array_module(*arrays: Any) -> Any:
    """Return the array module owning the given arrays (CuPy if any is CuPy).
    返回这些数组所属的数组模块（只要有一个是 CuPy 就返回 CuPy）。

    Args:
        *arrays: Arrays to inspect.
            / 要检查的数组。

    Returns:
        ``cupy`` if any input is a CuPy array, otherwise ``numpy``.
        / 只要有一个输入是 CuPy 数组就返回 ``cupy``，否则返回 ``numpy``。
    """
    for array in arrays:
        if array is not None and type(array).__module__.split(".")[0] == "cupy":
            return cp
    return np


def validate_bead_count(P: Any) -> int:
    """Validate and normalise the number of beads.
    校验并规范化 bead 数。

    Any ``P >= 1`` is accepted, including odd values: the orthonormal mode
    matrix is well defined for both parities.
    接受任意 ``P >= 1``，包括奇数：正交模矩阵对奇偶都成立。

    Args:
        P: Number of beads.
            / bead 数。

    Returns:
        ``P`` as a plain ``int``.

    Raises:
        TypeError: If ``P`` is not an integer.
        ValueError: If ``P < 1``.
    """
    if isinstance(P, bool) or not isinstance(P, (int, np.integer)):
        raise TypeError(f"P must be an integer, got {type(P).__name__}")
    P = int(P)
    if P < 1:
        raise ValueError(f"P must be >= 1, got {P}")
    return P


def build_mode_matrix(P: int, *, xp: Any = cp) -> Any:
    """Build the orthonormal bead->mode transform matrix.
    构建 bead -> 简正模的正交变换矩阵。

    Rows are orthonormal.  Row 0 is the centroid ``1/sqrt(P)``; the remaining
    rows are cosine, alternating and sine blocks chosen so that every row is
    orthonormal for both even and odd ``P``.
    各行正交。第 0 行是质心 ``1/sqrt(P)``；其余行按余弦、交替、正弦分块，使得
    奇偶 ``P`` 都满足正交性。

    The matrix is evaluated in NumPy float64 and then moved to ``xp``.  This is
    deliberate: the coefficients become bit-identical on every device, which
    keeps restart and cross-device comparisons reproducible.  The transfer is
    ``P*P`` float64 (128 KB at ``P = 128``) and happens once per run.
    矩阵在 NumPy float64 中求值后再转到 ``xp``。这是刻意的：系数在每个设备上逐位
    相同，便于 restart 与跨设备比较。传输量是 ``P*P`` 个 float64（``P = 128`` 时
    128 KB），每轮只发生一次。

    Args:
        P: Number of beads, ``P >= 1``.
            / bead 数，``P >= 1``。
        xp: Target array module (``cupy`` or ``numpy``).
            / 目标数组模块（``cupy`` 或 ``numpy``）。

    Returns:
        Array of shape ``(P, P)`` in ``xp``.
    """
    P = validate_bead_count(P)
    rows = np.zeros((P, P), dtype=np.float64)
    bead_index = np.arange(P, dtype=np.float64)
    bead_int = np.arange(P, dtype=np.int64)

    rows[0, :] = 1.0 / math.sqrt(P)
    if P == 1:
        return xp.asarray(rows)

    def _phase(row_index: int) -> np.ndarray:
        """Angle ``2*pi*k*b/P`` reduced modulo ``2*pi`` with an exact integer product.

        Reducing ``k*b`` modulo ``P`` before the division keeps the angle inside
        ``[0, 2*pi)``.  Without it the argument reaches hundreds of radians and
        the trigonometric argument reduction error (~1e-15 per entry) accumulates
        into row sums of ~1e-14, which breaks the orthogonality budget.
        先把 ``k*b`` 对 ``P`` 取模再除以 ``P``，角度就落在 ``[0, 2*pi)``。否则参数可达
        数百弧度，三角函数参数归约误差（每项约 1e-15）会累积到 1e-14，超出正交性预算。
        """
        return 2.0 * math.pi * ((row_index * bead_int) % P) / P

    # Cosine block: k = 1 .. ceil(P/2) - 1 (excludes the Nyquist row).
    k_cos_end = (P + 1) // 2
    for k in range(1, k_cos_end):
        rows[k, :] = math.sqrt(2.0 / P) * np.cos(_phase(k))

    # Nyquist row, only for even P.
    if P % 2 == 0:
        rows[P // 2, :] = ((-1.0) ** bead_index) / math.sqrt(P)

    # Sine block fills the remaining rows.  For even P the Nyquist row already
    # occupies index k_cos_end, so the sine block starts one row later; for odd
    # P there is no Nyquist row and the sine block starts at k_cos_end.
    # 正弦块填充剩余行。偶数 P 时 Nyquist 行已占用下标 k_cos_end，正弦块因此后移
    # 一行；奇数 P 没有 Nyquist 行，正弦块直接从 k_cos_end 开始。
    sine_start = k_cos_end + 1 if P % 2 == 0 else k_cos_end
    for k in range(sine_start, P):
        rows[k, :] = math.sqrt(2.0 / P) * np.sin(_phase(k))

    return xp.asarray(rows)


def mode_lambdas(P: int, *, xp: Any = cp) -> Any:
    """Return ``lambda_k = 4*sin^2(pi*k/P)`` for ``k = 0 .. P-1``.
    返回 ``k = 0 .. P-1`` 的 ``lambda_k = 4*sin^2(pi*k/P)``。

    ``lambda_0 == 0``: the centroid carries no spring.  For ``P == 1`` the
    result is ``[0.0]``.
    ``lambda_0 == 0``：质心没有弹簧。``P == 1`` 时结果是 ``[0.0]``。

    Args:
        P: Number of beads.
            / bead 数。
        xp: Target array module.
            / 目标数组模块。

    Returns:
        Array of shape ``(P,)``.
    """
    P = validate_bead_count(P)
    k = np.arange(P, dtype=np.float64)
    values = 4.0 * np.sin(math.pi * k / P) ** 2
    if P > 1:
        values[0] = 0.0
    return xp.asarray(values)


def mode_frequencies(P: int, temperature: float, *, xp: Any = cp) -> Any:
    """Return the ring-polymer spring frequencies ``omega_k`` in ``1/ps``.
    返回环聚合物弹簧频率 ``omega_k``，单位 ``1/ps``。

    ``omega_k = P*k_B*T*sqrt(lambda_k)/hbar``, i.e. ``P*sqrt(lambda_k)/(beta*hbar)``
    with ``beta = 1/(k_B*T)``.  ``omega_0 == 0``.
    ``omega_k = P*k_B*T*sqrt(lambda_k)/hbar``，也就是 ``P*sqrt(lambda_k)/(beta*hbar)``，
    其中 ``beta = 1/(k_B*T)``。``omega_0 == 0``。

    Args:
        P: Number of beads.
            / bead 数。
        temperature: Physical temperature in kelvin, strictly positive.
            / 物理温度（K），必须严格为正。
        xp: Target array module.
            / 目标数组模块。

    Returns:
        Array of shape ``(P,)`` in ``1/ps``.
    """
    P = validate_bead_count(P)
    temperature = _validate_temperature(temperature)
    lambdas = mode_lambdas(P, xp=np)
    frequencies = (P * Constants.kB * temperature / Constants.hbar) * np.sqrt(
        lambdas
    )
    frequencies[0] = 0.0
    return xp.asarray(frequencies)


def bead_to_mode(bead: Any, mode_matrix: Any) -> Any:
    """Transform bead-basis data to the normal-mode basis.
    把 bead 基矢的数据变换到简正模基矢。

    Applies ``C`` along the leading (bead) axis, so both ``(P,)`` and
    ``(P, N, 3)`` inputs work.  This is a single matrix multiply, not a
    per-atom loop and not an FFT.
    沿首轴（bead 轴）左乘 ``C``，因此 ``(P,)`` 与 ``(P, N, 3)`` 都适用。这是一次
    矩阵乘法，不是逐原子循环，也不是 FFT。

    Args:
        bead: Array whose first axis has length ``P``.
            / 首轴长度为 ``P`` 的数组。
        mode_matrix: Output of :func:`build_mode_matrix`, shape ``(P, P)``.
            / :func:`build_mode_matrix` 的输出，形状 ``(P, P)``。

    Returns:
        Array with the same shape as ``bead``.
    """
    xp = _array_module(bead, mode_matrix)
    return xp.tensordot(mode_matrix, bead, axes=([1], [0]))


def mode_to_bead(modes: Any, mode_matrix: Any) -> Any:
    """Transform normal-mode data back to the bead basis.
    把简正模基矢的数据变换回 bead 基矢。

    Inverse of :func:`bead_to_mode`: because ``C`` is orthonormal the inverse is
    the transpose, so no explicit ``linalg.inv`` is ever needed.
    :func:`bead_to_mode` 的逆：``C`` 正交，逆即转置，永远不需要 ``linalg.inv``。

    Args:
        modes: Array whose first axis has length ``P``.
            / 首轴长度为 ``P`` 的数组。
        mode_matrix: Output of :func:`build_mode_matrix`.
            / :func:`build_mode_matrix` 的输出。

    Returns:
        Array with the same shape as ``modes``.
    """
    xp = _array_module(modes, mode_matrix)
    return xp.tensordot(mode_matrix.T, modes, axes=([1], [0]))


def _validate_temperature(temperature: float) -> float:
    """Validate a physical temperature: finite and strictly positive.
    校验物理温度：有限且严格为正。

    Rejects ``inf`` and ``nan`` as well as non-positive values; an infinite
    temperature would silently produce infinite frequencies and zero spring
    masses downstream.
    同时拒绝 ``inf`` 与 ``nan``：无限温度会静默产生无限频率与零弹簧质量。

    Args:
        temperature: Candidate temperature in kelvin.
            / 候选温度（K）。

    Returns:
        The temperature as a plain ``float``.

    Raises:
        TypeError: If ``temperature`` is not a real number.
        ValueError: If ``temperature`` is not finite and positive.
    """
    if isinstance(temperature, bool) or not isinstance(
        temperature, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"temperature must be a real number, got {type(temperature).__name__}")
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    return temperature


def _validate_modes(modes: Any, P: int, *, name: str = "modes") -> None:
    """Validate that mode-basis data has shape ``(P, N, 3)``.
    校验模基数据形状为 ``(P, N, 3)``。

    Shape checks read host-side metadata only, so they never force a device
    synchronisation.  They exist because NumPy/CuPy broadcasting would
    otherwise accept a mismatched leading axis silently: e.g. ``P=1`` with an
    ``(8, N, 3)`` array returns a spring energy of exactly zero instead of
    raising.
    形状检查只读主机侧元数据，不会触发设备同步。它们的存在是因为 NumPy/CuPy 的广播会
    静默接受不匹配的首轴：例如 ``P=1`` 配 ``(8, N, 3)`` 数组会返回恰好为零的弹簧能，
    而不是报错。

    Args:
        modes: Candidate array.
            / 候选数组。
        P: Expected number of beads.
            / 期望的 bead 数。
        name: Parameter name used in the error message.
            / 错误信息中使用的参数名。

    Raises:
        ValueError: If the rank or leading axis does not match.
    """
    ndim = getattr(modes, "ndim", None)
    if ndim != 3:
        raise ValueError(f"{name} must be rank 3 (P, N, 3), got rank {ndim}")
    if int(modes.shape[0]) != int(P):
        raise ValueError(
            f"{name} leading axis is {int(modes.shape[0])}, expected P={int(P)}"
        )
    # Without this a (P, N, 2) or (P, N, 4) array is accepted and the spring
    # energy silently sums the wrong number of components.
    # 缺这一条时 (P, N, 2) 或 (P, N, 4) 会被接受，弹簧能会静默累加错误的分量数。
    if int(modes.shape[-1]) != 3:
        raise ValueError(
            f"{name} last axis is {int(modes.shape[-1])}, expected 3 Cartesian "
            "components"
        )


def kinetic_primitive(
    P: int, temperature: float, n_atoms: int, spring: float
) -> float:
    """Primitive kinetic-energy estimator, in eV.
    原始（primitive）动能估计量，单位 eV。

    ``K_prim = 1.5*N*P*k_B*T - V_spring/P``.  The ``N*P`` factor is deliberate:
    this estimator is built from the bead momenta, of which there are ``N*P``
    components, and the spring term is subtracted with the ``1/P`` that the
    design fixes.

    ``K_prim = 1.5*N*P*k_B*T - V_spring/P``。``N*P`` 是刻意的：该估计量由 bead 动量构成，
    共 ``N*P`` 个分量；弹簧项按设计以 ``1/P`` 扣除。

    Args:
        P: Number of beads. / bead 数。
        temperature: Physical temperature in kelvin. / 物理温度（K）。
        n_atoms: Number of atoms. / 原子数。
        spring: Spring energy ``V_spring`` in eV. / 弹簧能（eV）。

    Returns:
        The estimator in eV. / 估计量，单位 eV。
    """
    P = validate_bead_count(P)
    temperature = _validate_temperature(temperature)
    return 1.5 * n_atoms * P * Constants.kB * temperature - spring / P


def kinetic_virial(P: int, virial_sum: float) -> float:
    """Virial kinetic-energy estimator, in eV.
    维里动能估计量，单位 eV。

    ``K_vir = -(1/(2P)) * sum_b r_b . f_b``.

    Args:
        P: Number of beads. / bead 数。
        virial_sum: ``sum_b r_b . f_b`` in eV. / ``sum_b r_b·f_b``，单位 eV。

    Returns:
        The estimator in eV. / 估计量，单位 eV。
    """
    P = validate_bead_count(P)
    return -0.5 * virial_sum / P


def kinetic_cv(P: int, temperature: float, n_atoms: int, centroid_virial: float) -> float:
    """Centroid-virial kinetic-energy estimator, in eV.
    质心-维里动能估计量，单位 eV。

    ``K_cv = 1.5*N*k_B*T - (1/(2P)) * sum_b (r_b - r_c) . f_b``.  This is the
    physical kinetic energy: the ``N`` (not ``N*P``) prefactor is what makes it
    the estimator recommended for production, and it has the smallest variance
    of the three.

    ``K_cv = 1.5*N*k_B*T - (1/(2P)) * Σ_b (r_b - r_c)·f_b``。这是物理动能：前缀是 ``N``
    （不是 ``N*P``），也是三个里方差最小、推荐用于生产的估计量。

    Args:
        P: Number of beads. / bead 数。
        temperature: Physical temperature in kelvin. / 物理温度（K）。
        n_atoms: Number of atoms. / 原子数。
        centroid_virial: ``sum_b (r_b - r_c) . f_b`` in eV.
            / ``Σ_b (r_b − r_c)·f_b``，单位 eV。

    Returns:
        The estimator in eV. / 估计量，单位 eV。
    """
    P = validate_bead_count(P)
    temperature = _validate_temperature(temperature)
    return 1.5 * n_atoms * Constants.kB * temperature - 0.5 * centroid_virial / P


def stress_cv(
    volume: Any,
    kinetic_tensor: Any,
    centroid_virial_tensor: Any,
    bead_virial_sum: Any,
    P: int,
) -> Any:
    """Centroid-virial stress tensor in eV/Angstrom^3.
    质心-维里应力张量，单位 eV/Å³。

    ``sigma_cv = (K_tensor - G/P + W/P) / V`` where ``K_tensor = sum_i p_i (x)
    p_i / m_i`` **is already the kinetic virial** (its trace is ``2*K_c``), ``G =
    sum_b (r_b - r_c)(x)f_b`` and ``W = sum_b vir_b``.  The trace gives ``3*P_cv``,
    the form the design records as ``3*V*P_cv = 2*K_c - (1/P) sum (r-r_c).f +
    (1/P) sum vir_b``.

    ``sigma_cv = (K_tensor - G/P + W/P)/V``，其中 ``K_tensor = Σ_i p_i⊗p_i/m_i``
    **本身就是动能维里**（迹为 ``2*K_c``），``G``、``W`` 如上。其迹给出 ``3*P_cv``，与设计
    记录的 ``3*V*P_cv = 2*K_c - (1/P)Σ(r-r_c)·f + (1/P)Σvir_b`` 一致。

    .. warning::
       ``kinetic_tensor`` must be the kinetic virial, not half of it.  Passing
       ``0.5*sum p (x) p / m`` and multiplying by two here would look equivalent
       but doubles the kinetic contribution as soon as the two conventions drift
       apart.

       ``kinetic_tensor`` 必须传动能维里而不是它的一半。传 ``0.5·Σp⊗p/m`` 再在这里乘 2
       看似等价，但两处约定一旦漂移就会把动能项翻倍。

    At ``P = 1`` the ``G`` term vanishes and the expression reduces exactly to
    ``(vir + kinetic_virial)/V``, which is what the existing classical path
    computes; that identity is the strongest available check on the
    normalisation and on the sign of ``vir_b``.

    ``P = 1`` 时 ``G`` 项为零，表达式精确退化为 ``(vir + kinetic_virial)/V``，正是现有经典路径
    所算的量；这条恒等式是检验归一化与 ``vir_b`` 符号的最强手段。

    Args:
        volume: Cell volume in Angstrom^3. / 盒子体积（Å³）。
        kinetic_tensor: Centroid kinetic tensor in eV. / 质心动能张量（eV）。
        centroid_virial_tensor: ``G`` in eV. / ``G``，单位 eV。
        bead_virial_sum: ``W`` in eV. / ``W``，单位 eV。
        P: Number of beads. / bead 数。

    Returns:
        A ``(3, 3)`` tensor in eV/Angstrom^3.
    """
    P = validate_bead_count(P)
    return (
        kinetic_tensor - centroid_virial_tensor / P + bead_virial_sum / P
    ) / volume


def _broadcast_mass(
    mass: Any, xp: Any, n_atoms: Optional[int] = None, *, check_values: bool = False
) -> Any:
    """Reshape a per-atom mass array to broadcast against ``(P, N, 3)``.
    把逐原子质量数组整形，使其能与 ``(P, N, 3)`` 广播。

    A rank-0 input is a scalar and is broadcast to every atom.  A rank-1 input
    must have length ``N``; a length-1 vector is **not** treated as a scalar, so
    a mistaken per-atom array is reported instead of silently broadcast.
    rank-0 输入是标量，会广播到所有原子。rank-1 输入长度必须为 ``N``；长度为 1 的
    向量**不**被当作标量，这样写错的逐原子数组会报错而不是被静默广播。

    Value checks (``finite`` and strictly positive) cost a device reduction and
    therefore a synchronisation on CuPy; they are opt-in and belong at a clear
    validation boundary such as :func:`sample_modes` or :func:`validate_mass`.
    数值检查（有限且严格为正）在 CuPy 上需要一次设备归约，也就是一次同步；因此它是
    可选的，应放在明确的校验边界（如 :func:`sample_modes` 或 :func:`validate_mass`）。

    Args:
        mass: Scalar or shape ``(N,)``.
            / 标量或形状 ``(N,)``。
        xp: Array module.
        n_atoms: Expected atom count, checked when given.
            / 期望的原子数，给定时会检查。
        check_values: Whether to verify finiteness and positivity.
            / 是否校验有限性与正性。

    Returns:
        Shape ``(1, N, 1)`` or ``(1, 1, 1)``.
    """
    mass = xp.asarray(mass)
    if mass.ndim == 0:
        if check_values and not (bool(xp.isfinite(mass)) and bool(mass > 0)):
            raise ValueError(f"mass must be finite and > 0, got {mass}")
    elif mass.ndim == 1:
        if n_atoms is not None and int(mass.shape[0]) != int(n_atoms):
            raise ValueError(
                f"mass length is {int(mass.shape[0])}, expected N={int(n_atoms)}"
            )
        if check_values and not bool(xp.all(xp.isfinite(mass) & (mass > 0))):
            raise ValueError(
                "mass must be finite and strictly positive for every atom"
            )
    else:
        raise ValueError(f"mass must be scalar or (N,), got shape {mass.shape}")

    if mass.ndim == 0:
        return mass.reshape(1, 1, 1)
    return mass.reshape(1, mass.shape[0], 1)


def validate_mass(mass: Any, *, xp: Any = cp, n_atoms: Optional[int] = None) -> None:
    """Validate a per-atom mass array at a configuration boundary.
    在配置边界校验逐原子质量数组。

    Call this once when the mass array is set up rather than on every hot-path
    evaluation: the value check needs a device reduction, hence a CuPy
    synchronisation.
    在设置质量数组时调用一次，而不是在每条热路径上调用：数值检查需要一次设备归约，
    也就需要一次 CuPy 同步。

    Args:
        mass: Scalar or shape ``(N,)``, in amu.
            / 标量或形状 ``(N,)``，单位 amu。
        xp: Array module.
        n_atoms: Expected atom count, checked when given.
            / 期望的原子数，给定时会检查。

    Raises:
        ValueError: If the mass is non-finite, non-positive, or the wrong shape.
    """
    _broadcast_mass(mass, xp, n_atoms, check_values=True)


def spring_energy(
    modes: Any,
    P: int,
    temperature: float,
    mass: Any,
    *,
    xp: Any = None,
    check_mass: bool = False,
) -> Any:
    """Harmonic spring energy of the internal modes, in eV.
    内部模的谐振弹簧能，单位 eV。

    ``V_spring = sum_{k>=1} 0.5 * m * omega_k^2 * q_k^2``.  Mode 0 is skipped:
    the centroid has no spring.

    Unit chain / 单位链: ``m*omega^2*q^2`` is ``amu/ps^2 * Angstrom^2`` =
    ``amu*Angstrom^2/ps^2``, converted to eV with ``Constants.mv2_to_e``.
    ``m*omega^2*q^2`` 是 ``amu/ps^2 * Å^2``，即 ``amu*Å^2/ps^2``，用
    ``Constants.mv2_to_e`` 换算成 eV。

    Args:
        modes: Mode-basis coordinates, shape ``(P, N, 3)``; mode 0 should be
            zero but is ignored either way.
            / 模基坐标，形状 ``(P, N, 3)``；第 0 模应为 0，无论如何都会被忽略。
        P: Number of beads.
            / bead 数。
        temperature: Physical temperature in kelvin.
            / 物理温度（K）。
        mass: Per-atom mass ``(N,)`` or scalar, in amu.
            / 逐原子质量 ``(N,)`` 或标量，单位 amu。

    Returns:
        Scalar energy in eV.
    """
    xp = xp if xp is not None else _array_module(modes, mass)
    P = validate_bead_count(P)
    _validate_modes(modes, P)
    frequencies = mode_frequencies(P, temperature, xp=xp)
    mass_b = _broadcast_mass(
        mass, xp, n_atoms=modes.shape[1], check_values=check_mass
    )
    square = (mass_b * modes**2).sum(axis=(1, 2))
    total = 0.5 * (frequencies**2 * square).sum()
    return total * Constants.mv2_to_e


def spring_forces(
    modes: Any,
    P: int,
    temperature: float,
    mass: Any,
    *,
    xp: Any = None,
    check_mass: bool = False,
) -> Any:
    """Spring forces in the mode basis, in eV/Angstrom.
    模基下的弹簧力，单位 eV/Å。

    ``F_k = -m * omega_k^2 * q_k`` for ``k >= 1`` and ``F_0 = 0``.  These are
    the exact analytic forces of :func:`spring_energy`; no finite differences
    and no transform of the physical force are needed.

    Unit chain / 单位链: ``m*omega^2*q`` is ``amu*Angstrom/ps^2``, converted to
    ``eV/Angstrom`` with ``Constants.mv2_to_e`` (the same factor as energy,
    because the length unit is already Angstrom).
    ``m*omega^2*q`` 是 ``amu*Å/ps^2``，用 ``Constants.mv2_to_e`` 换算成 ``eV/Å``
    （与能量同一个因子，因为长度单位本来就是 Å）。

    Args:
        modes: Mode-basis coordinates, shape ``(P, N, 3)``.
            / 模基坐标，形状 ``(P, N, 3)``。
        P: Number of beads.
            / bead 数。
        temperature: Physical temperature in kelvin.
            / 物理温度（K）。
        mass: Per-atom mass ``(N,)`` or scalar, in amu.
            / 逐原子质量 ``(N,)`` 或标量，单位 amu。

    Returns:
        Array of shape ``(P, N, 3)`` in eV/Angstrom.
    """
    xp = xp if xp is not None else _array_module(modes, mass)
    P = validate_bead_count(P)
    _validate_modes(modes, P)
    frequencies = mode_frequencies(P, temperature, xp=xp)
    mass_b = _broadcast_mass(
        mass, xp, n_atoms=modes.shape[1], check_values=check_mass
    )
    forces = -(mass_b * frequencies.reshape(-1, 1, 1) ** 2 * modes)
    return forces * Constants.mv2_to_e


def mode_kinetic_energy(
    modes: Any, mass: Any, *, xp: Any = None, check_mass: bool = False
) -> Any:
    """Kinetic energy of the mode-basis momenta, in eV.
    模基动量的动能，单位 eV。

    ``sum_k 0.5 * p_k^2 / m``.  No factor of ``P`` appears here: the bead mass
    is the physical mass and the ``P*T`` scaling is already carried by the
    thermostat target.

    Unit chain / 单位链: ``p^2/m`` is ``amu*Angstrom^2/ps^2``, converted to eV
    with ``Constants.mv2_to_e``.

    Args:
        modes: Mode-basis momenta, shape ``(P, N, 3)``.
            / 模基动量，形状 ``(P, N, 3)``。
        mass: Per-atom mass ``(N,)`` or scalar, in amu.
            / 逐原子质量 ``(N,)`` 或标量，单位 amu。

    Returns:
        Scalar energy in eV.
    """
    xp = xp if xp is not None else _array_module(modes, mass)
    if getattr(modes, "ndim", None) != 3 or int(modes.shape[-1]) != 3:
        raise ValueError(
            "modes must have shape (P, N, 3), got "
            f"{tuple(getattr(modes, 'shape', ()))}"
        )
    mass_b = _broadcast_mass(
        mass, xp, n_atoms=modes.shape[1], check_values=check_mass
    )
    total = 0.5 * (modes**2 / mass_b).sum()
    return total * Constants.mv2_to_e


def sample_modes(
    P: int,
    temperature: float,
    mass: Any,
    *,
    xp: Any = cp,
    rng: Optional[Any] = None,
) -> Any:
    """Draw internal-mode coordinates and momenta from the ring-polymer ensemble.
    从环聚合物系综抽取内部模的坐标与动量。

    Both draw are Gaussian with zero centroid; the caller adds the physical
    centroid to every bead afterwards.  Mode 0 is returned as exactly zero.

    两路抽样都是零质心的高斯；调用方随后把物理质心加到每个 bead 上。第 0 模返回
    严格的零。

    .. warning::
       ``temperature`` is the **physical** temperature, not ``P*T``.  In
       ``sigma_q^2`` the ``P`` in the denominator meets the ``P^2`` hidden in
       ``omega_k^2`` and cancels the bead count, so passing ``T_eff`` here is
       wrong by a factor ``P`` (measured: 8x at P=8).  Only the momentum
       variance uses ``T_eff``, and ``sample_modes`` applies that internally.

       ``temperature`` 是**物理温度**，不是 ``P*T``。``sigma_q^2`` 分母里的 ``P`` 与
       ``omega_k^2`` 中隐含的 ``P^2`` 相消，因此这里传 ``T_eff`` 会差 ``P`` 倍
       （P=8 时实测 8 倍）。只有动量方差用 ``T_eff``，且由本函数内部乘上。

    Coordinate variance / 坐标方差::

        sigma_q^2 = hbar^2 * e_to_mv2 / (m * P * lambda_k * k_B * T)

    The ``e_to_mv2`` is required because ``hbar`` is ``eV*ps``, ``m`` is ``amu``
    and ``k_B*T`` is eV, while the coordinate must come out in ``Angstrom^2``.
    Omitting it is wrong by ``sqrt(e_to_mv2) ~ 98``.
    必须乘 ``e_to_mv2``：``hbar`` 是 ``eV*ps``、``m`` 是 ``amu``、``k_B*T`` 是 eV，
    而坐标必须是 ``Å^2``。漏掉会差 ``sqrt(e_to_mv2) ~ 98`` 倍。

    Momentum variance / 动量方差::

        sigma_p^2 = m * k_B * (P * T) * e_to_mv2

    The target is ``T_eff = P*T`` because the bead mass is the physical mass.
    ``e_to_mv2`` converts ``amu*eV`` to ``(amu*Angstrom/ps)^2``.
    目标是 ``T_eff = P*T``，因为 bead 质量就是物理质量。``e_to_mv2`` 把
    ``amu*eV`` 换算成 ``(amu*Å/ps)^2``。

    Args:
        P: Number of beads.
            / bead 数。
        temperature: Physical temperature in kelvin.
            / 物理温度（K）。
        mass: Per-atom mass ``(N,)`` or scalar, in amu.
            / 逐原子质量 ``(N,)`` 或标量，单位 amu。
        xp: Array module; also provides the default RNG.
            / 数组模块；同时提供默认 RNG。
        rng: Object with ``standard_normal(shape)``; defaults to
            ``xp.random.default_rng()``.
            / 具有 ``standard_normal(shape)`` 的对象；默认 ``xp.random.default_rng()``。

    Returns:
        Tuple ``(modes_q, modes_p)``, both shape ``(P, N, 3)`` with mode 0 zero.
    """
    P = validate_bead_count(P)
    temperature = _validate_temperature(temperature)
    if rng is None:
        rng = xp.random.default_rng()

    # Value checks live here: this is a one-shot configuration boundary, so the
    # device reduction is paid once rather than on every integration step.
    # 数值检查放在这里：这是一次性的配置边界，设备归约只付一次，而不是每个积分步。
    mass_b = _broadcast_mass(mass, xp, check_values=True)
    n_atoms = int(mass_b.shape[1])

    lambdas = mode_lambdas(P, xp=xp)
    # sigma_q^2 = hbar^2 e_to_mv2 / (m P lambda_k k_B T); lambda_0 == 0 is
    # replaced by 1 to keep the division finite, then zeroed below.
    safe_lambdas = xp.where(lambdas > 0.0, lambdas, 1.0)
    sigma_q = Constants.hbar * xp.sqrt(
        Constants.e_to_mv2
        / (mass_b * P * safe_lambdas.reshape(-1, 1, 1) * Constants.kB * temperature)
    )
    sigma_q = xp.where(
        (lambdas > 0.0).reshape(-1, 1, 1), sigma_q, xp.zeros_like(sigma_q)
    )

    sigma_p = xp.sqrt(
        mass_b * Constants.kB * (P * temperature) * Constants.e_to_mv2
    )
    sigma_p = xp.broadcast_to(sigma_p, (P, n_atoms, 1))

    modes_q = rng.standard_normal((P, n_atoms, 3)) * sigma_q
    modes_p = rng.standard_normal((P, n_atoms, 3)) * sigma_p

    modes_q[0, :, :] = 0.0
    modes_p[0, :, :] = 0.0
    return modes_q, modes_p
