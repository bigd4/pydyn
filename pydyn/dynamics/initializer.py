"""Velocity and configuration initializers for molecular dynamics.
分子动力学的速度和配置初始化程序。

This module provides initializer classes for setting up atomic velocities
and configurations according to statistical mechanical distributions.
"""

from typing import Optional, Any
import cupy as cp
from .._validation import _validate_positive_real
from ..constants import Constants
from ..state import CanonicalSpinExtension, RingPolymerExtension
from .ringpolymer import (
    _array_module,
    build_mode_matrix,
    mode_to_bead,
    sample_modes,
)


class VelocityInitializer:
    """Base class for velocity initialization strategies.
    速度初始化策略的基类。

    Defines the interface for initializing atomic velocities and momenta
    according to different statistical distributions.
    / 定义根据不同统计分布初始化原子速度和动量的接口。
    """

    def initialize(self, state: Any, context: Any) -> None:
        """Initialize velocities/momenta in the given state.
        初始化给定状态中的速度/动量。

        Args:
            state: Simulation state to initialize.
                / 要初始化的模拟状态。Momenta will be set.
                / 动量将被设置。
            context: Simulation context with target parameters.
                / 具有目标参数的模拟环境。

        Raises:
            NotImplementedError: This is an abstract method.
                / 这是一个抽象方法。
        """
        raise NotImplementedError


class MaxwellBoltzmannDistribution(VelocityInitializer):
    """Velocity initializer using Maxwell-Boltzmann distribution.
    使用 Maxwell-Boltzmann 分布的速度初始化程序。

    Generates atomic velocities (momenta) from a Maxwell-Boltzmann
    distribution at a specified temperature. This is the standard choice
    for equilibrium molecular dynamics simulations.
    / 从指定温度下的 Maxwell-Boltzmann 分布生成原子速度（动量）。
    这是平衡分子动力学模拟的标准选择。

    Attributes:
        target_temp: Temperature for distribution; if None, uses
            context.target_temp. / 分布的温度；如果为 None，则使用 context.target_temp。
    """

    def __init__(self, target_temp: Optional[float] = None) -> None:
        """Initialize the Maxwell-Boltzmann velocity initializer.
        初始化 Maxwell-Boltzmann 速度初始化程序。

        Args:
            target_temp: Target temperature in Kelvin; defaults to None
                to use context.target_temp. / 目标温度（开尔文）；默认为 None
                以使用 context.target_temp。
        """
        self.target_temp: Optional[float] = target_temp

    def initialize(self, state: Any, context: Any) -> None:
        """Initialize momenta from Maxwell-Boltzmann distribution.
        从 Maxwell-Boltzmann 分布初始化动量。

        Generates momenta p_i from independent Gaussian distributions with
        variance sigma_p = sqrt(m_i * k_B * T * e_to_mv2), ensuring the
        initial kinetic energy corresponds to the target temperature.
        / 从方差为 sigma_p = sqrt(m_i * k_B * T * e_to_mv2) 的独立高斯分布
        生成动量 p_i，确保初始动能对应于目标温度。

        Args:
            state: Simulation state to initialize.
                / 要初始化的模拟状态。Momenta will be set.
                / 动量将被设置。
            context: Simulation context with target thermodynamic parameters.
                / 具有目标热力学参数的模拟环境。
        """
        target_temp = (
            self.target_temp if self.target_temp is not None else context.target_temp
        )
        if target_temp is None:
            raise ValueError("target_temp must be finite and strictly positive")
        target_temp = _validate_positive_real(target_temp, "target_temp")
        sigma_p = cp.sqrt(
            state.m[:, None] * Constants.kB * target_temp * Constants.e_to_mv2
        )
        state.p = cp.random.standard_normal((state.N, 3)) * sigma_p
        # Sample/rescale all 3N components before the driver projects constraints.
        target_ke = 1.5 * state.N * Constants.kB * target_temp
        current_ke = state.kinetic_energy
        if current_ke > 0:
            state.p *= cp.sqrt(target_ke / current_ke)


class RingPolymerInitializer(VelocityInitializer):
    """Populate a ring polymer from the centroid and the canonical ensemble.
    由质心与正则系综填充环聚合物。

    ``State.r`` is the input centroid and is left unchanged: the initializer
    writes ``bead_r`` and ``bead_p`` into the registered
    :class:`~pydyn.state.RingPolymerExtension`.  After the call,
    ``mean(bead_r) == State.r`` and ``mean(bead_p) == State.p`` hold by
    construction.

    ``State.r`` 是输入的质心，调用后保持不变：初始化器把 ``bead_r`` 与 ``bead_p`` 写进
    已注册的 :class:`~pydyn.state.RingPolymerExtension`。调用后按构造有
    ``mean(bead_r) == State.r``、``mean(bead_p) == State.p``。

    Two different variances are involved, and they differ by exactly ``P``:

    * the **orthonormal modes** ``p_k`` all live at ``T_eff = P*T``, because with
      bead mass ``m`` the ring Hamiltonian is ``P`` times the standard one;
    * ``State.p`` is the **arithmetic mean** of the bead momenta, ``p_c =
      (1/P) sum_b p_b``, which is related to mode 0 by ``p_0 = sqrt(P)*p_c``.
      A mean of ``P`` independent bead momenta therefore has variance
      ``m*k_B*T_eff / P = m*k_B*T``: **the centroid mean is at the physical
      temperature**, and ``state.kinetic_energy`` is a physical-temperature
      readout.

    Sampling ``State.p`` at ``T_eff`` would give mode 0 ``P`` times too much
    kinetic energy; that mistake was made once and is guarded by a test that
    checks ``K_c / (1.5*N*k_B*T) == 1``.

    这里有两个方差，相差正好 ``P``：

    * **正交模** ``p_k`` 全部处在 ``T_eff = P*T``，因为 bead 质量为 ``m`` 时环聚合物
      Hamiltonian 是标准形式的 ``P`` 倍；
    * ``State.p`` 是 bead 动量的**算术平均** ``p_c = (1/P)Σ_b p_b``，与模 0 的关系是
      ``p_0 = √P·p_c``。``P`` 个独立 bead 动量的平均，其方差为
      ``m·k_B·T_eff/P = m·k_B·T``：**质心均值处在物理温度**，
      ``state.kinetic_energy`` 就是物理温度的读数。

    把 ``State.p`` 按 ``T_eff`` 抽样会让模 0 的动能多出 ``P`` 倍；这个错误犯过一次，现在由
    ``K_c/(1.5·N·k_B·T) == 1`` 的测试守住。

    At ``P == 1`` the internal modes are empty, so the result reduces to exactly
    the classical Maxwell-Boltzmann initialization.

    ``P == 1`` 时内部模为空，结果精确退化为经典 Maxwell-Boltzmann 初始化。

    Attributes:
        target_temp: Temperature for the distributions; defaults to
            ``context.target_temp``. / 分布温度；默认取 ``context.target_temp``。
        rng: Object providing ``standard_normal(shape)``; defaults to the array
            module's ``random``. / 提供 ``standard_normal(shape)`` 的对象。
    """

    def __init__(
        self, target_temp: Optional[float] = None, rng: Optional[Any] = None
    ) -> None:
        """Initialize the ring-polymer initializer.
        初始化环聚合物初始化器。

        Args:
            target_temp: Target temperature in kelvin; ``None`` uses
                ``context.target_temp``. / 目标温度（K）；``None`` 时用 context 的值。
            rng: Random source with ``standard_normal``; ``None`` uses the
                array module's ``random`` namespace.
                / 具有 ``standard_normal`` 的随机源；``None`` 时用数组模块的 ``random``。
        """
        self.target_temp: Optional[float] = target_temp
        self.rng: Optional[Any] = rng

    def initialize(self, state: Any, context: Any) -> None:
        """Sample the ring polymer and refresh the centroid fields.
        采样环聚合物并刷新质心字段。

        Args:
            state: Simulation state holding the centroid in ``r``/``p`` and a
                registered ring-polymer extension.
                / 在 ``r``/``p`` 中持有质心、并注册了环聚合物扩展的模拟状态。
            context: Simulation context with target thermodynamic parameters.
                / 具有目标热力学参数的模拟环境。

        Raises:
            TypeError: If no ``RingPolymerExtension`` is registered.
            ValueError: If ``P`` is unset, the mass array length disagrees with
                the bead array, or the temperature is invalid.
        """
        extension = state.get_extension(RingPolymerExtension.descriptor)
        if not isinstance(extension, RingPolymerExtension):
            raise TypeError(
                "RingPolymerInitializer requires a registered "
                "RingPolymerExtension"
            )
        if extension.P is None:
            raise ValueError(
                "RingPolymerExtension.P must be set before initialization"
            )
        if extension.coupling not in RingPolymerExtension.SUPPORTED_COUPLINGS:
            raise ValueError(
                f"coupling={extension.coupling!r} is not implemented; "
                f"supported: {RingPolymerExtension.SUPPORTED_COUPLINGS}"
            )

        target_temp = (
            self.target_temp if self.target_temp is not None else context.target_temp
        )
        if target_temp is None:
            raise ValueError("target_temp must be finite and strictly positive")
        target_temp = _validate_positive_real(target_temp, "target_temp")

        # Public fields can be mutated after construction, so re-check the
        # physical metadata here as well: an accepted-but-ignored mass scaling
        # would make the caller believe a different scheme is running.
        # 公开字段可能在构造后被修改，因此这里再校验一次物理元数据：被接受却被忽略的
        # 质量标度会让调用方以为在跑另一种方案。
        extension.validate_physical_parameters()

        P = int(extension.P)
        n_atoms = int(state.r.shape[0])
        if int(state.m.shape[0]) != n_atoms:
            raise ValueError(
                f"state.m has {int(state.m.shape[0])} entries, expected N={n_atoms}"
            )

        xp = _array_module(state.r, state.m)
        rng = self.rng if self.rng is not None else xp.random

        # Internal modes: free ring polymer at the bead-level target T_eff = P*T.
        # 内部模：自由环聚合物，bead 层面的目标是 T_eff = P*T。
        modes_q, modes_p = sample_modes(
            P, target_temp, state.m, xp=xp, rng=rng
        )
        mode_matrix = build_mode_matrix(P, xp=xp)
        displacement = mode_to_bead(modes_q, mode_matrix)

        # Bead coordinates = centroid + zero-mean internal displacement.
        # bead 坐标 = 质心 + 零均值内部位移。
        extension.bead_r = state.r[None, :, :] + displacement

        # Centroid momentum at the physical temperature, rescaled exactly like
        # the classical initializer so that P=1 reduces to it.
        # 质心动量按物理温度采样，并与经典初始化器同样地重标，使 P=1 精确退化。
        # The centroid *mean* is at the physical temperature: mode 0 carries
        # sqrt(P) times this momentum, which puts the mode itself at T_eff.
        # 质心**均值**处在物理温度：模 0 是它的 √P 倍，从而模本身处在 T_eff。
        sigma_p = xp.sqrt(
            state.m[:, None] * Constants.kB * target_temp * Constants.e_to_mv2
        )
        state.p = rng.standard_normal((n_atoms, 3)) * sigma_p
        target_ke = 1.5 * n_atoms * Constants.kB * target_temp
        # Same expression, and the same operation order, as
        # State.kinetic_energy, but evaluated in the array module of the state
        # so this initializer stays usable on CPU-only verification paths.
        # 与 State.kinetic_energy 相同的表达式和运算顺序，但在状态所属的数组模块中求值，
        # 使本初始化器也能在纯 CPU 验证路径上使用。
        current_ke = (
            0.5 * xp.sum(state.p**2 / state.m[:, None]) * Constants.mv2_to_e
        )
        if float(current_ke) > 0.0:
            state.p = state.p * xp.sqrt(target_ke / current_ke)

        # Bead momenta = centroid momentum + zero-mean internal momenta.
        # bead 动量 = 质心动量 + 零均值内部动量。
        extension.bead_p = state.p[None, :, :] + mode_to_bead(
            modes_p, mode_matrix
        )
        extension.T_ref = target_temp

        # Refresh from the bead arrays so both representations agree exactly,
        # including the rounding left by the centroid transform.
        # 从 bead 数组刷新，使两种表示严格一致（含质心变换的舍入）。
        extension.sync_from_beads(state)


class TSPINMaxwellBoltzmannDistribution(VelocityInitializer):
    """Initialize active canonical spin momenta from independent Gaussians."""

    def __init__(self, target_temp: Optional[float] = None) -> None:
        self.target_temp = target_temp

    def initialize(self, state: Any, context: Any) -> None:
        """Sample ``pi`` with component variance ``mu * kB * T``."""
        spin = state.get_extension("spin")
        if not isinstance(spin, CanonicalSpinExtension):
            raise TypeError(
                "TSPINMaxwellBoltzmannDistribution requires "
                "CanonicalSpinExtension"
            )
        if spin.spins is None:
            raise ValueError(
                "TSPINMaxwellBoltzmannDistribution requires a populated "
                "CanonicalSpinExtension"
            )
        spin.validate_atom_count(state.N)

        target_temp = (
            self.target_temp
            if self.target_temp is not None
            else context.target_temp
        )
        if target_temp is None:
            raise ValueError("target_temp must be finite and strictly positive")
        target_temp = _validate_positive_real(target_temp, "target_temp")
        if spin.degrees_of_freedom <= 0:
            raise ValueError("TSPIN initialization requires active spin sites")

        active = spin.active_mask
        n_active = spin.degrees_of_freedom // 3
        spin.momenta[...] = 0
        sigma = cp.sqrt(
            spin.inertias[active, None] * Constants.kB * target_temp
        )
        spin.momenta[active] = (
            cp.random.standard_normal((n_active, 3)) * sigma
        )
