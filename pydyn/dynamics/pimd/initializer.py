"""Initialize ring-polymer positions and momenta from a centroid."""

from copy import copy
from typing import Any, Optional

from ..._validation import _validate_positive_real
from ...constants import Constants
from ...state import RingPolymerExtension
from ..initializer import VelocityInitializer
from .ringpolymer import (
    _array_module,
    build_mode_matrix,
    mode_to_bead,
    sample_modes,
)

__all__ = ["RingPolymerInitializer"]


class RingPolymerInitializer(VelocityInitializer):
    """Populate a ring polymer from the centroid and the canonical ensemble.
    由质心与正则系综填充环聚合物。

    ``State.local.r`` is the input centroid and is left unchanged: the initializer
    writes ``bead_r`` and ``bead_p`` into the registered
    :class:`~pydyn.state.RingPolymerExtension`.  After the call,
    ``mean(bead_r) == State.local.r`` and ``mean(bead_p) == State.local.p`` hold by
    construction.

    ``State.local.r`` 是输入的质心，调用后保持不变：初始化器把 ``bead_r`` 与 ``bead_p`` 写进
    已注册的 :class:`~pydyn.state.RingPolymerExtension`。调用后按构造有
    ``mean(bead_r) == State.local.r``、``mean(bead_p) == State.local.p``。

    Two different variances are involved, and they differ by exactly ``P``:

    * the **orthonormal modes** ``p_k`` all live at ``T_eff = P*T``, because with
      bead mass ``m`` the ring Hamiltonian is ``P`` times the standard one;
    * ``State.local.p`` is the **arithmetic mean** of the bead momenta, ``p_c =
      (1/P) sum_b p_b``, which is related to mode 0 by ``p_0 = sqrt(P)*p_c``.
      A mean of ``P`` independent bead momenta therefore has variance
      ``m*k_B*T_eff / P = m*k_B*T``: **the centroid mean is at the physical
      temperature**, and ``state.kinetic_energy`` is a physical-temperature
      readout.

    Sampling ``State.local.p`` at ``T_eff`` would give mode 0 ``P`` times too much
    kinetic energy; that mistake was made once and is guarded by a test that
    checks ``K_c / (1.5*N*k_B*T) == 1``.

    这里有两个方差，相差正好 ``P``：

    * **正交模** ``p_k`` 全部处在 ``T_eff = P*T``，因为 bead 质量为 ``m`` 时环聚合物
      Hamiltonian 是标准形式的 ``P`` 倍；
    * ``State.local.p`` 是 bead 动量的**算术平均** ``p_c = (1/P)Σ_b p_b``，与模 0 的关系是
      ``p_0 = √P·p_c``。``P`` 个独立 bead 动量的平均，其方差为
      ``m·k_B·T_eff/P = m·k_B·T``：**质心均值处在物理温度**，
      ``state.kinetic_energy`` 就是物理温度的读数。

    把 ``State.local.p`` 按 ``T_eff`` 抽样会让模 0 的动能多出 ``P`` 倍；这个错误犯过一次，现在由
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

    def _with_trajectory_seed(self, seed: int) -> "RingPolymerInitializer":
        """Resolve a generator on a local copy once the state backend is known."""
        initializer = copy(self)
        initializer._trajectory_seed = seed
        return initializer

    def initialize(self, state: Any, context: Any) -> None:
        """Sample the ring polymer and refresh the centroid fields.
        采样环聚合物并刷新质心字段。

        Args:
            state: Simulation state holding the centroid in ``local.r``/``local.p`` and a
                registered ring-polymer extension.
                / 在 ``local.r``/``local.p`` 中持有质心、并注册了环聚合物扩展的模拟状态。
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
        # Sampling publishes target_temp as ring.T_ref, including on a copied frame.
        piston = state.get_extension("mttk_barostat")
        binding = getattr(piston, "ring_inertia", None)
        if binding is not None and target_temp != binding[2]:
            raise ValueError(
                f"RingPolymerInitializer sampling temperature {target_temp} K differs "
                f"from the bound PIMD piston reference temperature {binding[2]} K"
            )

        # Public fields can be mutated after construction, so re-check the
        # physical metadata here as well: an accepted-but-ignored mass scaling
        # would make the caller believe a different scheme is running.
        # 公开字段可能在构造后被修改，因此这里再校验一次物理元数据：被接受却被忽略的
        # 质量标度会让调用方以为在跑另一种方案。
        extension.validate_physical_parameters()

        P = int(extension.P)
        n_atoms = state.local.n_owned
        if int(state.local.m.shape[0]) != n_atoms:
            raise ValueError(
                f"state.local.m has {int(state.local.m.shape[0])} entries, expected N={n_atoms}"
            )

        xp = _array_module(state.local.r, state.local.m)
        seed = getattr(self, "_trajectory_seed", None)
        if self.rng is None and seed is not None:
            self.rng = xp.random.default_rng(seed)
        rng = self.rng if self.rng is not None else xp.random

        # Internal modes: free ring polymer at the bead-level target T_eff = P*T.
        # 内部模：自由环聚合物，bead 层面的目标是 T_eff = P*T。
        modes_q, modes_p = sample_modes(
            P, target_temp, state.local.m, xp=xp, rng=rng
        )
        mode_matrix = build_mode_matrix(P, xp=xp)
        displacement = mode_to_bead(modes_q, mode_matrix)

        # Bead coordinates = centroid + zero-mean internal displacement.
        # bead 坐标 = 质心 + 零均值内部位移。
        extension.bead_r = state.local.r[None, :, :] + displacement

        # Centroid momentum at the physical temperature, rescaled exactly like
        # the classical initializer so that P=1 reduces to it.
        # 质心动量按物理温度采样，并与经典初始化器同样地重标，使 P=1 精确退化。
        # The centroid *mean* is at the physical temperature: mode 0 carries
        # sqrt(P) times this momentum, which puts the mode itself at T_eff.
        # 质心**均值**处在物理温度：模 0 是它的 √P 倍，从而模本身处在 T_eff。
        sigma_p = xp.sqrt(
            state.local.m[:, None] * Constants.kB * target_temp * Constants.e_to_mv2
        )
        state.local.p = rng.standard_normal((n_atoms, 3)) * sigma_p
        target_ke = 1.5 * state.n_global * Constants.kB * target_temp
        # Same expression, and the same operation order, as
        # State.kinetic_energy, but evaluated in the array module of the state
        # so this initializer stays usable on CPU-only verification paths.
        # 与 State.kinetic_energy 相同的表达式和运算顺序，但在状态所属的数组模块中求值，
        # 使本初始化器也能在纯 CPU 验证路径上使用。
        current_ke = (
            0.5 * xp.sum(state.local.p**2 / state.local.m[:, None]) * Constants.mv2_to_e
        )
        if float(current_ke) > 0.0:
            state.local.p = state.local.p * xp.sqrt(target_ke / current_ke)

        # Bead momenta = centroid momentum + zero-mean internal momenta.
        # bead 动量 = 质心动量 + 零均值内部动量。
        extension.bead_p = state.local.p[None, :, :] + mode_to_bead(
            modes_p, mode_matrix
        )
        extension.T_ref = target_temp

        # Refresh from the bead arrays so both representations agree exactly,
        # including the rounding left by the centroid transform.
        # 从 bead 数组刷新，使两种表示严格一致（含质心变换的舍入）。
        extension.sync_from_beads(state)
