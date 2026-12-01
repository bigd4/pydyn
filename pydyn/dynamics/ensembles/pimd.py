"""Path-integral molecular dynamics operators and the exact NVE ensemble.
路径积分分子动力学算子与 exact NVE 系综。

The operators follow the split the design fixes: the free ring polymer is
propagated **exactly** in the normal-mode basis (no force transform, no
Runge-Kutta), the physical force acts only in bead space, and the centroid is
drifted separately so that the internal modes never rotate around it.

算子遵循设计确定的分裂：自由环聚合物在简正模基底下**精确**传播（不做力变换、不是
Runge-Kutta），物理力只在 bead 空间作用，质心单独漂移，因此内部模不会绕质心转动。

Every operator that touches bead data restores ``State.r``/``State.p`` through
``sync_from_beads`` before returning.  The kick and the thermostat both change
the centroid momentum, so the two representations would otherwise diverge after
the first step.

每个改动 bead 数据的算子在返回前都通过 ``sync_from_beads`` 恢复 ``State.r``/``State.p``。
力踢与恒温器都会改变质心动量，否则两种表示在第一步之后就会分叉。
"""

from collections import OrderedDict
import math
from threading import current_thread
from typing import Any, Dict, Optional, Tuple

import cupy as cp
import numpy as np

from ...constants import Constants
from ...constraints import RemoveCOMMomentum
from ...context import pressure_from_eVA3
from ...forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from ...state import RingPolymerExtension
from ..beadforce import BeadForceEvaluator
from ..ringpolymer import (
    _array_module,
    bead_to_mode,
    build_mode_matrix,
    kinetic_cv,
    kinetic_primitive,
    kinetic_virial,
    mode_frequencies,
    mode_to_bead,
    spring_energy,
    stress_cv,
)
from .base import Ensemble, Operator

__all__ = [
    "CentroidDriftOp",
    "BeadKickOp",
    "ModePropagationOp",
    "BZPBarostatKickOp",
    "BZPBarostatOUOp",
    "BZPCentroidCellOp",
    "PIMDNPT",
    "PIMDNVE",
    "PIMDNVT",
    "PILELangevinOp",
    "PIMDBase",
]


def _extension(state: Any) -> RingPolymerExtension:
    """Return the attached ring-polymer extension or raise.
    返回所附的环聚合物扩展，缺失时报错。
    """
    extension = _extension_geometry(state)
    if extension.bead_r is None or extension.bead_p is None:
        raise ValueError("ring polymer is not initialized")
    return extension


def _extension_geometry(state: Any) -> RingPolymerExtension:
    """Return the extension without requiring the bead arrays to exist yet.

    Configuration that depends only on ``P``, the masses and ``T_ref`` must be
    derivable before the first step -- otherwise a fresh resume driver cannot report
    the same configuration as the run it continues.

    返回扩展，但不要求 bead 数组已存在。只依赖 ``P``、质量与 ``T_ref`` 的配置必须能在第一次
    步进之前推导出来，否则全新的续跑 driver 无法报告与被延续那次相同的配置。
    """
    extension = state.get_extension(RingPolymerExtension.descriptor)
    if not isinstance(extension, RingPolymerExtension):
        raise TypeError(
            "path-integral operators require a registered RingPolymerExtension"
        )
    return extension


# Captured at import so a later class-level monkeypatch is detectable: the support
# claim is about the built-in operation, and ``type(x) is RemoveCOMMomentum`` alone
# still passes when ``RemoveCOMMomentum.apply`` itself has been replaced.
# 在导入时捕获，使之后的类级 monkeypatch 可被发现：支持声明针对的是内建操作，而只查
# ``type(x) is RemoveCOMMomentum`` 在 ``RemoveCOMMomentum.apply`` 被替换时仍然放行。
_ORIGINAL_REMOVE_COM_APPLY = RemoveCOMMomentum.apply


class CentroidDriftOp(Operator):
    """Advance the centroid by ``dt`` and carry every bead with it.
    按 ``dt`` 推进质心，并带着所有 bead 一起走。

    A common translation leaves the internal modes unchanged, so the drift only
    has to touch the centroid component of the bead coordinates.

    共同平移不改变内部模，因此漂移只需作用于 bead 坐标的质心分量。

    Attributes:
        required_extensions: The ring polymer. / 环聚合物扩展。
        modifies: Positions change, and so does bead data.
            / 位置改变，bead 数据也改变。
    """

    planning_mode = "opaque"
    required_extensions = ("ring_polymer",)
    modifies = ("r", "ring_polymer")

    def apply(self, state: Any, context: Any, dt: float) -> None:
        """Drift the centroid and every bead by the same displacement.
        用同一段位移推进质心与所有 bead。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration in picoseconds. / 时间步长（ps）。
        """
        extension = _extension(state)
        xp = _array_module(state.r, state.p, extension.bead_r)
        drift = dt * state.p / state.m[:, None]
        state.r = state.r + drift
        extension.bead_r = extension.bead_r + drift[None, :, :]
        extension.sync_from_beads(state)


class BeadKickOp(Operator):
    """Advance every bead momentum by the physical force.
    用物理力推进每个 bead 的动量。

    The force acts in bead space; no transform of the physical force is involved
    (a kick is a linear map and commutes with the orthonormal mode transform, so
    transforming would only add work).  ``dt`` is converted from eV/Angstrom to
    ``amu*Angstrom/ps`` with ``Constants.e_to_mv2``.

    力在 bead 空间作用，不涉及对物理力的变换（力踢是线性映射，与正交模变换可交换，
    变换只会增加工作量）。``dt`` 用 ``Constants.e_to_mv2`` 从 eV/Å 换算到 ``amu·Å/ps``。

    Attributes:
        force_evaluator: The bead force evaluator, also used for invalidation.
            / bead 力求值器，同时用于失效通知。
        required_properties: Forces are always needed; the energy comes from the
            same evaluation through the configured superset.
            / 始终需要力；能量通过配置的超集从同一次求值取得。
        modifies: Momenta and bead data change. / 动量与 bead 数据改变。
    """

    planning_mode = "opaque"
    required_properties = (FORCES,)
    required_extensions = ("ring_polymer",)
    modifies = ("p", "ring_polymer")

    def __init__(self, force_evaluator: BeadForceEvaluator) -> None:
        """Initialize with a bead force evaluator.
        使用 bead 力求值器初始化。

        Args:
            force_evaluator: Populated ring polymer is evaluated through it.
                / 通过它求值已填充的环聚合物。
        """
        self.force_evaluator = force_evaluator

    def apply(self, state: Any, context: Any, dt: float) -> None:
        """Evaluate forces and kick every bead momentum.
        求值力并踢动每个 bead 的动量。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration in picoseconds. / 时间步长（ps）。
        """
        extension = _extension(state)
        packet = self.force_evaluator.compute(
            state, context, properties=(FORCES,)
        )
        xp = _array_module(packet.forces, extension.bead_p)
        extension.bead_p = (
            extension.bead_p + dt * packet.forces * Constants.e_to_mv2
        )
        extension.sync_from_beads(state)


class ModePropagationOp(Operator):
    """Propagate the internal modes of the free ring polymer exactly.
    精确传播自由环聚合物的内部模。

    Mode 0 is skipped: the centroid is the physical particle and is advanced by
    :class:`CentroidDriftOp`.  Every internal mode rotates in the
    ``(q, p/(m*omega))`` plane, which the orthonormal transform makes exact, so
    the spring part carries no discretisation error at all.

    跳过第 0 模：质心是物理粒子，由 :class:`CentroidDriftOp` 推进。每个内部模在
    ``(q, p/(m*omega))`` 平面内转动，正交变换使这一步精确，因此弹簧部分没有离散误差。

    Attributes:
        kind: ``"exact"`` or ``"cayley"``. / ``"exact"`` 或 ``"cayley"``。
        required_extensions: The ring polymer. / 环聚合物扩展。
        modifies: Bead coordinates and momenta change; the centroid does not.
            / bead 坐标与动量改变；质心不变。
    """

    planning_mode = "opaque"
    required_extensions = ("ring_polymer",)
    modifies = ("r", "p", "ring_polymer")

    #: Supported propagator families.  Supported: exact, cayley.
    SUPPORTED_KINDS = ("exact", "cayley")

    def __init__(self, kind: str = "exact") -> None:
        """Initialize with a propagator family.
        用传播子族初始化。

        Args:
            kind: ``"exact"`` (rotation) or ``"cayley"`` (implicit midpoint).
                / ``"exact"``（旋转）或 ``"cayley"``（隐式中点）。

        Raises:
            ValueError: For an unsupported family.
        """
        if kind not in self.SUPPORTED_KINDS:
            raise ValueError(
                f"kind={kind!r} is not supported; expected one of "
                f"{self.SUPPORTED_KINDS}"
            )
        self.kind = kind
        self._matrix_key = None
        self._matrix_stream = None
        self._mode_matrix = None
        self._cache: OrderedDict[
            Tuple[float, float, str], Tuple[Any, Any, Any]
        ] = OrderedDict()

    def _coefficients(
        self, P: int, temperature: float, dt: float, xp: Any
    ) -> Tuple[Any, Any, Any]:
        """Return ``(mode_matrix, cos_like, sin_like)`` for this step.

        返回本步的 ``(模矩阵, 余弦项, 正弦项)``。

        Keep one transform and the two most recently used coefficient pairs
        for its bead count, backend and CUDA stream.
        """
        matrix_key = (P, xp)
        stream = None
        if xp is cp:
            stream = cp.cuda.get_current_stream()
            # CUDA's per-thread default stream shares one handle across threads.
            thread = current_thread() if stream.ptr == cp.cuda.Stream.ptds.ptr else None
            matrix_key += (cp.cuda.runtime.getDevice(), thread)
        if matrix_key != self._matrix_key or stream is not self._matrix_stream:
            mode_matrix = build_mode_matrix(P, xp=xp)
            self._cache.clear()
            self._mode_matrix = mode_matrix
            self._matrix_key = matrix_key
            self._matrix_stream = stream

        kind = self.kind
        key = (float(temperature), float(dt), kind)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        omega = mode_frequencies(P, temperature, xp=xp)
        theta = omega * dt
        if kind == "exact":
            cos_like = xp.cos(theta)
            sin_like = xp.sin(theta)
        else:
            half_squared = (theta / 2.0) ** 2
            denominator = 1.0 + half_squared
            cos_like = (1.0 - half_squared) / denominator
            sin_like = theta / denominator

        result = (self._mode_matrix, cos_like, sin_like)
        self._cache[key] = result
        if len(self._cache) > 2:
            self._cache.popitem(last=False)
        return result

    def apply(self, state: Any, context: Any, dt: float) -> None:
        """Rotate every internal mode and return to bead space.
        转动每个内部模并返回 bead 空间。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Sub-step duration in picoseconds. / 子步长（ps）。
        """
        extension = _extension(state)
        P = int(extension.P)
        if P < 2:
            # A single bead has no internal mode; the state is already exact.
            # 单 bead 没有内部模，状态本身就是精确的。
            return

        temperature = context.target_temp
        xp = _array_module(extension.bead_r, extension.bead_p)
        mode_matrix, cos_like, sin_like = self._coefficients(
            P, temperature, dt, xp
        )
        omega = mode_frequencies(P, temperature, xp=xp)

        modes_q = bead_to_mode(extension.bead_r, mode_matrix)
        modes_p = bead_to_mode(extension.bead_p, mode_matrix)

        cosine = cos_like[1:].reshape(-1, 1, 1)
        sine = sin_like[1:].reshape(-1, 1, 1)
        mass_omega = state.m[None, :, None] * omega[1:].reshape(-1, 1, 1)

        old_q = modes_q[1:].copy()
        old_p = modes_p[1:].copy()
        modes_q[1:] = cosine * old_q + (sine / mass_omega) * old_p
        modes_p[1:] = cosine * old_p - mass_omega * sine * old_q

        extension.bead_r = mode_to_bead(modes_q, mode_matrix)
        extension.bead_p = mode_to_bead(modes_p, mode_matrix)
        extension.sync_from_beads(state)


class PILELangevinOp(Operator):
    """Langevin thermostat on the normal modes (PILE-L).
    简正模上的 Langevin 恒温器（PILE-L）。

    Each mode is an Ornstein-Uhlenbeck process with its own damping rate, so the
    stiffest ring modes are damped hardest and the internal modes do not need a
    chain.  The damping time follows the reference implementation,

    ``tau_k = 1 / (2 * pilescale * omega_k)``, i.e. ``gamma_k = 2 * pilescale * omega_k``,

    and the half-step coefficients are ``c1 = exp(-dt/(2*tau_k))``,
    ``c2 = sqrt(1 - c1^2)``, which is the OBABO placement used elsewhere here.

    每个模是带自身阻尼率的 Ornstein-Uhlenbeck 过程，因此最硬的环模阻尼最强，内部模不需要
    链。阻尼时间沿用参考实现，半步系数取 ``c1 = exp(-dt/(2*tau_k))``、``c2 = sqrt(1-c1^2)``。

    The stationary variance is ``m*k_B*T_eff`` for **every** mode, the centroid
    included: with bead mass ``m`` the ring Hamiltonian is ``P`` times the
    standard one, so the Boltzmann temperature is ``P*T``.  The centroid uses a
    user-supplied damping time instead of ``omega_0 = 0``.

    稳态方差对**所有模**（含质心）都是 ``m*k_B*T_eff``：bead 质量为 ``m`` 时环聚合物
    Hamiltonian 是标准形式的 ``P`` 倍，因此 Boltzmann 温度是 ``P*T``。质心用用户给定的
    阻尼时间，因为 ``omega_0 = 0``。

    Attributes:
        pilescale: Damping multiplier for the internal modes.
            / 内部模的阻尼倍数。
        tau: Centroid damping time in picoseconds.
            / 质心阻尼时间（ps）。
        rng: Object providing ``standard_normal(shape)``.
            / 提供 ``standard_normal(shape)`` 的随机源。
    """

    planning_mode = "opaque"
    required_extensions = ("ring_polymer",)
    modifies = ("p", "ring_polymer")

    def __init__(
        self,
        pilescale: float = 1.0,
        tau: float = 0.1,
        rng: Optional[Any] = None,
        seed: Optional[int] = None,
        stream_id: int = 0,
    ) -> None:
        """Initialize the PILE-L thermostat.
        初始化 PILE-L 恒温器。

        Args:
            pilescale: Multiplier on ``omega_k`` for the internal-mode damping.
                ``0.5`` reproduces the GPUMD step-by-step damping.
                / 内部模阻尼对 ``omega_k`` 的倍数。``0.5`` 与 GPUMD 的逐步阻尼对应。
            tau: Centroid damping time in picoseconds, strictly positive.
                / 质心阻尼时间（ps），必须严格为正。
            rng: Random source; ``None`` uses the array module's ``random``.
                Ignored when ``seed`` is given. / 随机源；给出 ``seed`` 时忽略。
            seed: Reproducible seed.  With it, each draw comes from
                ``(seed, draw_index)``, so resuming needs those two integers alone
                rather than the array module's generator internals.
                / 可复现种子。设定后每次抽样来自 ``(seed, draw_index)``，续跑只需这两个整数，
                而不依赖数组模块的生成器内部结构。
                Ignored when ``seed`` is given. / 随机源；给出 ``seed`` 时忽略。
            seed: Reproducible seed.  When set, each draw is generated from
                ``(seed, draw_index)``, so a run can be resumed exactly by
                restoring those two integers alone -- no dependence on the array
                module's generator internals.
                / 可复现种子。设定后每次抽样由 ``(seed, draw_index)`` 生成，因此只需恢复这两个
                整数即可精确续跑——不依赖数组模块的生成器内部结构。
                Its state must be checkpointed by the caller for an exact
                restart. / 随机源；``None`` 用数组模块的 ``random``。精确重启需要调用方
                一并保存它的状态。

        Raises:
            ValueError: If ``pilescale`` or ``tau`` is not finite and positive.
        """
        if not (float(pilescale) > 0.0) or not math.isfinite(float(pilescale)):
            raise ValueError(f"pilescale must be finite and > 0, got {pilescale}")
        if not (float(tau) > 0.0) or not math.isfinite(float(tau)):
            raise ValueError(f"tau must be finite and > 0, got {tau}")
        self.pilescale = float(pilescale)
        self.tau = float(tau)
        self.rng = rng
        self.seed = None if seed is None else int(seed)
        self.draws = 0
        # Independent thermostats must draw from independent
        # streams; sharing one made the piston noise equal to
        # the first particle-noise component.
        # 独立恒温器必须来自独立流；共用一条会使活塞噪声等于粒子噪声首分量。
        self.stream_id = int(stream_id)

    def damping_rates(self, P: int, temperature: float, xp: Any) -> Any:
        """Return ``gamma_k`` for every mode, in ``1/ps``.
        返回每个模的 ``gamma_k``，单位 ``1/ps``。

        Mode 0 uses ``1/tau``; the internal modes use ``2*pilescale*omega_k``.
        第 0 模用 ``1/tau``；内部模用 ``2*pilescale*omega_k``。
        """
        rates = 2.0 * self.pilescale * mode_frequencies(P, temperature, xp=xp)
        rates[0] = 1.0 / self.tau
        return rates

    def apply(self, state: Any, context: Any, dt: float) -> None:
        """Apply the OU half-step to every mode.
        对每个模施加 OU 半步。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Sub-step duration in picoseconds. / 子步长（ps）。
        """
        extension = _extension(state)
        P = int(extension.P)
        temperature = context.target_temp
        effective_temp = P * temperature
        xp = _array_module(extension.bead_p)
        mode_matrix = build_mode_matrix(P, xp=xp)

        rates = self.damping_rates(P, temperature, xp)
        # ``dt`` already carries the operator's time coefficient (Ensemble.step
        # passes ``dt * ts``), so the half-step of OBABO is already expressed by
        # the caller.  Halving again would make the real friction ``gamma/2``.
        # ``dt`` 已含算子的时间系数（``Ensemble.step`` 传 ``dt * ts``），OBABO 的半步
        # 已由调用方体现；再减半会让实际摩擦变成 ``gamma/2``。
        c1 = xp.exp(-dt * rates)
        c2 = xp.sqrt(1.0 - c1 * c1)

        modes_p = bead_to_mode(extension.bead_p, mode_matrix)
        # With a seed the stream is a pure function of ``(seed, draws)``, which is
        # what makes the checkpoint portable: serialising a generator's internal
        # state does not survive the NumPy/CuPy difference, and a resumed run that
        # silently draws fresh noise produces a healthy trajectory that is not the
        # continuation.
        # 给定种子时噪声流是 ``(seed, draws)`` 的纯函数，这才让检查点可移植：序列化生成器内部
        # 状态无法跨 NumPy/CuPy 差异工作，而续跑悄悄抽新噪声会产出一条看似正常却不是延续的轨迹。
        if self.seed is not None:
            rng = xp.random.default_rng(
                (int(self.seed), int(self.stream_id), int(self.draws))
            )
            self.draws += 1
        else:
            rng = self.rng if self.rng is not None else xp.random
        sigma = xp.sqrt(
            state.m[None, :, None]
            * Constants.kB
            * effective_temp
            * Constants.e_to_mv2
        )
        noise = rng.standard_normal((P, int(state.m.shape[0]), 3)) * sigma
        modes_p = (
            c1.reshape(-1, 1, 1) * modes_p + c2.reshape(-1, 1, 1) * noise
        )
        extension.bead_p = mode_to_bead(modes_p, mode_matrix)
        extension.sync_from_beads(state)


class _WithoutConstraints:
    """Read-only view of a context whose ``constraints`` tuple is empty.
    把 ``constraints`` 视为空元组的上下文只读视图。

    ``ResolvedSimulationContext`` is frozen, so suppressing the parent's
    constraint pass by assignment raises.  This proxy delegates every other
    attribute to the original object and never writes to it.

    ``ResolvedSimulationContext`` 是 frozen 的，用赋值去屏蔽父类的约束步骤会抛异常。本代理
    把其余属性全部转发给原对象，且绝不写入它。
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "_inner", inner)

    @property
    def constraints(self) -> tuple:
        """Empty tuple: the constraints are applied by the ensemble instead."""
        return ()

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)


class PIMDBase(Ensemble):
    """Shared PIMD estimators, pressure, stress and ring-polymer Hamiltonian.
    共享的 PIMD 估计量、压力、应力与环聚合物哈密顿量。

    Every output here consumes the force packet that the integration step already
    produced, so reporting never triggers an extra force evaluation: the packet
    cache is keyed on the geometry, and at the end of a step the last kick has
    just evaluated exactly that geometry.

    这里的每项输出都消费积分步已经产生的力包，因此输出不会触发额外的力评估：力包缓存以
    几何为键，而一步结束时最后一次力踢求值的正是该几何。

    Attributes:
        force_evaluator: The bead force evaluator. / bead 力求值器。
    """

    def __init__(self, force_evaluator: Any) -> None:
        """Store the evaluator used for every reported quantity.
        保存用于所有输出量的求值器。

        Args:
            force_evaluator: Evaluator whose superset covers forces, potential
                energy and virial. / 属性超集覆盖力、势能与维里的求值器。

        Raises:
            ValueError: If the potential energy is missing from the superset.
        """
        available = tuple(getattr(force_evaluator, "properties", ()))
        if POTENTIAL_ENERGY not in available:
            raise ValueError(
                "PIMD ensembles need the potential energy for the ring-polymer "
                "Hamiltonian. Construct BeadForceEvaluator with "
                f"properties=(FORCES, POTENTIAL_ENERGY[, VIRIAL]), got {available}"
            )
        self.force_evaluator = force_evaluator

    def _require_consistent_entry(self, state: Any) -> None:
        """Refuse to integrate if state and beads already disagree.
        若状态与 bead 在进入时就不一致，拒绝继续积分。

        The driver reconciles the centroid and the beads after applying constraints,
        so a supported configuration arrives here consistent.  This check remains the
        guard for the paths that do not go through the driver -- a direct ensemble call
        or an external writer -- where the two representations can still disagree and
        the first kick would silently restore the momentum the constraint removed.

        driver 在施加约束后会同步质心与 bead，因此受支持的配置到达这里时是一致的。本检查仍是
        不经过 driver 的路径（直接调用系综、外部写入）的守卫：那里两种表示仍可能不一致，而首个
        力踢会静默把被去掉的动量恢复回来。

        Args:
            state: Simulation state about to be integrated.
                / 即将积分的模拟状态。

        Raises:
            ValueError: If the centroid and the bead mean disagree.
        """
        # Only once: every operator restores the invariant before returning, so a
        # consistent entry stays consistent and a per-step reduction would be
        # paid thousands of times for nothing.
        # 只在首步检查：每个算子返回前都恢复该不变式，因此入口一致就会一直一致；每步都做归约
        # 会白付几千次代价。
        # Checked on every step, not once per state identity.  An external writer
        # can desynchronise the two representations between steps, and certifying a
        # state object once would let every later modification through.  The check
        # is two reductions, which is negligible next to a force evaluation.
        # 每步都检查，而不是按 state 身份只查一次。外部写入可能在任何两步之间破坏两种表示的一致
        # 性，而"认证一次"会放过之后的所有修改。该检查是两次归约，相对一次力评估可以忽略。
        extension = _extension(state)
        mismatch_r, mismatch_p = extension.centroid_mismatch(state)
        scale_r = max(1.0, float(abs(state.r).max()))
        scale_p = max(1.0, float(abs(state.p).max()))
        if mismatch_r > 1e-10 * scale_r or mismatch_p > 1e-10 * scale_p:
            raise ValueError(
                "state.r/state.p disagree with the bead means at the start of "
                "the step (dr={:.3e}, dp={:.3e}).  The driver's initialization "
                "path applies constraints without broadcasting; configure no "
                "constraints, or route them through this ensemble."
                .format(mismatch_r, mismatch_p)
            )

    def step(self, state: Any, context: Any, dt: float, *, hooks: Any = ()) -> None:
        """Integrate one step with constraints routed through the centroid bridge.
        积分一步，约束经质心桥接。

        ``Ensemble.step`` applies ``context.constraints`` to ``State.p`` only.
        For a ring polymer that is silently wrong: the bead momenta keep the old
        centroid, and the next operator restores it from their mean, undoing the
        projection.  The constraints are therefore applied here and immediately
        broadcast, which is the same rule the operators follow.

        ``Ensemble.step`` 只把约束作用在 ``State.p`` 上。对环聚合物这是静默错误：bead 动量
        仍带着旧质心，下一个算子又用它们的均值把质心恢复回去，投影等于没做。因此这里接管约束
        并立刻广播，与算子遵循同一规则。

        .. note::
           The driver calls this from both its initialization and step paths, so one
           rule covers both instead of the step entry discovering damage the
           initialization already did.

           driver 在初始化与步进两条路径上都会调用它，因此一条规则覆盖两者，而不是让步入口去
           发现初始化已经造成的损坏。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep in picoseconds. / 时间步（ps）。
            hooks: Geometry hooks forwarded to the operator loop.
                / 转发给算子循环的几何 hook。
        """
        self._require_consistent_entry(state)
        constraints = tuple(getattr(context, "constraints", ()) or ())
        # Validate every constraint *before* the operator loop touches the state.
        # Rejecting inside apply_constraints (which runs after super().step()) left
        # the step already advanced, so "the constraint did not run" was true while
        # "nothing was integrated" was false.
        # 在算子循环改动状态**之前**校验所有约束。原来在 apply_constraints 里拒绝（它在
        # super().step() 之后），那时整步已经推进了——"约束没执行"成立，但"没有发生积分"不成立。
        for constraint in constraints:
            self._check_constraint(constraint)
        if not constraints:
            super().step(state, context, dt, hooks=hooks)
            return

        # The resolved context is a frozen dataclass, so it cannot be mutated to
        # suppress the constraint pass.  Hand the operator loop a read-only view
        # with an empty ``constraints`` instead, then apply them here and
        # broadcast; nothing in the caller's context is written.
        # 解析后的上下文是 frozen dataclass，无法通过赋值屏蔽约束步骤。改为把 ``constraints``
        # 为空的只读视图交给算子循环，然后在这里施加约束并广播；不写调用方的任何东西。
        super().step(state, _WithoutConstraints(context), dt, hooks=hooks)
        self.apply_constraints(state, context)

    #: Constraint types a PIMD ensemble can honour.  Only mode-0 momentum
    #: projections: anything else has to be adapted explicitly.
    #: PIMD 系综能正确处理（模 0 动量投影）的约束类型。
    SUPPORTED_CONSTRAINTS: tuple = (RemoveCOMMomentum,)

    @classmethod
    def _check_constraint(cls, constraint: Any) -> None:
        """Accept only the exact built-in type with its original ``apply``.
        只接受精确的内建类型及其原始 ``apply``。

        ``isinstance`` is not enough: a subclass, or an instance that binds its own
        ``apply``, would be accepted and then run arbitrary code under the
        "mode-0 momentum projection" rubric.  Both are checked, because the
        support claim is about the operation, not about inheriting from a class
        that happens to be named the right thing.

        ``isinstance`` 不够：子类、或在实例上自行绑定 ``apply`` 的对象都会被接受，然后在
        "模 0 动量投影"的名义下跑任意代码。两者都要查，因为支持声明针对的是**操作本身**，而不是
        "继承了名字正确的类"。

        Args:
            constraint: Candidate constraint. / 候选约束。

        Raises:
            NotImplementedError: If the type or ``apply`` differs from the
                supported built-in.
        """
        exact = tuple(
            supported for supported in cls.SUPPORTED_CONSTRAINTS
            if type(constraint) is supported
        )
        if not exact:
            raise NotImplementedError(
                f"constraint type {type(constraint).__name__} is not supported by "
                f"the PIMD ensembles; supported exactly: "
                f"{[c.__name__ for c in cls.SUPPORTED_CONSTRAINTS]}"
            )
        if "apply" in vars(constraint):
            raise NotImplementedError(
                f"constraint {type(constraint).__name__} overrides apply on the "
                "instance; only the built-in operation is supported"
            )
        if type(constraint).apply is not _ORIGINAL_REMOVE_COM_APPLY:
            raise NotImplementedError(
                f"constraint {type(constraint).__name__}.apply is not the built-in "
                "operation; a class-level override needs an explicit adapter"
            )

    def check_constraints(self, constraints: Any) -> None:
        """Validate constraints before anything is applied.
        在施加任何约束之前校验。

        Called by the driver's initialization path and by :meth:`step`, so both go
        through one rule instead of the step entry discovering damage the
        initialization already did.

        由 driver 的初始化路径与 :meth:`step` 共同调用，使两者走同一条规则，而不是让步入口去
        发现初始化已经造成的损坏。

        Args:
            constraints: Iterable of constraints. / 约束的可迭代对象。

        Raises:
            NotImplementedError: If a constraint is not one of the supported
                built-ins applied unchanged. / 约束不是原样使用的受支持内建类型时。
        """
        for constraint in constraints or ():
            self._check_constraint(constraint)

    def reconcile_after_constraints(self, state: Any, context: Any) -> None:
        """Broadcast the centroid to the beads after constraints have run.
        约束运行后把质心广播到 bead。

        Without this the initialization leaves ``state.p`` projected while the
        beads still hold the unprojected momentum, and the first kick restores it.

        没有这一步，初始化会留下"``state.p`` 已投影、bead 仍持未投影动量"的状态，首个力踢就会
        把它恢复回来。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
        """
        extension = _extension(state)
        extension.broadcast_centroid(state, p=state.p)

    def apply_constraints(self, state: Any, context: Any) -> None:
        """Apply the configured constraints to the centroid and broadcast.
        把配置的约束作用到质心并广播。

        Only the mode-0 (whole-system) momentum constraint is supported: applying
        a centre-of-mass removal to every bead independently would remove
        momentum from each bead separately and change the internal modes, which
        is a different physical operation.  A constraint that moves the centroid
        is rejected explicitly, because the next ``sync_from_beads`` would
        overwrite that move.

        只支持模 0（全体系）的**动量**约束：对每个 bead 独立去质心动量会分别从每个 bead 去掉
        动量并改变内部模，那是另一种物理操作。改变质心**位置**的约束会被显式拒绝，因为下一次
        ``sync_from_beads`` 会覆盖它。

        .. warning::
           The driver's initialization path applies constraints to ``State``
           directly and does **not** come through here yet, so a configuration
           with constraints is still unsupported end-to-end.  Wiring the driver
           is an open item, not something this method can fix on its own.

           driver 的初始化路径仍直接对 ``State`` 施加约束，**不**经过这里，因此带约束的配置
           端到端仍不受支持。接通 driver 是未完成项，本方法无法独自解决。

        对环聚合物只有模 0（全体系）的约束有意义：对每个 bead 独立去质心动量会分别从每个
        bead 去掉动量并改变内部模，那是另一种物理操作。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
        """
        constraints = tuple(getattr(context, "constraints", ()) or ())
        if not constraints:
            return
        extension = _extension(state)
        xp = _array_module(state.r, state.p)
        # Reject unsupported constraints *before* running any of them: the check
        # used to happen after, so a failed configuration had already written to
        # the state.  A runtime refusal at the entry is what makes an unsupported
        # driver configuration fail instead of quietly bouncing on the first kick.
        # 在施加**之前**拒绝不支持的约束：原来的检查在之后，失败的配置已经写进了状态。
        # 在入口处运行时拒绝，才能让不支持的 driver 配置直接失败，而不是在首步力踢时被弹回去。
        self.check_constraints(constraints)
        centroid_before = xp.array(state.r, copy=True)
        for constraint in constraints:
            constraint.apply(state, context)

        # A constraint that moves the centroid cannot be honoured here: the next
        # ``sync_from_beads`` would overwrite it from the bead coordinates.  Only
        # mode-0 momentum projections are supported, and an unknown constraint is
        # rejected rather than silently treated as one.
        # 改变质心位置的约束在这里无法被正确实现：下一次 ``sync_from_beads`` 会用 bead 坐标
        # 把它覆盖掉。此处只支持模 0 的动量投影，未知约束显式拒绝而不是默认当作动量投影。
        if not bool(xp.array_equal(state.r, centroid_before)):
            raise NotImplementedError(
                "only mode-0 momentum constraints are supported by the PIMD "
                "ensemble; a constraint that moves the centroid would be undone "
                "by the next sync_from_beads"
            )
        extension.broadcast_centroid(state, p=state.p)

    def _packet(self, state: Any, context: Any) -> Any:
        """Return the packet, requiring the virial for pressure outputs."""
        packet = self.force_evaluator.compute(state, context)
        if VIRIAL not in packet.available:
            raise ValueError(
                "pressure and stress need the virial; construct "
                "BeadForceEvaluator with properties including VIRIAL"
            )
        return packet

    def get_estimators(self, state: Any, context: Any) -> Dict[str, Any]:
        """Return every documented estimator for the current configuration.
        返回当前构型下的全部已记录估计量。

        Energies are in eV and pressures in GPa.  ``K_cv``, ``PE`` and ``p_cv``
        are the physical quantities; ``K_prim`` and ``K_vir`` are the alternative
        estimators of the same kinetic energy and are reported for comparison.

        能量单位 eV、压力单位 GPa。``K_cv``、``PE``、``p_cv`` 是物理量；``K_prim`` 与
        ``K_vir`` 是同一动能的其他估计量，仅用于比较。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。

        Returns:
            A dict with keys ``K_prim``, ``K_vir``, ``K_cv``, ``V_spring``,
            ``PE``, ``stress_cv``, ``p_prim``, ``p_cv``.
        """
        extension = _extension(state)
        P = int(extension.P)
        temperature = context.target_temp
        xp = _array_module(extension.bead_r, extension.bead_p)
        packet = self._packet(state, context)

        centroid = extension.centroid_r()
        deviation = extension.bead_r - centroid[None, :, :]
        forces = packet.forces
        virial = packet.virial

        # Trace of the centroid-virial and the bead-virial sums, in eV.
        centroid_virial_tensor = xp.einsum("bna,bnc->ac", deviation, forces)
        bead_virial_sum = xp.sum(virial, axis=0)
        kinetic_tensor = extension.centroid_p().T @ (
            extension.centroid_p() / state.m[:, None]
        ) * Constants.mv2_to_e

        modes_q = bead_to_mode(
            extension.bead_r, build_mode_matrix(P, xp=xp)
        )
        springs = spring_energy(modes_q, P, temperature, state.m, xp=xp)

        centroid_virial = float(xp.trace(centroid_virial_tensor))
        virial_scalar = float(
            xp.sum(xp.einsum("bna,bna->b", extension.bead_r, forces))
        )
        volume = state.volume

        tensor = stress_cv(
            volume, kinetic_tensor, centroid_virial_tensor, bead_virial_sum, P
        )
        conversion = pressure_from_eVA3(1.0, "GPa")
        stress_gpa = tensor * conversion

        # Primitive pressure, in eV/Angstrom^3.  Both the spring term and the
        # potential virial carry the 1/P that turns the bead sums into physical
        # quantities; the kinetic term keeps the N*P prefactor of the primitive
        # estimator.  A literal transcription of the LAMMPS expression omits the
        # virial entirely and leaves the spring at its bead-normalised value,
        # which is wrong for this parametrisation.
        #
        # 原始压强，单位 eV/Å³。弹簧项与势维里都带 1/P（把 bead 求和化为物理量），动能项
        # 保留原始估计量的 N·P 前缀。逐字照抄 LAMMPS 表达式会完全漏掉维里，并让弹簧项停在
        # bead 归一上，对本参数化是错的。
        p_prim = (
            int(state.m.shape[0]) * P * Constants.kB * temperature
            - (2.0 / 3.0) * springs / P
            + float(xp.trace(bead_virial_sum)) / (3.0 * P)
        ) / volume

        return {
            "K_prim": kinetic_primitive(P, temperature, int(state.m.shape[0]), springs),
            "K_vir": kinetic_virial(P, virial_scalar),
            "K_cv": kinetic_cv(
                P, temperature, int(state.m.shape[0]), centroid_virial
            ),
            "V_spring": float(springs),
            "PE": float(packet.energy.sum()) / P,
            "stress_cv": stress_gpa,
            "p_prim": float(p_prim) * conversion,
            "p_cv": float(xp.trace(stress_gpa) / 3),
        }

    def get_pressure(self, state: Any, context: Any) -> Optional[float]:
        """Centroid-virial pressure in GPa.
        质心-维里压力，单位 GPa。

        Only this estimator is a valid barostat target: the naive pressure carries
        a ``(P-1)*rho*k_B*T`` offset.

        只有该估计量可作为恒压器目标：朴素压力带有 ``(P-1)*ρ*k_B*T`` 偏置。
        """
        return self.get_estimators(state, context)["p_cv"]

    def get_stress(self, state: Any, context: Any, unit: str = "GPa") -> Any:
        """Centroid-virial stress tensor, positive in compression.
        质心-维里应力张量，压缩为正。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            unit: Target pressure unit. / 目标压力单位。

        Returns:
            A ``(3, 3)`` tensor in the requested unit.
        """
        stress = self.get_estimators(state, context)["stress_cv"]
        if unit == "GPa":
            return stress
        return stress / pressure_from_eVA3(1.0, "GPa") * pressure_from_eVA3(1.0, unit)

    def get_ring_polymer_hamiltonian(self, state: Any, context: Any) -> float:
        """Instantaneous Hamiltonian ``sum_b K_b + sum_b V_b + V_spring`` in eV.
        瞬时环聚合物哈密顿量，单位 eV。

        The bead kinetic and potential energy terms are summed over all beads.
        动能与势能项均对所有 bead 求和。
        """
        extension = _extension(state)
        xp = _array_module(extension.bead_r, extension.bead_p)
        packet = self.force_evaluator.compute(state, context)
        if POTENTIAL_ENERGY not in packet.available:
            raise ValueError(
                "the force packet lacks the potential energy needed by the "
                "ring-polymer Hamiltonian"
            )
        kinetic = (
            0.5
            * xp.sum(extension.bead_p**2 / state.m[None, :, None])
            * Constants.mv2_to_e
        )
        modes_q = bead_to_mode(
            extension.bead_r, build_mode_matrix(int(extension.P), xp=xp)
        )
        springs = spring_energy(
            modes_q, int(extension.P), context.target_temp, state.m, xp=xp
        )
        return float(kinetic + xp.sum(packet.energy) + springs)

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Return the Hamiltonian conserved by free-ring and physical-force flow."""
        return self.get_ring_polymer_hamiltonian(state, context)


class PIMDNVT(PIMDBase):
    """PILE-L thermostatted path-integral MD.
    PILE-L 恒温的路径积分分子动力学。

    The Langevin operator is applied at both ends of the step, so it acts on half
    steps and every mode relaxes towards ``m*k_B*T_eff``.

    恒温算子施加在一步的两端，因此作用在半步上，每个模都向 ``m*k_B*T_eff`` 弛豫。

    Attributes:
        thermostat: The PILE-L operator. / PILE-L 算子。
    """

    def __init__(
        self,
        force_evaluator: Any,
        pilescale: float = 1.0,
        tau: float = 0.1,
        rng: Optional[Any] = None,
        kind: str = "exact",
        seed: Optional[int] = None,
    ) -> None:
        """Compose the NVT operator list.
        组合 NVT 算子序列。

        Args:
            force_evaluator: Bead force evaluator. / bead 力求值器。
            pilescale: Internal-mode damping multiplier. / 内部模阻尼倍数。
            tau: Centroid damping time in picoseconds. / 质心阻尼时间（ps）。
            rng: Random source for the thermostat. / 恒温器的随机源。
            kind: Propagator family. / 传播子族。
        """
        super().__init__(force_evaluator)
        self.thermostat = PILELangevinOp(
            pilescale=pilescale, tau=tau, rng=rng, seed=seed
        )
        kick = BeadKickOp(force_evaluator)
        propagate = ModePropagationOp(kind)
        self.op_list = [
            (self.thermostat, 0.5),
            (kick, 0.5),
            (CentroidDriftOp(), 0.5),
            (propagate, 0.5),
            (CentroidDriftOp(), 0.5),
            (propagate, 0.5),
            (kick, 0.5),
            (self.thermostat, 0.5),
        ]

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Return ``None`` because PILE-L exchanges untracked heat with its bath."""
        return None


class BZPBarostatOUOp(Operator):
    """Langevin thermostat on the piston velocity (BZP, isotropic).
    活塞速度的 Langevin 恒温器（BZP，各向同性）。

    The stationary variance is ``k_B*T_eff/W`` so that ``½*W*<v_w²>/P = ½*k_B*T``,
    matching the ``/P`` form of the conserved enthalpy that the design fixes.

    稳态方差为 ``k_B*T_eff/W``，使 ``½·W·⟨v_w²⟩/P = ½·k_B·T``，与设计确定的保守焓 ``/P``
    口径一致。

    Attributes:
        tau_p: Barostat coupling time in picoseconds. / 恒压器耦合时间（ps）。
        velocity: Box rate ``V_dot/V`` in ``1/ps``. / 盒子速率，单位 ``1/ps``。
        mass: Piston mass in ``amu*Angstrom^2``, set by the ensemble.
            / 活塞质量，单位 ``amu·Å²``，由系综设置。
    """

    planning_mode = "opaque"
    required_extensions = ("ring_polymer",)
    modifies = ("box",)

    def __init__(
        self,
        tau_p: float = 0.5,
        rng: Optional[Any] = None,
        seed: Optional[int] = None,
        stream_id: int = 0,
    ) -> None:
        """Store the coupling time and random source.
        保存耦合时间与随机源。

        Args:
            tau_p: Barostat coupling time in picoseconds. / 恒压器耦合时间（ps）。
            rng: Object with ``standard_normal``. / 具有 ``standard_normal`` 的对象。
        """
        if not (float(tau_p) > 0.0):
            raise ValueError(f"tau_p must be > 0, got {tau_p}")
        self.tau_p = float(tau_p)
        self.rng = rng
        # Same counter scheme as the thermostat: reproducible across backends, and
        # restorable from two integers instead of an opaque generator state.
        # 与恒温器相同的计数器方案：跨后端可复现，且只需两个整数即可恢复。
        self.seed = None if seed is None else int(seed)
        self.draws = 0
        # Independent thermostats must draw from independent
        # streams; sharing one made the piston noise equal to
        # the first particle-noise component.
        # 独立恒温器必须来自独立流；共用一条会使活塞噪声等于粒子噪声首分量。
        self.stream_id = int(stream_id)
        self.velocity = 0.0
        self.mass: Optional[float] = None

    def apply(self, state: Any, context: Any, dt: float) -> None:
        """Advance the box rate by an OU half step.
        按 OU 半步推进盒子速率。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Sub-step duration in picoseconds. / 子步长（ps）。
        """
        if self.mass is None:
            raise ValueError("barostat mass is not set; use PIMDNPT")
        extension = _extension(state)
        xp = _array_module(extension.bead_r)
        effective_temp = int(extension.P) * context.target_temp
        c1 = math.exp(-dt / self.tau_p)
        c2 = math.sqrt(1.0 - c1 * c1)
        sigma = math.sqrt(
            Constants.kB * effective_temp * Constants.e_to_mv2 / self.mass
        )
        if self.seed is not None:
            rng = xp.random.default_rng(
                (int(self.seed), int(self.stream_id), int(self.draws))
            )
            self.draws += 1
        else:
            rng = self.rng if self.rng is not None else xp.random
        noise = float(rng.standard_normal(())) if hasattr(rng, "standard_normal") else 0.0
        self.velocity = c1 * self.velocity + c2 * sigma * noise


class BZPBarostatKickOp(Operator):
    """Drive the piston by the pressure mismatch (BZP, isotropic).
    用压强失配驱动活塞（BZP，各向同性）。

    The drive follows the reference::

        v_w += dt * 3 * P * (V * (p_cv - p_ext) + k_B*T) * e_to_mv2 / W

    plus the two finite-dt corrections that i-PI records.  Their unit powers
    differ and that matters: within the kick ``p_c(s) = p_c(0) + s*C*F_c`` with
    ``C = e_to_mv2``, so integrating ``p_c(s)`` gives one factor of ``C`` for the
    linear term and ``C^2`` for the quadratic one::

        + dt^2   * P * C   * (p_c . F_c/m) / W
        + dt^3/3 * P * C^2 * (F_c . F_c/m) / W

    i-PI works in atomic units where both are one, so its source cannot be
    transcribed with a single conversion.

    where ``F_c = sum_b f_b / P`` is the centroid force.  Dropping them leaves an
    ``O(dt^2)`` bias in the sampled volume.

    驱动项照参考实现，另加 i-PI 记录的两个 ``O(dt²)`` 有限 dt 修正；丢掉它们会在采样的体积里
    留下 ``O(dt²)`` 偏差。

    Attributes:
        pressure: External pressure in the reported unit. / 外部压强。
    """

    planning_mode = "opaque"
    required_properties = (FORCES, VIRIAL)
    required_extensions = ("ring_polymer",)
    modifies = ("box",)

    def __init__(self, pressure: float = 0.0, barostat: Optional[Any] = None) -> None:
        """Store the external pressure and the piston it drives.
        保存外部压强与所驱动的活塞。

        Args:
            pressure: External pressure in GPa. / 外部压强（GPa）。
            barostat: The OU operator holding ``velocity`` and ``mass``.
                / 持有 ``velocity`` 与 ``mass`` 的 OU 算子。
        """
        self.pressure = float(pressure)
        self.barostat = barostat

    def apply(self, state: Any, context: Any, dt: float) -> None:
        """Kick the box rate by half a step.
        按半步踢动盒子速率。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Sub-step duration in picoseconds. / 子步长（ps）。
        """
        barostat = self.barostat
        if barostat is None or barostat.mass is None:
            raise ValueError("barostat mass is not set; use PIMDNPT")
        extension = _extension(state)
        P = int(extension.P)
        xp = _array_module(extension.bead_r, extension.bead_p)
        mass = barostat.mass
        temperature = context.target_temp

        packet = self.force_evaluator.compute(state, context)
        if VIRIAL not in packet.available:
            raise ValueError("the BZP drive needs the virial")
        estimators = self._pressure(state, context, packet, extension, xp)
        conversion = pressure_from_eVA3(1.0, "GPa")
        external = self.pressure / conversion
        volume = float(state.volume)

        bracket = P * (volume * (estimators - external) + Constants.kB * temperature)
        barostat.velocity += dt * 3.0 * bracket * Constants.e_to_mv2 / mass

        # Finite-dt corrections from i-PI barostats.py:573-604.
        centroid_force = packet.forces.sum(axis=0) / P
        centroid_momentum = extension.centroid_p()
        mass_column = state.m[:, None]
        barostat.velocity += (
            dt**2
            * P
            * float(xp.sum(centroid_momentum * centroid_force / mass_column))
            * Constants.e_to_mv2
            / mass
        )
        barostat.velocity += (
            dt**3
            / 3.0
            * P
            * float(xp.sum(centroid_force * centroid_force / mass_column))
            * Constants.e_to_mv2**2
            / mass
        )

    def _pressure(self, state, context, packet, extension, xp) -> float:
        """Centroid-virial pressure in eV/Angstrom^3."""
        deviation = extension.bead_r - extension.centroid_r()[None, :, :]
        centroid_virial = xp.einsum("bna,bnc->ac", deviation, packet.forces)
        kinetic = extension.centroid_p().T @ (
            extension.centroid_p() / state.m[:, None]
        ) * Constants.mv2_to_e
        tensor = stress_cv(
            state.volume, kinetic, centroid_virial,
            xp.sum(packet.virial, axis=0), int(extension.P),
        )
        return float(xp.trace(tensor) / 3.0)


class BZPCentroidCellOp(Operator):
    """Affine flow of the centroid and the cell (BZP, isotropic).
    质心与盒子的仿射流（BZP，各向同性）。

    Transcribed from i-PI ``qcstep``::

        expq, expp = exp(v*halfdt), exp(-v*halfdt)
        r_c  = r_c*expq + (expq - expp)/(2v) * p_c/m
        p_c  = expp * p_c
        cell = cell * expq

    **Only the centroid moves.**  The internal modes keep their coordinates: a
    quantum fluctuation is not tied to the cell, which is the scaling range the
    design fixes.

    **只有质心动。** 内部模坐标不变：量子涨落不随盒子缩放，这是设计确定的缩放范围。

    Attributes:
        barostat: The OU operator holding the box rate. / 持有盒子速率的 OU 算子。
    """

    planning_mode = "opaque"
    required_extensions = ("ring_polymer",)
    modifies = ("r", "p", "box", "ring_polymer")

    def __init__(self, barostat: Any) -> None:
        """Store the barostat providing the box rate.
        保存提供盒子速率的恒压器。

        Args:
            barostat: Operator holding ``velocity`` and ``mass``.
                / 持有 ``velocity`` 与 ``mass`` 的算子。
        """
        self.barostat = barostat

    def apply(self, state: Any, context: Any, dt: float) -> None:
        """Scale and drift the centroid, and scale the cell.
        缩放并漂移质心，同时缩放盒子。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Sub-step duration in picoseconds. / 子步长（ps）。
        """
        rate = self.barostat.velocity
        half = dt
        expq = math.exp(rate * half)
        expp = math.exp(-rate * half)
        extension = _extension(state)
        xp = _array_module(extension.bead_r)

        # (expq - expp) / (2v) -> half as v -> 0; keep the limit explicit so a
        # static box does not divide by zero.
        # (expq−expp)/(2v) 在 v→0 时趋于 half；显式取极限，静止盒子不会除零。
        if abs(rate) < 1e-12:
            affine = half
        else:
            affine = (expq - expp) / (2.0 * rate)

        centroid = extension.centroid_r()
        momentum = extension.centroid_p()
        new_centroid = centroid * expq + affine * (momentum / state.m[:, None])
        new_momentum = momentum * expp

        # Internal modes are carried across untouched: only the centroid is
        # scaled and drifted.  ``internal`` is the bead-space deviation from the
        # centroid, so adding the new centroid back leaves it unchanged.
        # 内部模原样带过：只有质心被缩放与漂移。``internal`` 是相对质心的 bead 空间偏离，
        # 把新质心加回去即保持不变。
        internal_r = extension.bead_r - centroid[None, :, :]
        internal_p = extension.bead_p - extension.bead_p.mean(axis=0)[None, :, :]
        extension.bead_r = new_centroid[None, :, :] + internal_r
        extension.bead_p = new_momentum[None, :, :] + internal_p
        # ``State.volume`` is a read-only property derived from ``box``, so the
        # cell is the only thing to update here; assigning volume raises on the
        # real State (a test double with a writable volume hid that once).
        # ``State.volume`` 是由 ``box`` 派生的只读 property，因此这里只更新盒子；给 volume
        # 赋值在真实 State 上会抛异常（可写 volume 的测试替身曾经掩盖了这一点）。
        state.box = state.box * expq
        extension.sync_from_beads(state)


class PIMDNPT(PIMDBase):
    """BZP isothermal-isobaric path-integral MD (isotropic).
    BZP 等温等压路径积分分子动力学（各向同性）。

    Operator order follows the reference: the piston kick precedes the particle
    kick at both ends, both ends carry a particle and a piston thermostat, and the
    centroid/cell affine flow happens twice, interleaved with the free
    propagation.

    算子顺序照参考实现：两端都由活塞踢先于粒子踢，两端都带粒子与活塞恒温，质心/盒子的仿射流
    出现两次并与自由传播交错。

    The piston mass is ``W = 3*N*tau_p^2*P*k_B*T_ref`` in ``amu*Angstrom^2``.
    It remains fixed at the value derived from the reference temperature.

    活塞质量为 ``W = 3·N·τ_p²·P·k_B·T_ref``，单位 ``amu·Å²``，按参考温度固定。

    Attributes:
        barostat: The piston OU operator, exposed for its velocity and mass.
            / 活塞 OU 算子，暴露速度与质量。
        pressure: External pressure in GPa. / 外部压强（GPa）。
    """

    def __init__(
        self,
        force_evaluator: Any,
        pressure: float = 0.0,
        tau_p: float = 0.5,
        tau_t: float = 0.1,
        pilescale: float = 1.0,
        rng: Optional[Any] = None,
        kind: str = "exact",
        seed: Optional[int] = None,
    ) -> None:
        """Compose the NPT operator list.

        Args:
            force_evaluator: Bead force evaluator.
            pressure: External pressure in GPa.
            tau_p: Barostat coupling time in picoseconds.
            tau_t: Centroid thermostat coupling time in picoseconds.
            pilescale: Internal-mode damping multiplier.
            rng: Random source shared by the thermostats.
            kind: Propagator family.
        """
        super().__init__(force_evaluator)
        for name, value in (("pressure", pressure), ("tau_p", tau_p),
                            ("tau_t", tau_t), ("pilescale", pilescale)):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite, got {value}")
        if not (float(tau_p) > 0.0 and float(tau_t) > 0.0):
            raise ValueError("tau_p and tau_t must be > 0")
        if not (float(pilescale) > 0.0):
            raise ValueError("pilescale must be > 0")
        self.pressure = float(pressure)
        self.tau_p = float(tau_p)
        # The barostat draws noise too; leaving it on the global stream made the
        # public ``seed`` argument ineffective for NPT, which the review caught by
        # changing the global seed and watching the first step move.
        # 活塞也抽噪声；把它留在全局流上会让 NPT 的公开 ``seed`` 参数失效——审阅正是通过改变
        # 全局种子、观察首步变化发现了这一点。
        self.barostat = BZPBarostatOUOp(
            tau_p=tau_p, rng=rng, seed=seed, stream_id=1
        )
        # Exposed as an attribute and seeded, not local and unseeded: a checkpoint
        # has to reach both random operators, and the public ``seed`` argument was
        # silently dropped here, leaving NPT on the global stream.
        # 暴露为属性并传入种子，而不是局部且无种子：检查点必须能触达两个随机算子，而这个公开的
        # ``seed`` 参数在这里被静默丢弃，使 NPT 落在全局随机流上。
        self.thermostat = PILELangevinOp(
            pilescale=pilescale, tau=tau_t, rng=rng, seed=seed, stream_id=0
        )
        kick = BeadKickOp(force_evaluator)
        piston_kick = BZPBarostatKickOp(
            pressure=pressure, barostat=self.barostat
        )
        piston_kick.force_evaluator = force_evaluator
        affine = BZPCentroidCellOp(self.barostat)
        propagate = ModePropagationOp(kind)
        self.op_list = [
            (self.thermostat, 0.5),
            (self.barostat, 0.5),
            (piston_kick, 0.5),
            (kick, 0.5),
            (affine, 0.5),
            (propagate, 0.5),
            (affine, 0.5),
            (propagate, 0.5),
            (piston_kick, 0.5),
            (kick, 0.5),
            (self.thermostat, 0.5),
            (self.barostat, 0.5),
        ]

    def check_state(self, state: Any) -> None:
        """Require three periodic axes for isotropic cell scaling."""
        pbc = state.pbc
        periodic = _array_module(pbc).asarray(pbc, dtype=bool)
        if periodic.shape != (3,) or not bool(periodic.all()):
            raise ValueError(
                "The isotropic BZP barostat requires periodic boundaries on all three axes"
            )

    def check_context(self, context: Any) -> None:
        """Reconcile the constructor pressure with any stress target on the context.

        The constructor's ``pressure`` is what drives the piston while
        ``context.target_stress`` is otherwise ignored -- so an anisotropic or
        conflicting target was accepted and silently not applied.  Only one semantic is
        supported: no target at all, or a static isotropic target equal to
        ``pressure``.

        构造器的 ``pressure`` 才驱动活塞，``context.target_stress`` 原本被忽略——于是各向异性
        或互相冲突的目标会被接受却静默不生效。只支持一种语义：不设目标，或设一个与
        ``pressure`` 相等的静态各向同性目标。

        Args:
            context: Simulation context. / 模拟环境。

        Raises:
            ValueError: If the target is anisotropic, dynamic, or disagrees with the
                constructor pressure.
        """
        target = getattr(context, "target_stress", None)
        if target is None:
            return

        from ...context import pressure_to_eVA3

        expected = pressure_to_eVA3(float(self.pressure), "GPa")

        # ``check_context`` may be handed either the declared ``TargetStress`` or an
        # already-resolved platform context; both have to work, otherwise the check
        # only fires on one of the two entry paths.
        # ``check_context`` 可能收到声明的 ``TargetStress``，也可能收到已解析的平台上下文；
        # 两者都必须能用，否则检查只在其中一条入口生效。
        if hasattr(target, "resolve"):
            static = getattr(target, "is_static", None)
            is_static = static() if callable(static) else static
            resolved = dict(target.resolve(step=0, time=0.0))
        else:
            is_static = getattr(context, "target_stress_is_static", True)
            resolved = dict(target)
        if is_static is False:
            raise ValueError(
                "the NPT ensemble takes a constant pressure from its constructor; a "
                "dynamic stress schedule is not supported"
            )

        # A resolved context with no stress target turns into an *empty* mapping, not
        # ``None``; treating that as "partial target" refused the perfectly legal case
        # of an ensemble whose pressure comes only from its constructor.
        # 没有应力目标的已解析上下文会变成**空映射**而不是 ``None``；把它当成"部分目标"
        # 会拒绝掉"压强只来自构造器"这个完全合法的情形。
        if not resolved:
            return

        names = sorted(str(name) for name in resolved)
        if names != ["x", "y", "z"]:
            raise ValueError(
                f"the NPT ensemble drives an isotropic pressure but the context "
                f"targets {names}; anisotropic control is not supported"
            )
        values = [float(resolved[name]) for name in names]
        if max(values) - min(values) > 1e-9 * max(abs(expected), 1.0):
            raise ValueError(
                f"the NPT ensemble drives one isotropic pressure but the context "
                f"targets {dict(zip(names, values))}; anisotropic control is not "
                "supported"
            )
        for name in names:
            value = float(resolved[name])
            if abs(value - expected) > 1e-9 * max(abs(expected), 1.0):
                raise ValueError(
                    f"the context asks for {name}={value:.6e} eV/A^3 but the ensemble "
                    f"pressure is {expected:.6e}; the two pressure inputs must agree "
                    "or the context target must be left unset"
                )

    def prepare_barostat(self, state: Any, context: Any) -> None:
        """Set the piston mass from the current state and reference temperature.
        按当前状态与参考温度设置活塞质量。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
        """
        self.check_state(state)
        # Only the geometry is needed here; requiring the bead arrays made this
        # impossible on a driver that has not been stepped yet.
        # 这里只需要几何信息；要求 bead 数组存在会让未步进过的 driver 无法调用。
        extension = _extension_geometry(state)
        reference = extension.T_ref if extension.T_ref is not None else context.target_temp
        atoms = int(state.m.shape[0])
        self.barostat.mass = (
            3.0 * atoms * self.tau_p**2 * int(extension.P)
            * Constants.kB * reference * Constants.e_to_mv2
        )

    def step(self, state: Any, context: Any, dt: float, *, hooks: Any = ()) -> None:
        """Prepare the piston mass, then integrate one step.

        Args:
            state: Simulation state.
            context: Simulation context.
            dt: Timestep in picoseconds.
            hooks: Geometry hooks.
        """
        self.check_state(state)
        if self.barostat.mass is None:
            self.prepare_barostat(state, context)
        super().step(state, context, dt, hooks=hooks)

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Return ``None`` because the Langevin baths exchange untracked heat."""
        return None

    def get_extended_enthalpy(self, state: Any, context: Any) -> float:
        """Instantaneous enthalpy ``H_R/P + ½Wv²/P + p_ext V − k_B T ln V`` in eV.
        瞬时扩展焓，单位 eV。

        The ring-polymer Hamiltonian and piston kinetic energy are divided by
        the bead count. Bath heat is excluded from this diagnostic.
        """
        if self.barostat.mass is None:
            raise ValueError(
                "barostat mass is not set; call prepare_barostat(state, context) "
                "or take one step first"
            )
        extension = _extension(state)
        internal = self.get_ring_polymer_hamiltonian(state, context)
        P = int(extension.P)
        conversion = pressure_from_eVA3(1.0, "GPa")
        volume = float(state.volume)
        enthalpy = internal / P
        enthalpy += 0.5 * self.barostat.mass * self.barostat.velocity**2 * (
            Constants.mv2_to_e / P
        )
        enthalpy += self.pressure / conversion * volume
        enthalpy -= Constants.kB * context.target_temp * math.log(volume)
        return float(enthalpy)


class PIMDNVE(PIMDBase):
    """Exact free-ring propagation with physical forces, constant energy.
    自由环精确传播 + 物理力，能量守恒。

    The split is ``B(dt/2) [qc(dt/2) A(dt/2)]^2 B(dt/2)``: two exact half steps
    of the free ring interleaved with half centroid drifts, bracketed by two
    half kicks.  The two kicks see the same geometry at the step boundary, so the
    force packet is evaluated once per step rather than twice.

    分裂形式为 ``B(dt/2) [qc(dt/2) A(dt/2)]^2 B(dt/2)``：两个自由环精确半步与两个半程质心
    漂移交错，两端各一个半程力踢。两次力踢在步边界面对相同几何，因此每步只求值一次。

    Attributes:
        force_evaluator: The bead force evaluator. / bead 力求值器。
        op_list: The operator sequence. / 算子序列。
    """

    def __init__(
        self, force_evaluator: BeadForceEvaluator, kind: str = "exact"
    ) -> None:
        """Build the NVE operator list.
        构建 NVE 算子序列。

        Args:
            force_evaluator: Evaluator whose property superset includes the
                potential energy, which the conserved quantity needs.
                / 属性超集包含势能的求值器，守恒量需要它。
            kind: Propagator family passed to :class:`ModePropagationOp`.
                / 传给 :class:`ModePropagationOp` 的传播子族。

        Raises:
            ValueError: If the evaluator cannot provide the potential energy.
        """
        super().__init__(force_evaluator)
        self.kind = kind
        kick = BeadKickOp(force_evaluator)
        propagate = ModePropagationOp(kind)
        self.op_list = [
            (kick, 0.5),
            (CentroidDriftOp(), 0.5),
            (propagate, 0.5),
            (CentroidDriftOp(), 0.5),
            (propagate, 0.5),
            (kick, 0.5),
        ]

    # get_conserved_energy is inherited from PIMDBase.
