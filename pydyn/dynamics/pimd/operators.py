"""Path-integral molecular dynamics operators.
路径积分分子动力学算子。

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
from typing import Any, Optional, Tuple

import cupy as cp

from ...constants import Constants
from ...context import pressure_from_eVA3
from ...forces.properties import FORCES, VIRIAL
from ...state import RingPolymerExtension
from ..ensembles.base import Operator
from .beadforce import BeadForceEvaluator
from .estimators import _has_positive_volume, _stress_numerator
from ._noise_state import checked_draws, piston_state, seeded_state
from .ringpolymer import (
    _array_module,
    bead_to_mode,
    build_mode_matrix,
    mode_frequencies,
    mode_to_bead,
)

__all__ = [
    "CentroidDriftOp",
    "BeadKickOp",
    "ModePropagationOp",
    "PILELangevinOp",
    "BZPBarostatOUOp",
    "BZPBarostatKickOp",
    "BZPCentroidCellOp",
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

    def state_dict(self, state, conditions, *, pending_seed=None):
        return seeded_state(self, pending_seed)

    def load_state_dict(self, payload, state, conditions):
        self.draws = checked_draws(self, payload)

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
        # The seed, stream and draw index reconstruct noise on the same RNG backend.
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
        # The stream and counter reproduce draws with the same backend and algorithm.
        self.seed = None if seed is None else int(seed)
        self.draws = 0
        # Independent thermostats must draw from independent
        # streams; sharing one made the piston noise equal to
        # the first particle-noise component.
        # 独立恒温器必须来自独立流；共用一条会使活塞噪声等于粒子噪声首分量。
        self.stream_id = int(stream_id)
        self.velocity = 0.0
        self.mass: Optional[float] = None

    def state_dict(self, state, conditions, *, pending_seed=None):
        return {**seeded_state(self, pending_seed),
                **piston_state({"velocity": self.velocity, "mass": self.mass, "tau_p": self.tau_p})}

    def load_state_dict(self, payload, state, conditions):
        draws = checked_draws(self, payload)
        piston = piston_state(payload)
        if piston["tau_p"] != self.tau_p:
            raise ValueError("the recorded BZP tau_p differs from the target")
        self.draws, self.velocity, self.mass = draws, piston["velocity"], piston["mass"]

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
        volume = state.volume
        # Include the CUDA volume in the pressure readback. Validate before
        # returning a drive to the piston, including for direct operator calls.
        if xp is not cp and not _has_positive_volume(volume):
            raise ValueError("BZP pressure requires a finite, positive volume")
        numerator = _stress_numerator(kinetic, centroid_virial, xp.sum(packet.virial, axis=0),
                                      int(extension.P))
        pressure = xp.trace(numerator / volume) / 3.0
        if xp is cp:
            volume, pressure = cp.asnumpy(cp.stack((volume, pressure)))
            if not _has_positive_volume(volume):
                raise ValueError("BZP pressure requires a finite, positive volume")
        return float(pressure)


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


# Keep the definition-time descriptors and code objects for checkpoint checks.
_CHECKPOINT_OPERATORS = tuple(
    (cls, tuple((method.__name__, method, method.__code__) for method in methods))
    for cls, methods in (
        (BeadKickOp, (BeadKickOp.apply,)),
        (BZPBarostatKickOp, (BZPBarostatKickOp.apply, BZPBarostatKickOp._pressure)),
        (BZPBarostatOUOp, (BZPBarostatOUOp.apply, BZPBarostatOUOp.state_dict,
                           BZPBarostatOUOp.load_state_dict)),
        (BZPCentroidCellOp, (BZPCentroidCellOp.apply,)),
        (CentroidDriftOp, (CentroidDriftOp.apply,)),
        (ModePropagationOp, (ModePropagationOp.apply, ModePropagationOp._coefficients)),
        (PILELangevinOp, (PILELangevinOp.apply, PILELangevinOp.damping_rates,
                          PILELangevinOp.state_dict, PILELangevinOp.load_state_dict)),
    )
)


def _checkpoint_operator_methods(operator):
    """Find the registration by exact class identity."""
    operator_type = type(operator)
    return next(
        (methods for cls, methods in _CHECKPOINT_OPERATORS if operator_type is cls),
        (),
    )


def _uses_original_checkpoint_methods(operator, methods):
    """Check that the registered descriptors and bound methods are still active."""
    instance_fields = vars(operator)
    descriptors = vars(type(operator))
    for name, method, code in methods:
        if (name in instance_fields
                or descriptors.get(name) is not method
                or method.__code__ is not code):
            return False
        bound = getattr(operator, name, None)
        if (getattr(bound, "__func__", None) is not method
                or getattr(bound, "__self__", None) is not operator):
            return False
    return True
