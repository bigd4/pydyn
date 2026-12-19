"""Path-integral molecular dynamics operators.
路径积分分子动力学算子。

The physical force kicks the beads directly. A centroid drift and a normal-mode
propagator advance the free ring, with exact rotations or a full-step Cayley map.

物理力直接作用于各珠子。质心漂移和正常模传播器共同推进自由环，支持精确旋转和整步 Cayley 映射。

Every operator that touches bead data restores ``State.local.r``/``State.local.p`` through
``sync_from_beads`` before returning.  The kick and the thermostat both change
the centroid momentum, so the two representations would otherwise diverge after
the first step.

Effects name physical changes. Republishing an unchanged centroid from the
same bead data does not introduce an extra geometry event.

每个改动 bead 数据的算子在返回前都通过 ``sync_from_beads`` 恢复 ``State.local.r``/``State.local.p``。
力踢与恒温器都会改变质心动量，否则两种表示在第一步之后就会分叉。
"""

from collections import OrderedDict
import math
from threading import current_thread
from typing import Any, Optional, Tuple

import cupy as cp
import numpy as np

from ...constants import Constants
from ...forces.properties import FORCES
from ...state import RingPolymerExtension
from ..ensembles.base import Operator
from .beadforce import BeadForceEvaluator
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
    reads = ("atom.position", "atom.momentum", "atom.mass", "ring_polymer")
    modifies = ("atom.position", "ring_polymer")

    def apply(self, state: Any, context: Any, dt: float) -> None:
        """Drift the centroid and every bead by the same displacement.
        用同一段位移推进质心与所有 bead。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration in picoseconds. / 时间步长（ps）。
        """
        extension = _extension(state)
        drift = dt * state.local.p / state.local.m[:, None]
        state.local.r = state.local.r + drift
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
    reads = ("ring_polymer",)
    modifies = ("atom.momentum", "ring_polymer")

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
        extension.bead_p = (
            extension.bead_p + dt * packet.forces * Constants.e_to_mv2
        )
        extension.sync_from_beads(state)


class ModePropagationOp(Operator):
    """Advance the internal modes of a free ring polymer.
    推进自由环聚合物的内部模。

    Mode zero is advanced by CentroidDriftOp. Each internal harmonic mode
    rotates in its scaled position-momentum plane. The exact map uses angle
    omega*dt, and the Cayley map uses 2*atan(omega*dt/2). Both preserve the
    quadratic free-ring energy.

    Attributes:
        kind: ``"exact"`` or ``"cayley"``. / ``"exact"`` 或 ``"cayley"``。
        required_extensions: The ring polymer. / 环聚合物扩展。
        modifies: Bead coordinates and momenta change; the centroid does not.
            / bead 坐标与动量改变；质心不变。
    """

    planning_mode = "opaque"
    required_extensions = ("ring_polymer",)
    reads = ("ring_polymer", "atom.mass")
    modifies = ("atom.position", "atom.momentum", "ring_polymer")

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
        mass_omega = state.local.m[None, :, None] * omega[1:].reshape(-1, 1, 1)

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
    reads = ("ring_polymer", "atom.mass")
    modifies = ("atom.momentum", "ring_polymer")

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
            rng: Random source for the thermostat, used when no seed is set.
            seed: Optional nonnegative integer seed for reproducible noise.
            stream_id: Stream within the seeded noise sequence.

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
        self._explicit_seed = self.seed
        self._default_rng = None
        self.draws = 0
        self.stream_id = int(stream_id)

    def checkpoint_config(self):
        rng = self.rng
        if rng is None or self._explicit_seed is not None:
            identity = None
        elif rng is np.random or type(rng) is np.random.RandomState:
            identity = "numpy.RandomState"
        elif type(rng) is np.random.Generator:
            identity = "numpy." + type(rng.bit_generator).__name__
        elif type(rng) is cp.random.Generator:
            identity = type(rng.bit_generator).__name__
        else:
            raise TypeError("PILE RNG needs a supported checkpoint state interface")
        return {"tau": self.tau, "pilescale": self.pilescale, "seed": self._explicit_seed,
                "rng": identity, "stream_id": self.stream_id}

    def state_dict(self, state, conditions):
        rng = self.rng
        from .._random_checkpoint import cuda_generator_state

        random_state = None
        if self.seed is None:
            if rng is np.random or (rng is None and isinstance(state.local.r, np.ndarray)):
                random_state = np.random.get_state()
            elif type(rng) is np.random.RandomState:
                random_state = rng.get_state()
            elif type(rng) is np.random.Generator:
                random_state = rng.bit_generator.state
            elif type(rng) is cp.random.Generator:
                random_state = cuda_generator_state(rng)
            elif self._default_rng is not None:
                random_state = cuda_generator_state(self._default_rng)
        return {"seed": self.seed, "bound": getattr(self, "_trajectory_seed_bound", False),
                "draws": self.draws, "rng": random_state}

    def load_state_dict(self, payload, state, conditions):
        seed, bound, draws = payload["seed"], payload["bound"], payload["draws"]
        if (set(payload) != {"seed", "bound", "draws", "rng"} or type(draws) is not int or draws < 0 or type(bound) is not bool
                or (seed is not None and (type(seed) is not int or seed < 0))
                or (not bound and seed != self._explicit_seed)
                or (bound and (seed is None or self.rng is not None or self._explicit_seed is not None))):
            raise ValueError("Invalid PILE noise checkpoint")
        rng = self.rng
        random_state = payload["rng"]
        if random_state is not None:
            if rng is np.random or (rng is None and isinstance(state.local.r, np.ndarray)):
                np.random.set_state(random_state)
            elif type(rng) is np.random.RandomState:
                rng.set_state(random_state)
            elif type(rng) is np.random.Generator:
                rng.bit_generator.state = random_state
            elif type(rng) is cp.random.Generator or rng is None:
                from .._random_checkpoint import load_cuda_generator_state

                with state.local.r.device:
                    if rng is None:
                        rng = cp.random.default_rng(0)
                        load_cuda_generator_state(rng, random_state)
                        self._default_rng = rng
                    else:
                        load_cuda_generator_state(rng, random_state)
            else:
                raise ValueError("Invalid PILE checkpoint RNG configuration")
        self.seed, self._trajectory_seed_bound = seed, bound
        self.draws = draws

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
            rng = xp.random.default_rng((self.seed, self.stream_id, self.draws))
            self.draws += 1
        elif self.rng is None and xp is cp:
            if self._default_rng is None:
                self._default_rng = cp.random.default_rng(int(cp.random.randint(2**31)))
            rng = self._default_rng
        else:
            rng = self.rng if self.rng is not None else xp.random
        sigma = xp.sqrt(
            state.local.m[None, :, None]
            * Constants.kB
            * effective_temp
            * Constants.e_to_mv2
        )
        samples = rng.standard_normal((P, state.local.n_owned, 3))
        if xp is cp and isinstance(samples, np.ndarray):
            with extension.bead_p.device:
                samples = cp.asarray(samples)
        noise = samples * sigma
        modes_p = (
            c1.reshape(-1, 1, 1) * modes_p + c2.reshape(-1, 1, 1) * noise
        )
        extension.bead_p = mode_to_bead(modes_p, mode_matrix)
        extension.sync_from_beads(state)
