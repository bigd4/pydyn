"""Anisotropic (MTK) NPT for ring polymers.

Why MTK and not an anisotropy extension of BZP: the reference implementation offers
anisotropic cells through ``BaroMTK`` (the ``flexible`` mode) and ``BaroRGB`` (the
``anisotropic`` mode), never through ``BaroBZP``.  MTK is the one that suits a solid,
because RGB is documented as valid only within the elastic limit of small strains, and a
solid-liquid coexistence cell changes volume far more than that.

为什么用 MTK 而不是把 BZP 扩展成各向异性：参考实现把各向异性交给 ``BaroMTK``（``flexible``）
与 ``BaroRGB``（``anisotropic``），从不交给 ``BaroBZP``。MTK 适合固体——RGB 明确只在小应变
弹性极限内有效，而固液共存的盒子体积变化远超该范围。

Scope of this module
--------------------
All :class:`BarostatConfig` components (``x``, ``y``, ``z``, ``xy``, ``xz``, ``yz``) and
coupling modes (``none``, ``xy``, ``xz``, ``yz``, ``xyz``).  Diagonal-only configurations
use the exact per-axis exponential flow; configurations with shear components integrate the
symmetric strain-rate tensor spectrally so coupled/sheared axes evolve together while inactive
Cartesian axes stay bitwise unchanged.

支持 :class:`BarostatConfig` 的全部分量（``x``/``y``/``z``/``xy``/``xz``/``yz``）与耦合模式
（``none``/``xy``/``xz``/``yz``/``xyz``）。纯对角配置走逐轴精确指数流，含剪切分量时对对称应变率张量
做谱分解积分，在正确耦合剪切分量的同时保持未激活轴逐位不变。

Box coupling reaches the centroid only.  A quantum fluctuation is not tied to the cell --
the same scaling range the isotropic implementation fixes -- so the internal modes keep
their coordinates while the centroid follows the cell.

盒耦合只作用于质心。量子涨落不随盒子缩放（与各向同性实现确定的缩放范围一致），因此内部模坐标
不变，只有质心随盒流动。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from ...constants import Constants
from ...forces.properties import FORCES
from ..ensembles.barostat import (
    BarostatConfig,
    COMPONENT_AXES,
    COMPONENT_INDICES,
    COUPLING_COMPONENTS,
    NORMAL_COMPONENTS,
    _COMPILER_METHODS,
)
from ..ensembles.base import Operator
from ..ensembles.nhc import MTTKNPTBarostatOp
from .beadforce import BeadForceEvaluator
from .ensembles import PIMDBase
from .estimators import _has_positive_volume
from .operators import (
    CentroidDriftOp,
    ModePropagationOp,
    PILELangevinOp,
    _extension,
    _extension_geometry,
)
from .ringpolymer import _array_module

__all__ = ["PIMDMTKNPT", "PIMDMTKNPH"]


_BAROSTAT_BEHAVIOR = {
    **_COMPILER_METHODS,
    "validate": BarostatConfig.validate,
    "validate_specification": BarostatConfig.validate_specification,
    "active_normal_components": BarostatConfig.active_normal_components,
    "pressure_dof": BarostatConfig.pressure_dof,
}


@dataclass(frozen=True, eq=False, init=False)
class _PIMDBarostatConfig(BarostatConfig):
    """Read-only PIMD-MTK settings, shared by validation and every operator."""

    components: tuple[str, ...]
    couple: str
    component_taus: tuple[float, ...]

    validate_specification = _BAROSTAT_BEHAVIOR["validate_specification"]
    rate_tensor = _BAROSTAT_BEHAVIOR["rate_tensor"]
    component_values = _BAROSTAT_BEHAVIOR["component_values"]
    coupled_values = _BAROSTAT_BEHAVIOR["coupled_values"]
    active_normal_components = _BAROSTAT_BEHAVIOR["active_normal_components"]

    def __init__(self, components, couple="none", p_tau=1.0):
        validated = BarostatConfig(components, couple, p_tau)
        for name in ("components", "couple", "component_taus"):
            object.__setattr__(self, name, getattr(validated, name))

    @property
    def pressure_dof(self) -> int:
        coupled = COUPLING_COMPONENTS[self.couple]
        if coupled:
            return len(self.components) - len(coupled) + 1
        return len(self.components)

    def validate(self, state: Any, context: Any) -> None:
        """Require a positive signed volume before binding or using external work."""
        _BAROSTAT_BEHAVIOR["validate"](self, state, context)
        box = state.box
        if box is not None and box.shape == (3, 3):
            xp = _array_module(box)
            determinant = xp.linalg.det(box)
            if bool(xp.isfinite(box).all() & xp.isfinite(determinant) & (determinant > 0.0)):
                return
        raise ValueError("PIMD-MTK requires a finite, right-handed cell with a positive determinant")

    def validate_extension(self, barostat: Any) -> None:
        if (
            barostat.components != self.components
            or barostat.component_taus != self.component_taus
            or barostat.pressure_dof != self.pressure_dof
        ):
            raise ValueError("Existing barostat extension does not match the PIMD-MTK config")
        _validate_bound_coupling(barostat, self.couple)


def _as_pimd_barostat_config(barostat: BarostatConfig) -> _PIMDBarostatConfig:
    if type(barostat) is _PIMDBarostatConfig:
        return barostat
    if type(barostat) is not BarostatConfig:
        raise TypeError("PIMD-MTK requires a built-in BarostatConfig without subclass overrides")
    if any(
        name in vars(barostat) or getattr(BarostatConfig, name) is not original
        for name, original in _BAROSTAT_BEHAVIOR.items()
    ):
        raise TypeError("PIMD-MTK does not support custom BarostatConfig methods")
    components = tuple(barostat.components)
    component_taus = tuple(barostat.component_taus)
    if len(components) != len(component_taus):
        raise ValueError("BarostatConfig requires one damping time per component")
    return _PIMDBarostatConfig(
        components=components,
        couple=barostat.couple,
        p_tau=dict(zip(components, component_taus)),
    )


def _validate_bound_coupling(barostat: Any, couple: str) -> None:
    previous = getattr(barostat, "_pimd_couple", None)
    if previous is not None and previous != couple:
        raise ValueError(
            f"Existing barostat extension has couple={previous!r}, "
            f"cannot reuse with couple={couple!r}"
        )


def _exprel(x: Any, xp: Any) -> Any:
    """Compute ``(exp(x) - 1) / x`` with a stable zero limit."""
    small = xp.abs(x) < 1e-12
    safe = xp.where(small, 1.0, x)
    return xp.where(small, 1.0 + x / 2.0 + x * x / 6.0, xp.expm1(safe) / safe)


def _has_shear(config: BarostatConfig) -> bool:
    return any(component not in NORMAL_COMPONENTS for component in config.components)


def _active_axes(config: BarostatConfig) -> tuple[int, ...]:
    axes = set()
    for component in config.components:
        axes.update(COMPONENT_AXES[component])
    return tuple(sorted(axes))


def _evolve_diagonal_linear(
    rates: Any,
    array: Any,
    dt: float,
    source: Any = None,
    *,
    xp: Any,
) -> Any:
    """Exact solution of ``dX/dt = diag(rates) * X + source`` per Cartesian axis."""
    z = rates * dt
    evolved = array * xp.exp(z)[None, :]
    if source is not None:
        evolved = evolved + dt * source * _exprel(z, xp)[None, :]
    return evolved


def _evolve_symmetric_linear(
    matrix: Any,
    array: Any,
    dt: float,
    source: Any = None,
    *,
    active_axes: tuple[int, ...] = (0, 1, 2),
    xp: Any,
) -> Any:
    """Exact solution of ``dX/dt = X @ A + source`` for symmetric ``A``.

    Completely inactive axes bypass eigendecomposition so uncoupled columns
    stay bitwise unchanged when ``source is None``.
    """
    sym = 0.5 * (matrix + matrix.T)
    eigvals, basis = xp.linalg.eigh(sym)
    evolved = (array @ basis) * xp.exp(eigvals * dt)[None, :]
    if source is not None:
        evolved = evolved + dt * (source @ basis) * _exprel(eigvals * dt, xp)[None, :]
    result = evolved @ basis.T
    inactive = [axis for axis in range(3) if axis not in active_axes]
    if inactive:
        if source is None:
            result[:, inactive] = array[:, inactive]
        else:
            result[:, inactive] = array[:, inactive] + dt * source[:, inactive]
    return result


#: Adaptive flow of the centroid and the cell, driven by a per-component box rate.
#: 由逐分量盒速率驱动的质心与盒子仿射流。
class _MTKCentroidCellOp:
    """Centroid drift under the MTTK box rate, plus the cell update.

    ``r_c`` follows ``dr_c/dt = p_c/m + W^{-1} p_g · r_c`` and the cell follows
    ``dh/dt = W^{-1} p_g · h``, integrated analytically so inactive axes remain
    bitwise unchanged.

    ``r_c`` 按 ``dr_c/dt = p_c/m + W^{-1} p_g · r_c`` 演化，盒子按 ``dh/dt = W^{-1} p_g · h``
    演化；解析积分保证未激活轴逐位不变。
    """

    def __init__(self, config: BarostatConfig) -> None:
        self.config = config
        self._shear = _has_shear(config)
        self._axes = _active_axes(config)

    def _bind_piston(self, state: Any) -> Any:
        barostat = state.get_extension("mttk_barostat", required=True)
        _validate_bound_coupling(barostat, self.config.couple)
        barostat._pimd_couple = self.config.couple
        return barostat

    def extend_state(self, state: Any, context: Any) -> None:
        """Bind the cell-flow coupling to the piston created by the preceding chain."""
        self._bind_piston(state)

    def apply(self, state: Any, context: Any, dt: float) -> None:
        barostat = self._bind_piston(state)
        extension = _extension(state)
        xp = _array_module(extension.bead_r, state.box)

        rates = barostat.box_p / barostat.W
        rate_tensor = xp.asarray(self.config.rate_tensor(rates))
        centroid = extension.centroid_r()
        centroid_p = extension.centroid_p()
        mass = xp.asarray(state.m)[:, None]
        box = xp.asarray(state.box)

        if self._shear:
            moved = _evolve_symmetric_linear(
                rate_tensor, centroid, dt, centroid_p / mass,
                active_axes=self._axes, xp=xp,
            )
            next_box = _evolve_symmetric_linear(
                rate_tensor, box, dt, active_axes=self._axes, xp=xp,
            )
        else:
            diag_rates = xp.diagonal(rate_tensor)
            moved = _evolve_diagonal_linear(
                diag_rates, centroid, dt, centroid_p / mass, xp=xp
            )
            next_box = _evolve_diagonal_linear(diag_rates, box, dt, xp=xp)

        # Every bead shifts by the same amount, so the internal modes are untouched.
        # 每个 bead 平移相同的量，因此内部模不受影响。
        delta = moved - centroid
        extension.bead_r = extension.bead_r + delta[None, :, :]
        extension.sync_from_beads(state)
        state.box = next_box


class _MTKBeadKickOp(Operator):
    """Advance bead momenta by forces, with MTK cell coupling on the centroid.

    用物理力推进每个 bead 的动量，并在质心上施加与经典 ``MomentumOp`` 一致的 MTK 盒速率耦合。
    """

    planning_mode = "opaque"
    required_properties = (FORCES,)
    required_extensions = ("ring_polymer", "mttk_barostat")
    modifies = ("p", "ring_polymer")

    def __init__(self, force_evaluator: BeadForceEvaluator, config: BarostatConfig) -> None:
        self.force_evaluator = force_evaluator
        self.config = config
        self._shear = _has_shear(config)
        self._axes = _active_axes(config)

    def apply(self, state: Any, context: Any, dt: float) -> None:
        extension = _extension(state)
        barostat = state.get_extension("mttk_barostat", required=True)
        packet = self.force_evaluator.compute(state, context, properties=(FORCES,))
        xp = _array_module(packet.forces, extension.bead_p)

        rates = barostat.box_p / barostat.W
        rate_tensor = xp.asarray(self.config.rate_tensor(rates))
        active_normals = self.config.active_normal_components
        if active_normals:
            mtk_rate = sum(
                rates[self.config.components.index(name)]
                for name in active_normals
            ) / (len(active_normals) * int(state.N))
            for name in active_normals:
                axis = COMPONENT_INDICES[name][0]
                rate_tensor[axis, axis] = rate_tensor[axis, axis] + mtk_rate

        forces = xp.asarray(packet.forces)
        centroid_p = extension.centroid_p()
        centroid_f = forces.mean(axis=0)
        internal_p = extension.bead_p - centroid_p[None, :, :]
        internal_f = forces - centroid_f[None, :, :]

        if self._shear:
            new_centroid_p = _evolve_symmetric_linear(
                -rate_tensor, centroid_p, dt, Constants.e_to_mv2 * centroid_f,
                active_axes=self._axes, xp=xp,
            )
        else:
            new_centroid_p = _evolve_diagonal_linear(
                -xp.diagonal(rate_tensor), centroid_p, dt,
                Constants.e_to_mv2 * centroid_f, xp=xp,
            )
        new_internal_p = internal_p + dt * internal_f * Constants.e_to_mv2
        extension.bead_p = new_centroid_p[None, :, :] + new_internal_p
        extension.sync_from_beads(state)


def _target_tensor_from_mapping(values: dict, components: Any, xp: Any) -> Any:
    """Symmetric (3,3) target tensor in eV/A^3 from a resolved component mapping.

    由解析后的分量映射构造对称 (3,3) 目标张量，单位 eV/Å³。
    """
    from ..ensembles.barostat import COMPONENT_INDICES

    tensor = xp.zeros((3, 3), dtype=xp.float64)
    for component in components:
        if component not in values:
            continue
        raw = values[component]
        # A scheduled target can arrive as a schedule object rather than a number; only a
        # real number is a resolved target.  Failing loudly here beats writing a dict into
        # a float tensor and dying later inside float().
        # 可调度目标可能以调度对象而非数值到达；只有真正的数值才是已解析目标。在此明确失败，
        # 好过把 dict 写进浮点张量、再在 float() 深处崩溃。
        if not isinstance(raw, (int, float)):
            raise TypeError(
                f"target stress component {component!r} is not resolved: "
                f"got {type(raw).__name__} {raw!r}"
            )
        i, j = COMPONENT_INDICES[component]
        tensor[i, j] = float(raw)
        tensor[j, i] = float(raw)
    return tensor


class _MTKBoxMomentumOp:
    """Drive the box momentum, mirroring the classical MTK formula term for term.

    The classical ``BoxMomentumOp`` cannot be reused directly -- it indexes a plain result
    dict while the bead evaluator returns a packet -- but its *arithmetic* is the
    reference, so this repeats it on the bead quantities: the physical virial is the bead
    sum divided by P, and the kinetic term is ``State.kinetic_virial``, which for a ring
    polymer is built from the centroid momenta.

    经典 ``BoxMomentumOp`` 无法直接复用（它对字典取键，而 bead 求值器返回力包），但它的**算术**
    才是参照，因此这里在 bead 量上重做：物理维里是 bead 求和除以 P，动能项是
    ``State.kinetic_virial``——对环聚合物而言由质心动量构成。

    The MTK correction on the active normals is not decoration.  Without it the sampled
    volume does not belong to the ensemble, and that showed up as a 15 % expansion plus a
    2 % enthalpy drift on a lattice that should sit near equilibrium.

    活跃法向上的 MTK 修正是必需的。缺了它采到的体积不属于该系综——表现为本应接近平衡的晶格
    膨胀 15%、焓漂移 2%。
    """

    def __init__(self, ensemble: Any, config: BarostatConfig) -> None:
        self.ensemble = ensemble
        self.config = config

    def apply(self, state: Any, context: Any, dt: float) -> None:
        barostat = state.get_extension("mttk_barostat", required=True)
        xp = _array_module(barostat.box_p, barostat.W)

        # Use the ensemble's own centroid-virial stress, in eV/A^3 and positive in
        # compression.  Building a different virial here would decouple the drive from the
        # pressure the caller and the diagnostics see -- the barostat would then be pushing
        # against a quantity nobody else reports.
        # 使用系综自身的质心-维里应力（eV/Å³，压缩为正）。在此另建一个维里会让驱动与调用方和
        # 诊断所见的压力脱钩——恒压器就会去推一个别人看不到的量。
        stress_eVA3 = self.ensemble.get_stress(state, context, unit="eV/A^3")
        volume = float(state.volume)
        drives = self.config.component_values(xp.asarray(stress_eVA3) * volume)
        kinetic = xp.asarray(state.kinetic_virial)

        work = barostat.static_external_work()
        if getattr(context, "target_stress_is_static", False) and work is not None:
            from ..ensembles.barostat_work import external_work_gradient_tensor

            gradient = external_work_gradient_tensor(work, state.box)
            external = self.config.component_values(gradient)
            for component in self.config.components:
                drives[component] -= external[component]
        else:
            target = getattr(context, "target_stress", {}) or {}
            for component in self.config.components:
                if component in target:
                    drives[component] -= volume * float(target[component])

        # The MTK correction the classical path applies to the active normals.
        # 经典路径施加于活跃法向的 MTK 修正。
        active = self.config.active_normal_components
        if active:
            normal_kinetic = self.config.component_values(kinetic)
            correction = sum(normal_kinetic[name] for name in active) / (
                len(active) * int(state.N)
            )
            for component in active:
                drives[component] += correction

        coupled = self.config.coupled_values(drives)
        ordered = [coupled[name] for name in self.config.components]
        barostat.box_p += dt * xp.asarray(ordered, dtype=barostat.box_p.dtype)


class PIMDMTKNPT(PIMDBase):
    """Anisotropic NPT for ring polymers, MTK barostat.

    环聚合物的各向异性 NPT，MTK 恒压器。

    The cell must be finite and right-handed with a positive determinant.
    晶胞必须有限且为右手系，行列式必须为正。

    Construction takes a read-only snapshot of the built-in barostat configuration.
    构造时将内置恒压器配置保存为只读快照。

    Args:
        force_evaluator: Bead force evaluator. / bead 求力器。
        barostat: A :class:`BarostatConfig`. / 恒压器配置。
        tau_t: Particle thermostat coupling time in ps. / 粒子恒温器耦合时间（ps）。
        seed: Seed for the particle thermostat stream. / 粒子恒温器种子。
    """

    _variable_cell = True

    @property
    def config(self) -> BarostatConfig:
        """Read-only configuration shared by the MTK operators."""
        return self._config

    def __init__(
        self,
        force_evaluator: BeadForceEvaluator,
        barostat: BarostatConfig,
        *,
        tau_t: float = 0.1,
        seed: Optional[int] = None,
        kind: str = "exact",
    ) -> None:
        super().__init__(force_evaluator)
        self._config = _as_pimd_barostat_config(barostat)
        self.tau_t = float(tau_t)
        self.seed = None if seed is None else int(seed)

        self.barostat_op = MTTKNPTBarostatOp(self._config)
        # The barostat chain advances the piston *thermostat*; it never touches box_p.
        # Without an explicit drive the box momentum stays exactly zero, the cell never
        # moves, and the run still looks successful.  A device run caught that as
        # box_p == [0, 0, 0].
        #
        # The classical BoxMomentumOp cannot be reused: it indexes a plain result dict
        # (``results[VIRIAL]``) while the bead evaluator returns a packet, and its drive
        # is built from a single-configuration virial.  The ring polymer needs the
        # centroid-virial tensor, which is what the pressure estimator already uses.
        # 恒压器链推进的是活塞**恒温器**，从不改动 box_p。没有显式驱动，盒动量恒为零、盒子
        # 永不移动，而运行看起来仍然是成功的。
        #
        # 经典 BoxMomentumOp 无法复用：它对普通结果字典取键（``results[VIRIAL]``），而 bead
        # 求值器返回力包；它的驱动基于单构型维里，而环聚合物需要质心-维里张量——正是压力估计量
        # 已经在用的那个。
        self.box_momentum = _MTKBoxMomentumOp(self, self._config)
        self.thermostat = PILELangevinOp(
            tau=self.tau_t, rng=None, seed=self.seed, stream_id=0
        )
        kick = _MTKBeadKickOp(force_evaluator, self._config)
        propagate = ModePropagationOp(kind)
        affine = _MTKCentroidCellOp(self._config)
        # Order follows the classical MTTKNPT chain: the box momentum is driven at both
        # ends, around the particle and cell updates.
        # 顺序照经典 MTTKNPT 链：盒动量在两端被驱动，围绕粒子与盒子更新。
        self.op_list = [
            (self.barostat_op, 0.5),
            (self.box_momentum, 0.5),
            (self.thermostat, 0.5),
            (kick, 0.5),
            (affine, 0.5),
            (propagate, 0.5),
            (affine, 0.5),
            (propagate, 0.5),
            (kick, 0.5),
            (self.thermostat, 0.5),
            (self.box_momentum, 0.5),
            (self.barostat_op, 0.5),
        ]

    def check_constraints(self, constraints: Any) -> None:
        if constraints:
            if 0 < len(self.config.active_normal_components) < 3:
                raise ValueError(
                    "projected 1-axis/2-axis PIMD-MTK barostats do not support "
                    "momentum constraints"
                )
            raise ValueError(
                "PIMD-MTK barostats do not support momentum constraints "
                "(RemoveCOMMomentum); kinetic normalization assumes unconstrained 3N"
            )

    def validate_context(self, context: Any) -> None:
        """Validate schedule-level barostat requirements and constraint compatibility."""
        self.config.validate_specification(context)
        self.check_constraints(getattr(context, "constraints", ()))

    def check_preconditions(self, state: Any, context: Any) -> None:
        """Verify the cell, active axes, coupled schedules and bound work before any writes."""
        super().check_preconditions(state, context)
        config = self._config
        configured = (MTTKNPTBarostatOp, _MTKBoxMomentumOp, _MTKBeadKickOp, _MTKCentroidCellOp)
        if any(op.config is not config for op, _ in self.op_list if isinstance(op, configured)):
            raise ValueError("PIMD-MTK operators must share the ensemble's barostat config")
        config.validate_specification(context)
        resolve = getattr(context, "resolve", None)
        conditions = resolve(step=0, time=0.0) if callable(resolve) else context
        config.validate(state, conditions)
        targets = conditions.target_stress
        coupled = COUPLING_COMPONENTS[config.couple]
        if coupled and any(targets[name] != targets[coupled[0]] for name in coupled[1:]):
            raise ValueError("coupled barostat axes require equal resolved pressures")
        barostat = state.get_extension("mttk_barostat")
        if barostat is None:
            return
        config.validate_extension(barostat)
        reference = barostat.reference_target_stress
        if conditions.target_stress_is_static != (reference is not None):
            raise ValueError("the MTK target schedule is incompatible with the bound external work")
        if reference is not None:
            if barostat.reference_volume is None or not _has_positive_volume(barostat.reference_volume):
                raise ValueError("PIMD-MTK requires a finite, positive determinant for the reference cell")
            host = reference.get() if hasattr(reference, "get") else reference
            if any(host[COMPONENT_INDICES[name]] != targets[name] for name in config.components):
                raise ValueError("the static MTK pressure differs from the bound reference target")

    def prepare_barostat(self, state: Any, context: Any) -> None:
        """Set the per-component piston masses from the reference temperature.

        The mass follows the reference implementation, which notes that "the barostat
        temperature is nbeads times the physical T":

            W_i = tau_i^2 * (P*N) * k_B * T_phys

        ``P*N`` -- the bead-expanded atom count -- is what makes this differ from the
        classical ``(N+1)*kT*tau^2``.  Using the classical mass here would leave the
        piston inertia too small by a factor of P and the sampled volume wrong.

        质量照参考实现（其中注明"恒压器温度是 bead 数乘以物理 T"）：

            W_i = tau_i^2 * (P*N) * k_B * T_phys

        ``P*N``——按 bead 展开的原子数——正是它与经典 ``(N+1)*kT*tau^2`` 的区别。用经典质量
        会让活塞惯性小 P 倍，采到的体积因此是错的。
        """
        self.check_preconditions(state, context)
        extension = _extension_geometry(state)
        reference = extension.T_ref if extension.T_ref is not None else context.target_temp
        atoms = int(state.m.shape[0])
        beads = int(extension.P)
        kT = Constants.kB * float(reference)
        taus = self.config.component_taus
        mass = [tau * tau * (beads * atoms) * kT for tau in taus]
        # The barostat extension holds W, and extend_state seeds it from the classical
        # formula; overwrite before the first step so the P factor is not lost.
        # 恒压器扩展持有 W，而 extend_state 用经典公式初始化；在首步之前覆盖，避免丢掉 P 因子。
        barostat = state.get_extension("mttk_barostat", required=True)
        xp = _array_module(barostat.W)
        barostat.W = xp.asarray(mass, dtype=xp.asarray(barostat.W).dtype)

    def _prepare_step(self, state: Any, context: Any) -> None:
        """Enforce the PIMD piston masses, then integrate one step.

        ``Simulation.initialize`` calls ``extend_state`` before the first step, and that
        seeds ``W`` from the *classical* ``(N+1)*kT*tau^2``.  Guarding this on "the
        extension does not exist yet" therefore never fired: the extension always exists
        by the time a step runs, so the classical mass survived and the piston inertia was
        too small by exactly P.  A device run caught it as a mass ratio of 0.251 for P=4,
        and the frozen cell was the same bug, not a separate one.

        The check is on the value, not the presence: rewriting the mass every step is
        cheap and keeps the invariant independent of how the extension was created.

        ``Simulation.initialize`` 会在首步之前调用 ``extend_state``，而它用**经典**公式
        ``(N+1)*kT*tau^2`` 初始化 ``W``。因此"扩展还不存在"这个判据永远不会成立：跑步进时
        扩展总是已存在，经典质量被保留下来，活塞惯性正好小了 P 倍。设备运行以 P=4 时质量比
        0.251 暴露了它，盒子不动是同一个 bug 而非另一个。

        判据改为检查数值而非存在性：每步重写质量开销很小，且让这一不变式不依赖扩展如何创建。
        """
        self.prepare_barostat(state, context)

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Return ``None`` because PILE-L exchanges heat without a tracked bath term.

        返回 ``None``：PILE-L 会与热浴交换热量且未记录累计热量，因此 NPT 无守恒量。
        """
        return None


class PIMDMTKNPH(PIMDMTKNPT):
    """Isenthalpic-isobaric PIMD: the MTK cell without a particle thermostat.

    环聚合物的等焓等压系综：没有粒子恒温器的 MTK 盒子。

    LAMMPS's ``fix pimd/langevin ensemble nph`` is exactly this pairing --
    ``tstat_flag = 0`` with ``pstat_flag = 1`` -- so the definition matches the reference
    implementation rather than being inferred from the classical case.

    LAMMPS 的 ``fix pimd/langevin ensemble nph`` 正是这一组合——``tstat_flag=0`` 且
    ``pstat_flag=1``——因此该定义对齐参考实现，而不是从经典情形推断而来。

    The operator list is the parent's with the PILE-L thermostat step removed.  The
    barostat chain stays: it thermostats the cell degrees of freedom, which is a different
    object from the particle thermostat and is present in NPH.

    算子链是父类的链去掉 PILE-L 恒温器那一步。恒压器链保留：它给盒子自由度调温，与粒子恒温器
    是不同的对象，在 NPH 中存在。
    """

    def __init__(self, force_evaluator: Any, barostat: BarostatConfig, **kwargs: Any) -> None:
        super().__init__(force_evaluator, barostat, **kwargs)
        # Drop only the particle thermostat operators; every other step keeps its place.
        # 只去掉粒子恒温器算子，其余步骤位置不变。
        self.op_list = [
            (op, weight)
            for op, weight in self.op_list
            if not isinstance(op, PILELangevinOp)
        ]
        self.thermostat = None

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Extended enthalpy ``H_RP/P + barostat_chain + piston_KE + external_work`` in eV.

        扩展焓 ``H_RP/P + 恒压器链 + 活塞动能 + 外功``（eV）。
        Scheduled temperature or stress targets yield ``None``.
        """
        from ..ensembles.barostat_work import external_work_energy

        if (
            not getattr(context, "target_stress_is_static", False)
            or not getattr(context, "target_temp_is_static", True)
        ):
            return None
        barostat = state.get_extension("mttk_barostat", required=True)
        work = barostat.static_external_work()
        if work is None:
            return None
        self.check_preconditions(state, context)
        P = int(_extension_geometry(state).P)
        internal = self.get_ring_polymer_hamiltonian(state, context)
        kT = Constants.kB * float(context.target_temp)
        xp = _array_module(barostat.box_p, barostat.W)
        chain = (
            xp.sum(barostat.p_xi**2 / barostat.R) / 2
            + barostat.pressure_dof * kT * barostat.xi[0]
            + kT * xp.sum(barostat.xi[1:])
        )
        piston = xp.sum(barostat.box_p**2 / barostat.W) / 2
        external = external_work_energy(work, state.box)
        return float(internal / P + chain + piston + external)
