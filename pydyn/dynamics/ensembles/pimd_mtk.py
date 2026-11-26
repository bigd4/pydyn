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
Diagonal normal components only (``x``, ``y``, ``z``), with or without coupling.  The
shear components are accepted by :class:`BarostatConfig` but the PIMD-side affine flow for
them needs its own derivation, so they are refused rather than silently mis-integrated.

只支持对角法向分量（``x``/``y``/``z``），可有耦合。剪切分量虽被 :class:`BarostatConfig`
接受，但 PIMD 侧的仿射流需要另行推导，因此明确拒绝而不是静默错误积分。

Box coupling reaches the centroid only.  A quantum fluctuation is not tied to the cell --
the same scaling range the isotropic implementation fixes -- so the internal modes keep
their coordinates while the centroid follows the cell.

盒耦合只作用于质心。量子涨落不随盒子缩放（与各向同性实现确定的缩放范围一致），因此内部模坐标
不变，只有质心随盒流动。
"""

from __future__ import annotations

import math
from typing import Any, Optional

from ...constants import Constants
from ...context import pressure_from_eVA3
from ..beadforce import BeadForceEvaluator
from .barostat import BarostatConfig, NORMAL_COMPONENTS
from .pimd import (
    BeadKickOp,
    CentroidDriftOp,
    ModePropagationOp,
    PILELangevinOp,
    PIMDBase,
    _array_module,
    _extension,
    _extension_geometry,
)
from .nhc import NoseHooverChainThermostatOp  # noqa: F401  (kept for symmetry)

__all__ = ["PIMDMTKNPT", "PIMDMTKNPH"]

#: Adaptive flow of the centroid and the cell, driven by a per-component box rate.
#: 由逐分量盒速率驱动的质心与盒子仿射流。
class _MTKCentroidCellOp:
    """Centroid drift under the MTTK box rate, plus the cell update.

    ``r_c`` follows ``dr_c/dt = p_c/m + W^{-1} p_g · r_c`` and the cell follows
    ``dh/dt = W^{-1} p_g · h``, with ``W^{-1} p_g`` the symmetric strain-rate tensor built
    by :meth:`BarostatConfig.rate_tensor`.  Inactive components get a zero rate, so their
    cell entries are bitwise unchanged -- not merely small.

    ``r_c`` 按 ``dr_c/dt = p_c/m + W^{-1} p_g · r_c`` 演化，盒子按 ``dh/dt = W^{-1} p_g · h``
    演化；``W^{-1} p_g`` 是由 :meth:`BarostatConfig.rate_tensor` 构造的对称应变率张量。
    未激活分量的速率为零，因此对应的盒分量逐位不变——不是"变化很小"。
    """

    def __init__(self, config: BarostatConfig) -> None:
        self.config = config

    def apply(self, state: Any, context: Any, dt: float) -> None:
        barostat = state.get_extension("mttk_barostat", required=True)
        extension = _extension(state)
        xp = _array_module(extension.bead_r, state.box)

        rates = barostat.box_p / barostat.W
        rate_tensor = self.config.rate_tensor(rates)
        identity = xp.eye(3, dtype=rate_tensor.dtype)
        flow = identity + rate_tensor * dt

        centroid = extension.centroid_r()
        centroid_p = extension.centroid_p()
        mass = xp.asarray(state.m)[:, None]
        moved = centroid @ flow.T + (centroid_p / mass) * dt

        # Every bead shifts by the same amount, so the internal modes are untouched.
        # 每个 bead 平移相同的量，因此内部模不受影响。
        delta = moved - centroid
        extension.bead_r = extension.bead_r + delta[None, :, :]
        extension.sync_from_beads(state)

        state.box = xp.asarray(state.box) @ flow.T



def _target_tensor_from_mapping(values: dict, components: Any, xp: Any) -> Any:
    """Symmetric (3,3) target tensor in eV/A^3 from a resolved component mapping.

    由解析后的分量映射构造对称 (3,3) 目标张量，单位 eV/Å³。
    """
    from .barostat import COMPONENT_INDICES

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
    """Drive the box momentum from the centroid-virial stress.

    ``d box_p/dt = V * (p_cv - p_ext)``, evaluated per active component.  The ring
    polymer's own pressure estimator is the only valid target (the naive pressure carries
    a ``(P-1)*rho*kT`` offset), so the drive reads it rather than rebuilding a virial.

    由质心-维里应力驱动盒动量，按活跃分量逐项求值。环聚合物只有自己的压力估计量可作为目标
    （朴素压力带有 ``(P-1)·ρ·kT`` 偏置），因此驱动直接读它，而不是另建一个维里。
    """

    def __init__(self, ensemble: Any, config: BarostatConfig) -> None:
        self.ensemble = ensemble
        self.config = config

    def apply(self, state: Any, context: Any, dt: float) -> None:
        barostat = state.get_extension("mttk_barostat", required=True)
        xp = _array_module(barostat.box_p, barostat.W)

        stress_gpa = self.ensemble.get_stress(state, context)  # (3,3), compression +
        # The extension already holds the resolved target tensor, in eV/A^3; reading it
        # avoids re-resolving a scheduled target and cannot drift from what the barostat
        # chain itself is using.
        # 扩展已持有解析好的目标张量（eV/Å³）；直接读取可避免重新解析可调度目标，也不会与
        # 恒压器链本身使用的值产生偏差。
        conversion = pressure_from_eVA3(1.0, "GPa")
        # Resolve the target here rather than reading the extension: the extension field
        # is annotated as a tensor but receives the resolved *mapping*, so treating it as
        # an array fails deep inside float().  Resolving is also the honest source -- it is
        # the value the barostat chain itself uses for this step.
        # 在此解析目标而不是读扩展：扩展字段标注为张量，实际收到的却是解析后的**映射**，
        # 当成数组用会在 float() 深处失败。解析也才是诚实的来源——它就是恒压器链本步所用值。
        # ``context.target_stress`` is already the resolved mapping (eV/A^3) at the
        # current clock -- the context resolves it for every step -- so it is used
        # directly.  Calling ``resolve`` again on it fails: a mapping has no such method.
        # ``context.target_stress`` 已是当前时钟下解析好的映射（eV/Å³）——context 每步都会
        # 解析——因此直接使用。再对它调 ``resolve`` 会失败：映射没有该方法。
        target_stress = getattr(context, "target_stress", None)
        if target_stress is None:
            target_gpa = xp.zeros((3, 3), dtype=xp.float64)
        else:
            target_gpa = _target_tensor_from_mapping(
                target_stress, self.config.components, xp
            ) * conversion
        volume = float(state.volume)
        # (GPa - GPa) / (GPa per eV/A^3) * A^3 = eV
        mismatch = (stress_gpa - target_gpa) * volume / conversion
        # ``component_values`` returns a mapping; the array must follow the configured
        # component order, which is what ``box_p`` is laid out in.
        # ``component_values`` 返回映射；数组必须按配置的分量顺序排列，这正是 ``box_p`` 的布局。
        active = self.config.component_values(mismatch)
        ordered = [active[name] for name in self.config.components]
        barostat.box_p += dt * xp.asarray(ordered, dtype=barostat.box_p.dtype)


class PIMDMTKNPT(PIMDBase):
    """Anisotropic NPT for ring polymers, MTK barostat.

    环聚合物的各向异性 NPT，MTK 恒压器。

    Args:
        force_evaluator: Bead force evaluator. / bead 求力器。
        barostat: A :class:`BarostatConfig`. / 恒压器配置。
        tau_t: Particle thermostat coupling time in ps. / 粒子恒温器耦合时间（ps）。
        pressure: External pressure in GPa, used when ``barostat`` is isotropic and no
            tensor target is supplied. / 外压（GPa），仅在各向同性且未给张量目标时使用。
        seed: Seed for both noise streams. / 两个噪声流的种子。
    """

    def __init__(
        self,
        force_evaluator: BeadForceEvaluator,
        barostat: BarostatConfig,
        *,
        tau_t: float = 0.1,
        pressure: float = 0.0,
        seed: Optional[int] = None,
        kind: str = "exact",
    ) -> None:
        super().__init__(force_evaluator)
        if barostat.couple not in ("none", "xyz"):
            raise ValueError(
                f"PIMD-MTK supports couple='none' or 'xyz', got {barostat.couple!r}; "
                "the coupled shear modes need a separate derivation"
            )
        shear = tuple(c for c in barostat.components if c not in NORMAL_COMPONENTS)
        if shear:
            raise ValueError(
                f"shear components {shear} are not implemented for PIMD; only "
                f"{NORMAL_COMPONENTS} are supported"
            )
        self.config = barostat
        self.tau_t = float(tau_t)
        self.pressure = float(pressure)
        self.seed = None if seed is None else int(seed)

        from .nhc import MTTKNPTBarostatOp

        self.barostat_op = MTTKNPTBarostatOp(barostat)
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
        self.box_momentum = _MTKBoxMomentumOp(self, barostat)
        self.thermostat = PILELangevinOp(
            tau=self.tau_t, rng=None, seed=self.seed, stream_id=0
        )
        kick = BeadKickOp(force_evaluator)
        propagate = ModePropagationOp(kind)
        affine = _MTKCentroidCellOp(barostat)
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

    def step(self, state: Any, context: Any, dt: float, *, hooks: Any = ()) -> None:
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
        super().step(state, context, dt, hooks=hooks)

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Extended enthalpy for the MTK barostat, without a particle thermostat term.

        Mirrors :meth:`MTTKNPT.get_conserved_energy` term for term -- barostat chain,
        piston kinetic energy, external work -- on top of the ring-polymer Hamiltonian.
        The particle thermostat block is absent because this ensemble has none; an NPT
        subclass that adds one must add its own term, which is why this lives here rather
        than in a shared helper.

        逐项对应 :meth:`MTTKNPT.get_conserved_energy`（恒压器链、活塞动能、外部功），叠在
        环聚合物哈密顿量之上。粒子恒温器块不存在，因为本系综没有；若 NPT 子类补上恒温器，必须
        补上自己那一项——这正是它放在此处而非共享辅助函数的原因。

        Args:
            state: Simulation state. / 模拟状态。
            context: Resolved simulation context. / 已解析的模拟环境。

        Returns:
            The conserved enthalpy, or ``None`` when the target stress is not static.
        """
        from .barostat_work import external_work_energy

        internal = PIMDBase.get_conserved_energy(self, state, context)
        if internal is None:
            return None
        barostat = state.get_extension("mttk_barostat", required=True)
        work = barostat.static_external_work()
        if not getattr(context, "target_stress_is_static", False) or work is None:
            return None
        kT = Constants.kB * float(context.target_temp)
        xp = _array_module(barostat.box_p, barostat.W)
        chain = (
            xp.sum(barostat.p_xi**2 / barostat.R) / 2
            + barostat.pressure_dof * kT * barostat.xi[0]
            + kT * xp.sum(barostat.xi[1:])
        )
        piston = xp.sum(barostat.box_p**2 / barostat.W) / 2
        external = external_work_energy(work, state.box)
        return float(internal + chain + piston + external)

    def get_pressure(self, state: Any, context: Any) -> Optional[float]:
        """Centroid-virial pressure in GPa. / 质心-维里压力（GPa）。"""
        return self.get_estimators(state, context)["p_cv"]

    def get_stress(self, state: Any, context: Any, unit: str = "GPa") -> Any:
        """Centroid-virial stress tensor. / 质心-维里应力张量。"""
        from ...context import pressure_from_eVA3

        stress = self.get_estimators(state, context)["stress_cv"]
        if unit == "GPa":
            return stress
        return stress / pressure_from_eVA3(1.0, "GPa") * pressure_from_eVA3(1.0, unit)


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
