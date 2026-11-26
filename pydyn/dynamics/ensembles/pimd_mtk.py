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

__all__ = ["PIMDMTKNPT"]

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
        self.thermostat = PILELangevinOp(
            tau=self.tau_t, rng=None, seed=self.seed, stream_id=0
        )
        kick = BeadKickOp(force_evaluator)
        propagate = ModePropagationOp(kind)
        affine = _MTKCentroidCellOp(barostat)
        self.op_list = [
            (self.barostat_op, 0.5),
            (self.thermostat, 0.5),
            (kick, 0.5),
            (affine, 0.5),
            (propagate, 0.5),
            (affine, 0.5),
            (propagate, 0.5),
            (kick, 0.5),
            (self.thermostat, 0.5),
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
        if not state.has_extension("mttk_barostat"):
            self.barostat_op.extend_state(state, context)
        barostat = state.get_extension("mttk_barostat", required=True)
        xp = _array_module(barostat.W)
        barostat.W = xp.asarray(mass, dtype=xp.asarray(barostat.W).dtype)

    def step(self, state: Any, context: Any, dt: float, *, hooks: Any = ()) -> None:
        """Prepare the piston masses, then integrate one step."""
        if not state.has_extension("mttk_barostat"):
            self.prepare_barostat(state, context)
        super().step(state, context, dt, hooks=hooks)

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
