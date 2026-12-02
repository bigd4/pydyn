"""Isenthalpic-isobaric ensemble (NPH), MTK formulation.

What NPH removes, and what it does not
--------------------------------------
LAMMPS defines ``fix nph`` as ``fix npt`` with the *particle* thermostat removed, while
the chain that thermostats the barostat degrees of freedom (``pchain``, default 3) stays.
Its conserved quantity carries the piston-chain energy and omits only the particle
thermostat term:

    H = PE + KE
      + [ 0.5*sum(p_eta^2/R) + pdof*kT*eta[0] + kT*sum(eta[1:]) ]   barostat chain
      + 0.5*sum(box_p^2/W)                                           piston kinetic
      + external work (P*V)                                          P*V

LAMMPS 把 ``fix nph`` 定义为"去掉**粒子**恒温器的 ``fix npt``"，而给恒压器自由度调温的那条链
（``pchain``，默认 3）**保留**。其守恒量含活塞链能量，只少了粒子恒温器那一项。

This is deliberately *not* "delete both thermostats": the piston chain is what makes the
volume distribution correspond to the ensemble rather than to a bare Hoover barostat,
whose distribution differs by a factor of 1/V (LAMMPS documentation, ``fix_nh``).

这里刻意**不是**"两个恒温器都删掉"：活塞链正是让体积分布对应正确系综的东西；只保留裸
Hoover 恒压器时分布会差一个 1/V 因子（LAMMPS ``fix_nh`` 文档）。
"""

from __future__ import annotations

from typing import Any, Optional

import cupy as cp

from ...constants import Constants
from .barostat import (
    BarostatConfig, COUPLING_COMPONENTS, _independent_pressure_dof, _projected_momentum_rate_tensor,
)
from .barostat_work import external_work_energy
from .npt import BoxMomentumOp, BoxOp, MomentumOp, PositionOp, _configured_evolution
from .nhc import MTTKNPTBarostatOp
from .base import Ensemble

__all__ = ["MTTKNPH"]


def _check_old_coupling(config, pressure_dof):
    """Only adopt an untagged piston when historical metadata identifies its coupling."""
    candidates = []
    damping = dict(zip(config.components, config.component_taus))
    for name, axes in COUPLING_COMPONENTS.items():
        if any(axis not in damping for axis in axes) or len({damping[axis] for axis in axes}) > 1:
            continue
        # Before NPH tracked independent pistons, only full xyz coupling of
        # exactly the three normal components received a distinct degree count.
        old_dof = 1 if name == "xyz" and config.components == ("x", "y", "z") else len(damping)
        if old_dof == pressure_dof:
            candidates.append(name)
    if candidates != [config.couple]:
        raise ValueError("The legacy barostat extension does not establish the configured coupling")


class _NPHBarostatOp(MTTKNPTBarostatOp):
    """Check the live piston binding before its first momentum or chain update."""

    def _check_piston(self, piston, *, allow_legacy=False):
        config = self.config
        if (piston.components != config.components or piston.component_taus != config.component_taus
                or piston.pressure_dof != _independent_pressure_dof(config)):
            raise ValueError("Existing barostat extension does not match the NPH configuration")
        if hasattr(piston, "_pimd_couple"):
            raise ValueError("Classical NPH cannot reuse a PIMD barostat extension")
        couple = getattr(piston, "_nph_couple", None)
        if couple is None and allow_legacy:
            _check_old_coupling(config, piston.pressure_dof)
        elif couple != config.couple:
            raise ValueError("Existing barostat extension has a different NPH coupling")

    def extend_state(self, state, context):
        piston = state.get_extension("mttk_barostat")
        if piston is not None:
            self._check_piston(piston, allow_legacy=True)
        self._extend_state(state, context, _independent_pressure_dof(self.config))
        state.get_extension("mttk_barostat", required=True)._nph_couple = self.config.couple

    def apply(self, state, context, dt):
        self._check_piston(state.get_extension("mttk_barostat", required=True))
        super().apply(state, context, dt)


class _NPHMomentumOp(MomentumOp):
    """Match the momentum correction to the active-axis kinetic piston drive."""

    def _apply_forces(self, state, context, dt, forces):
        if len(self.config.active_normal_components) in (0, 3):
            return super()._apply_forces(state, context, dt, forces)
        piston = state.get_extension("mttk_barostat", required=True)
        rates = piston.box_p / piston.W
        tensor = _projected_momentum_rate_tensor(self.config, rates, state.N)
        state.p = _configured_evolution(
            self.config, -tensor, state.p, dt, Constants.e_to_mv2 * forces
        )


class MTTKNPH(Ensemble):
    """Classical NPH: MTTK barostat, piston chain kept, particle thermostat removed.

    经典 NPH：MTTK 恒压器，保留活塞链，去掉粒子恒温器。

    Args:
        barostat: Cell configuration. / 盒子配置。
        force_evaluator: Classical force evaluator. / 经典力求值器。
    """

    def __init__(self, barostat: BarostatConfig, force_evaluator: Any) -> None:
        self.force_evaluator = force_evaluator
        self.barostat = barostat
        self.barostat_op = _NPHBarostatOp(barostat)
        box_momentum = BoxMomentumOp(force_evaluator, barostat)

        # Same sequence as MTTKNPT with the particle thermostat step removed.  No
        # thermostat object is created at all, so no ``nh_thermostat`` extension exists --
        # which is exactly what makes this NPH rather than NPT.
        # 与 MTTKNPT 相同的序列，去掉粒子恒温器那一步。完全不创建恒温器对象，因此不存在
        # ``nh_thermostat`` 扩展——这正是它成为 NPH 而非 NPT 的原因。
        self.op_list = [
            (self.barostat_op, 0.5),
            (box_momentum, 0.5),
            (_NPHMomentumOp(force_evaluator, barostat), 0.5),
            (PositionOp(barostat), 1.0),
            (BoxOp(barostat), 1.0),
            (_NPHMomentumOp(force_evaluator, barostat), 0.5),
            (box_momentum, 0.5),
            (self.barostat_op, 0.5),
        ]

    def validate_context(self, context: Any) -> None:
        """Validate schedule-level barostat requirements."""
        self.barostat.validate_specification(context)

    def get_pressure(self, state: Any, context: Any) -> float:
        """Instantaneous pressure in GPa. / 瞬时压力（GPa）。

        Delegates to the same centroid-free path MTTKNPT uses: the stress tensor from the
        virial, traced over three components.
        与 MTTKNPT 相同的路径：由维里得到的应力张量取三分量之迹。
        """
        stress = self.get_stress(state, context, unit="GPa")
        return float(cp.trace(stress) / 3)

    def get_stress(self, state: Any, context: Any, unit: str = "GPa") -> Any:
        """Pressure tensor from the virial, positive in compression.
        由维里得到的压力张量，压缩为正。
        """
        from ...context import pressure_from_eVA3
        from pydyn.forces.properties import VIRIAL

        results = self.force_evaluator.compute(state, context, properties=[VIRIAL])
        virial = results[VIRIAL]
        total = virial + state.kinetic_virial
        conversion = pressure_from_eVA3(1.0, unit)
        return total / state.volume * conversion

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Conserved enthalpy in eV, without the particle thermostat term.

        守恒焓（eV），不含粒子恒温器项。

        Mirrors :meth:`MTTKNPT.get_conserved_energy` term for term, minus the thermostat
        block.  Everything else -- the barostat chain, the piston kinetic energy and the
        external work -- stays, because LAMMPS keeps them in NPH.

        逐项对应 :meth:`MTTKNPT.get_conserved_energy`，仅去掉恒温器块。其余（恒压器链、活塞
        动能、外部功）全部保留，因为 LAMMPS 在 NPH 中保留它们。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。

        Returns:
            The conserved enthalpy, or ``None`` for scheduled temperature or stress.
        """
        from pydyn.forces.properties import POTENTIAL_ENERGY

        if (not getattr(context, "target_stress_is_static", False)
                or not getattr(context, "target_temp_is_static", True)):
            return None
        barostat = state.get_extension("mttk_barostat", required=True)
        self.barostat_op._check_piston(barostat)
        work = barostat.static_external_work()
        if work is None:
            return None
        kT = Constants.kB * context.target_temp
        results = self.force_evaluator.compute(
            state, context, properties=[POTENTIAL_ENERGY]
        )
        potential_energy = results[POTENTIAL_ENERGY]
        external_energy = external_work_energy(work, state.box)
        barostat_energy = (
            cp.sum(barostat.p_xi**2 / barostat.R) / 2
            + barostat.pressure_dof * kT * barostat.xi[0]
            + kT * cp.sum(barostat.xi[1:])
        )
        return float(
            potential_energy
            + state.kinetic_energy
            + barostat_energy
            + cp.sum(barostat.box_p**2 / barostat.W) / 2
            + external_energy
        )

def _legacy_component_state(sim, saved, records):
    """Migrate the two original stateless NPH operator types and untagged piston."""
    if type(sim.ensemble) is not MTTKNPH or type(sim.ensemble.barostat) is not BarostatConfig:
        return saved
    legacy_types = {_NPHMomentumOp: MomentumOp, _NPHBarostatOp: MTTKNPTBarostatOp}
    legacy_layout = []
    piston_index = None
    for i, (descriptor, component) in enumerate(records):
        original = legacy_types.get(type(component))
        if original is not None:
            descriptor = dict(descriptor, type=f"{original.__module__}.{original.__qualname__}")
        if descriptor["slots"] == [["extension", "mttk_barostat"]]:
            piston_index = i
        legacy_layout.append(descriptor)
    if (saved["layout"] != legacy_layout or piston_index is None
            or not isinstance(saved["payloads"], list) or len(saved["payloads"]) != len(records)):
        return saved
    piston = saved["payloads"][piston_index]
    config = sim.ensemble.barostat
    if (not isinstance(piston, dict) or "_pimd_couple" in piston or "_nph_couple" in piston
            or piston.get("components") != config.components
            or piston.get("component_taus") != config.component_taus
            or piston.get("pressure_dof") != _independent_pressure_dof(config)):
        return saved
    _check_old_coupling(config, piston["pressure_dof"])
    payloads = list(saved["payloads"])
    payloads[piston_index] = dict(piston, _nph_couple=config.couple)
    return dict(saved, layout=[d for d, _ in records], payloads=payloads)
