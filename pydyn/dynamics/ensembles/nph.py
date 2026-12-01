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
from .barostat import BarostatConfig
from .barostat_work import external_work_energy
from .npt import BoxMomentumOp, BoxOp, MomentumOp, PositionOp
from .nhc import MTTKNPTBarostatOp
from .base import Ensemble

__all__ = ["MTTKNPH"]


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
        self.barostat_op = MTTKNPTBarostatOp(barostat)
        box_momentum = BoxMomentumOp(force_evaluator, barostat)

        # Same sequence as MTTKNPT with the particle thermostat step removed.  No
        # thermostat object is created at all, so no ``nh_thermostat`` extension exists --
        # which is exactly what makes this NPH rather than NPT.
        # 与 MTTKNPT 相同的序列，去掉粒子恒温器那一步。完全不创建恒温器对象，因此不存在
        # ``nh_thermostat`` 扩展——这正是它成为 NPH 而非 NPT 的原因。
        self.op_list = [
            (self.barostat_op, 0.5),
            (box_momentum, 0.5),
            (MomentumOp(force_evaluator, barostat), 0.5),
            (PositionOp(barostat), 1.0),
            (BoxOp(barostat), 1.0),
            (MomentumOp(force_evaluator, barostat), 0.5),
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
            The conserved enthalpy, or ``None`` when the target stress is not static.
        """
        from pydyn.forces.properties import POTENTIAL_ENERGY

        kT = Constants.kB * context.target_temp  # eV
        results = self.force_evaluator.compute(
            state, context, properties=[POTENTIAL_ENERGY]
        )
        potential_energy = results[POTENTIAL_ENERGY]
        barostat = state.get_extension("mttk_barostat", required=True)
        work = barostat.static_external_work()
        # ``target_stress_is_static`` lives on the *resolved* context; a caller holding the
        # raw SimulationContext does not have it.  A scheduled target has no static work
        # object anyway, so the missing attribute and the None work mean the same thing.
        # ``target_stress_is_static`` 属于**已解析**的 context；持有原始 SimulationContext
        # 的调用方没有这个属性。可调度目标本来就没有静态 work 对象，因此"属性缺失"与
        # "work 为 None"是同一件事。
        if not getattr(context, "target_stress_is_static", False) or work is None:
            return None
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
