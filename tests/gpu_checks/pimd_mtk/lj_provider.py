"""A Lennard-Jones provider for the LAMMPS comparison.

Both sides of the NPH comparison need the same potential, and LJ is the only one the two
implementations share: LAMMPS has ``lj/cut`` but no HotPP, pydyn has HotPP but no LJ.

The formula is the one already validated against LAMMPS on the same 200-atom argon
configuration -- one geometry gave ``PE = -7.3046601`` from LAMMPS and ``-7.3047`` from this
formula, 7e-7 relative.  Reusing it keeps the comparison about the barostat rather than
about the potential.

NPH 对照两边需要同一个势，而 LJ 是唯一共有的：LAMMPS 有 ``lj/cut`` 但没有 HotPP，pydyn 反之。
公式已在同一 200 原子氩构型上与 LAMMPS 核对过（相对 7e-7），复用它让对照聚焦在恒压器上。

Backend
-------
Everything is written with ``xp`` rather than ``np``: the classical MTK path runs through
CuPy, and a NumPy-only implementation fails only once it reaches a real device.  The
evaluator also expects the results in ``self.results``, which is why this class keeps one.

全部用 ``xp`` 而非 ``np`` 写：经典 MTK 路径走 CuPy，只写 NumPy 的实现要到真实设备上才失败。
求值器还期望结果放在 ``self.results`` 中，因此本类保留该字典。
"""

from __future__ import annotations

import numpy as np

from pydyn.dynamics.ringpolymer import _array_module
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL

#: LAMMPS ``pair_coeff * * 0.00965188 3.4`` with ``pair_style lj/cut 9.5251``.
#: 与 ``pair_style lj/cut 9.5251`` 一致的 LAMMPS 参数。
EPS = 0.00965188
SIG = 3.4
RCUT = 9.5251

__all__ = ["LennardJones", "EPS", "SIG", "RCUT"]


class LennardJones:
    """Stateless LJ provider usable from both the bead and the classical evaluator."""

    #: Force-cache identity: these inputs fully determine the result.
    #: 力缓存身份：这些输入完全决定结果。
    cache_state_fields = frozenset({"r", "box", "pbc"})
    cache_context_fields = frozenset()

    def __init__(self) -> None:
        # The classical evaluator reads results from ``model.results``; without it the
        # failure appears deep inside validation, after a successful compute.
        # 经典求值器从 ``model.results`` 读结果；缺了它会在 compute 成功之后、校验深处失败。
        self.results: dict = {}

    def cache_parameter_key(self):
        """Identity of the potential. / 势的身份。"""
        return (EPS, SIG, RCUT)

    def validate_properties(self, properties) -> None:
        """Refuse properties this provider cannot supply. / 拒绝无法提供的属性。"""
        supported = (FORCES, POTENTIAL_ENERGY, VIRIAL)
        missing = [p for p in properties if p not in supported]
        if missing:
            raise ValueError(f"unsupported properties: {missing}")

    def invalidate_results(self) -> None:
        """Drop cached results. / 清空缓存结果。"""
        self.results = {}

    def compute_fresh(self, state, context, properties):
        """Evaluate LJ on whichever backend the state lives on.

        Args:
            state: Simulation state. / 模拟状态。
            context: Unused. / 未使用。
            properties: Requested properties. / 请求的属性。

        Returns:
            Mapping of property name to array. / 属性名到数组的映射。
        """
        xp = _array_module(state.r, state.box)
        r = xp.asarray(state.r, dtype=xp.float64)
        box = xp.asarray(state.box, dtype=xp.float64)
        lengths = xp.diag(box)

        delta = r[:, None, :] - r[None, :, :]
        delta -= xp.rint(delta / lengths) * lengths          # minimum image
        dist2 = xp.einsum("ija,ija->ij", delta, delta)
        # Exclude self-pairs with a mask instead of an in-place diagonal write: CuPy's
        # fill_diagonal needs a writeable view and has varied across versions.
        # 用掩码排除自配对，而不是就地改对角线：CuPy 的 fill_diagonal 需要可写视图且版本间有差异。
        same = xp.eye(r.shape[0], dtype=bool)
        mask = (dist2 < RCUT * RCUT) & (~same)

        safe2 = xp.where(mask, dist2, 1.0)
        inv2 = xp.where(mask, 1.0 / safe2, 0.0)
        # (sigma/r)^6, not (1/r)^6: omitting sigma^6 silently runs LJ with sigma = 1.
        # 是 (σ/r)^6 而非 (1/r)^6：漏掉 σ^6 会静默地按 σ=1 跑 LJ。
        sr6 = xp.where(mask, (SIG * SIG * inv2) ** 3, 0.0)
        sr12 = sr6 ** 2

        rc2 = RCUT * RCUT
        irc6 = (SIG * SIG / rc2) ** 3
        u_shift = 4.0 * EPS * (irc6 * irc6 - irc6)
        u_pair = xp.where(mask, 4.0 * EPS * (sr12 - sr6) - u_shift, 0.0)
        fpair = xp.where(mask, 24.0 * EPS * (2.0 * sr12 - sr6) * inv2, 0.0)

        result = {}
        if POTENTIAL_ENERGY in properties:
            result[POTENTIAL_ENERGY] = xp.asarray(0.5 * xp.sum(u_pair))
        if FORCES in properties:
            result[FORCES] = xp.einsum("ij,ija->ia", fpair, delta)
        if VIRIAL in properties:
            # W = sum_i r_i (x) f_i.  Written as an ordered-pair sum each unordered pair
            # appears twice -- once as (i, j) and once as (j, i) with delta reversed -- so
            # the 0.5 is required.  Omitting it and flipping the sign together produced
            # exactly -2x the correct virial, which showed up as a 900 bar pressure error
            # while volume and kinetic energy still matched to the digit.
            # W = Σ r⊗f。按有序对求和时每个无序对出现两次（(i,j) 与反向的 (j,i)），
            # 因此必须乘 0.5。漏掉它同时又把符号写反，正好得到 -2 倍的维里——表现为压力差
            # 900 bar，而体积与动能却逐位吻合。
            result[VIRIAL] = 0.5 * xp.einsum("ij,ija,ijb->ab", fpair, delta, delta)
        return result

    def compute(self, state, context, properties=None):
        """Classical-evaluator entry point. / 经典求值器入口。"""
        requested = tuple(properties) if properties is not None else (
            FORCES, POTENTIAL_ENERGY, VIRIAL
        )
        self.results = self.compute_fresh(state, context, requested)
        return self.results
