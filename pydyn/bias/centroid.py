"""Centroid bias for path-integral runs (route B).
质心偏置（路线 B）。

In a ring polymer the physical coordinate is the centroid ``q_c = mean_b(q_b)``.  Route
B adds the bias potential to the ring Hamiltonian as ``P * V(q_c)``, so every bead feels
the *same* force ``-grad V(q_c)`` and the per-bead energy is ``V(q_c)``.  Averaged over
beads that is exactly ``V(q_c)``, which is the effective bias ``U_bias = H_bias / P``
used for reweighting.

环聚合物里物理坐标是质心 ``q_c = mean_b(q_b)``。路线 B 把偏置势以 ``P * V(q_c)`` 加进环
哈密顿量，因此每个 bead 感受到**同一个**力 ``-grad V(q_c)``，而每个 bead 的能量是
``V(q_c)``。对 bead 取平均正好是 ``V(q_c)``，也就是重加权所用的有效偏置 ``H_bias / P``。

The force is **not** divided by ``P`` again: the chain rule ``dq_c/dq_b = 1/P`` is already
cancelled by the ``P`` in the ring term.  Dividing twice would scale every bias force by
``1/P`` and silently change the sampled distribution.

力**不再**除以 ``P``：链式法则的 ``dq_c/dq_b = 1/P`` 已被环势里的 ``P`` 抵消。再除一次会让
每个偏置力缩小 ``P`` 倍，静默改变所采的分布。

This module deliberately has no Torch or pyGAS dependency: it is the generic ring-level
merge.  The sampling adapter builds on it.
本模块刻意不依赖 Torch 或 pyGAS：它只是环级的通用合并层，采样适配在其上构建。
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ..constants import Constants
from ..dynamics.beadforce import BeadForcePacket
from ..dynamics.ringpolymer import _array_module
from ..forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


class HarmonicUmbrella:
    """``V(q) = 0.5 * k * |q - center|^2`` on every atom.
    逐原子的 ``V(q) = 0.5 * k * |q - center|^2``。

    The first slice needs one static bias and nothing more, so this is deliberately the
    simplest thing that has an analytic derivative: a finite-difference check can be done
    by hand and the anchor values in the plan can be reproduced exactly.

    首个切片只需要一个静态偏置，因此这里刻意取最简单、且导数可解析的形式：可以手算有限差分，
    并精确复现计划里的锚点数值。
    """

    def __init__(self, k: float = 2.0, center: Optional[Any] = None) -> None:
        # ``k=None`` is the shape a caller reaches for meaning "no bias", and it used to
        # surface as a bare TypeError from float() deep in a device run.  Say what is
        # wrong instead: an absent bias is expressed by not wrapping, not by k=None.
        # ``k=None`` 是调用方表达"不要偏置"时的直觉写法，原先会在设备运行深处抛出一个
        # 无上下文的 float() TypeError。改为明确报错：无偏置应当不包装，而不是 k=None。
        if k is None:
            raise TypeError(
                "a bias needs a numeric k; to run without a bias, do not wrap the "
                "evaluator at all"
            )
        self.k = float(k)
        # Keep the centre on the caller's device, but resolve the cache identity once:
        # ``parameters`` is consulted on every geometry check, and turning a device
        # array into a tuple there would force a host sync per kick.
        # 质心保留在调用方的设备上，但把缓存身份解析一次：``parameters`` 每次几何检查都会用到，
        # 在那里把设备数组转成元组会让每次 kick 强制一次主机同步。
        if center is None:
            self.center = None
            self._parameters = {"k": self.k, "center": None}
        else:
            host = np.asarray(center, dtype=float)
            self.center = center
            self._parameters = {"k": self.k, "center": tuple(host.ravel().tolist())}

    def parameters(self) -> dict:
        """Cache identity. / 缓存身份。"""
        return self._parameters

    def evaluate(self, positions: Any, cell: Any = None, side_array: Any = None) -> dict:
        """Return ``V``, ``-grad V`` and the outer-product virial at ``positions``.

        Args:
            positions: ``(N, 3)`` coordinates in Angstrom. / ``(N,3)`` 坐标，单位 Å。
            cell: Unused for this bias. / 本偏置不使用盒子。
            side_array: Ignored.  Present only so the protocol matches biases that need
                neighbours; a coordinate-only bias must not silently require one.
                / 忽略。仅为与需要邻居的偏置保持同一协议；纯坐标偏置不应因此被要求提供邻居。

        Returns:
            ``{"energy": float, "forces": (N,3), "virial": (3,3)}``.
        """
        xp = _array_module(positions)
        q = xp.asarray(positions)
        center = self.center
        if center is None:
            displacement = q
        else:
            displacement = q - xp.asarray(center, dtype=q.dtype)
        energy = 0.5 * self.k * float(xp.sum(displacement * displacement))
        forces = -self.k * displacement
        virial = xp.einsum("na,nb->ab", q, forces)
        return {
            "energy": energy,
            "forces": forces,
            "virial": virial,
        }


def centroid_of(bead_r: Any) -> Any:
    """Per-atom centroid ``mean_b(q_b)``; PBC-agnostic by design.

    Beads are not independently wrapped before averaging: the engine keeps a consistent
    ring geometry, and re-wrapping each bead first would fold a spread ring onto a
    different centroid.

    逐原子质心 ``mean_b(q_b)``；刻意不做 PBC 处理。各 bead 不会在取平均前被各自 wrap：
    引擎维持一致的环几何，先 wrap 会把展开的环折到另一个质心上。

    Args:
        bead_r: ``(P, N, 3)`` bead coordinates. / ``(P,N,3)`` bead 坐标。

    Returns:
        ``(N, 3)`` centroid. / ``(N,3)`` 质心。
    """
    xp = _array_module(bead_r)
    return xp.mean(xp.asarray(bead_r), axis=0)


class CentroidBiasBeadEvaluator:
    """Wrap a bead evaluator with a centroid bias (route B).
    用质心偏置（路线 B）包装 bead 求值器。

    The physics stays per bead and untouched; the bias is evaluated **once per geometry**
    at the centroid and broadcast to every bead.  The returned packet is a new, owned
    object: the wrapped evaluator's cached packet is never modified, because that cache
    would otherwise carry the bias into the next ring at the same geometry.

    Note one deliberate difference from ``BeadForceEvaluator``: that evaluator hands back
    its cached packet by reference, while this wrapper copies on a cache hit.  The engine's
    convention is "do not write into a packet you received", and the built-in operators
    obey it; copying here costs one small array per kick and removes the chance that a
    future caller corrupts the merged cache.  It is a stricter contract, not an accident.

    物理力仍逐 bead、不被改写；偏置**每个几何只求一次**（在质心上），再广播到每个 bead。
    返回的是新建、独立拥有的力包：被包装求值器的缓存力包永不修改，否则该缓存会把偏置带到
    同一几何的下一次调用。

    与 ``BeadForceEvaluator`` 有一处刻意不同：它按引用返回缓存力包，本包装层在缓存命中时复制。
    引擎的约定是"不要写入你收到的力包"，内置算子都遵守；此处的复制每次 kick 只多一个小数组，
    却消除了未来调用方污染合并缓存的可能。这是更严格的契约，不是疏忽。

    物理力仍逐 bead、不被改写；偏置**每个几何只求一次**（在质心上），再广播到每个 bead。
    返回的是新建、独立拥有的力包：被包装求值器的缓存力包永不修改，否则该缓存会把偏置带到
    同一几何的下一次调用。

    Args:
        evaluator: Inner bead evaluator. / 内层 bead 求值器。
        bias: Object with ``evaluate(positions, cell)`` and ``parameters()``.
            / 具有 ``evaluate`` 与 ``parameters`` 的对象。
        properties: Requested properties. / 请求的属性。
    """

    def __init__(self, evaluator: Any, bias: Any, *, pairs_provider: Any = None) -> None:
        self.evaluator = evaluator
        self.bias = bias
        # Some biases -- a coordination number, for instance -- need a neighbour pair
        # list, and the ring centroid has its own geometry, so the pairs cannot be
        # borrowed from a bead.  The provider is injected rather than built here: the
        # engine's neighbour machinery is explicit and checked, and duplicating a cell
        # list inside a bias would bypass that.
        # 有些偏置（例如配位数）需要邻居对表，而环质心有它自己的几何，因此不能借用某个 bead
        # 的对表。这里注入 provider 而不是自建：引擎的邻居机制是显式且带检查的，在偏置里另起
        # 一份 cell list 会绕开那些检查。
        self.pairs_provider = pairs_provider
        # The ensembles inspect the declared superset before running (they need the
        # potential energy for the conserved quantity), so the wrapper has to expose the
        # inner evaluator's declarations rather than look like a provider with none.
        # 系综在运行前会检查声明的超集（守恒量需要势能），因此包装层必须转达内层声明，
        # 而不是看起来像一个什么都没声明的新 provider。
        self.properties = tuple(getattr(evaluator, "properties", ()))
        self._cache_key: Optional[tuple] = None
        self._cache: Optional[BeadForcePacket] = None
        # The most recent evaluation, with the geometry it belongs to.  An observer must
        # report the values the committed step actually used, so reading them has to be
        # tied to a geometry key -- otherwise a callback can silently report the previous
        # step's number after the state moved.
        # 最近一次求值及其所属几何。observer 必须报告已提交步真正用到的值，因此读取必须绑定
        # 几何键——否则状态变化后回调会静默报告上一步的数。
        self._last: Optional[dict] = None

    # -- identity ---------------------------------------------------------------
    def bias_component_name(self) -> str:
        """Marker the checkpoint guard looks for. / 检查点守卫查找的标记。

        The dynamics core must not import this package, so it cannot test the class;
        it asks for this name instead.
        dynamics 核心不 import 本包，因此无法直接判断类型，改为询问这个名字。
        """
        return type(self.bias).__name__

    def validate_properties(self, properties: Optional[Any] = None) -> None:
        """Delegate to the inner evaluator. / 交给内层求值器。"""
        validate = getattr(self.evaluator, "validate_properties", None)
        if callable(validate):
            validate(properties)

    def invalidate(self, *args: Any, **kwargs: Any) -> None:
        """Drop the merged packet and invalidate the inner one. / 丢弃合并力包并连带失效内层。"""
        self._cache_key = None
        self._cache = None
        invalidate = getattr(self.evaluator, "invalidate", None)
        if callable(invalidate):
            invalidate(*args, **kwargs)

    # -- evaluation -------------------------------------------------------------
    def _geometry_key(self, extension: Any, state: Any, xp: Any) -> tuple:
        """Exact geometry plus the bias parameters; no step numbers, no tolerances.

        精确几何加偏置参数；不使用步号，也不使用容差。
        """
        bead_r = xp.asarray(extension.bead_r)
        box = xp.asarray(state.box)
        return (
            bead_r.tobytes(),
            box.tobytes(),
            tuple(bead_r.shape),
            repr(sorted(self.bias.parameters().items())),
        )


    @staticmethod
    def _copy(packet: BeadForcePacket, xp: Any) -> BeadForcePacket:
        """Copy a packet's arrays so each caller owns what it receives.
        复制力包数组，使每个调用方拥有自己拿到的东西。
        """
        return BeadForcePacket(
            forces=None if packet.forces is None else xp.array(packet.forces, copy=True),
            energy=None if packet.energy is None else xp.array(packet.energy, copy=True),
            virial=None if packet.virial is None else xp.array(packet.virial, copy=True),
            available=list(packet.available),
            P=packet.P,
            N=packet.N,
        )


    def last_evaluation(self, state: Any) -> dict:
        """Return the CV and bias energy of the most recent evaluation.

        Raises if the geometry no longer matches, so a caller cannot report a stale
        number after the state moved.

        返回最近一次求值的 CV 与偏置能量。几何已变化时抛错，使调用方无法在状态变动后报告
        过期的数值。

        Args:
            state: Current simulation state. / 当前模拟状态。

        Returns:
            ``{"cv": float, "energy": float}`` in eV.

        Raises:
            ValueError: If nothing has been evaluated, or the geometry changed.
        """
        if self._last is None:
            raise ValueError("the bias has not been evaluated yet")
        extension = state.get_extension("ring_polymer")
        xp = _array_module(getattr(extension, "bead_r", None), state.r)
        current = self._geometry_key(extension, state, xp)
        if current != self._last["key"]:
            raise ValueError(
                "the bias values are stale: the ring-polymer geometry changed since they "
                "were computed. Report them from the step that committed them, not after "
                "the state moved."
            )
        return {"cv": self._last["cv"], "energy": self._last["energy"]}

    def compute(
        self,
        state: Any,
        context: Any = None,
        properties: Optional[Any] = None,
    ) -> BeadForcePacket:
        """Return the merged packet, evaluating the bias once per exact geometry.

        Args:
            state: Simulation state with a populated extension. / 具有已填充扩展的状态。
            context: Forwarded to the inner evaluator. / 传给内层求值器。
            properties: Requested properties. / 请求的属性。

        Returns:
            A new packet whose arrays are owned by it. / 一个数组归自身拥有的新力包。

        Raises:
            ValueError: If the extension is missing.
        """
        extension = state.get_extension("ring_polymer")
        if extension is None or extension.bead_r is None:
            raise ValueError(
                "the centroid bias needs a populated ring-polymer extension"
            )
        xp = _array_module(extension.bead_r, state.r)
        key = self._geometry_key(extension, state, xp)
        if self._cache is not None and self._cache_key == key:
            # Hand back a copy.  A cached packet returned by reference lets a caller that
            # writes into what it received -- an integrator scaling forces in place, a
            # diagnostic zeroing an array -- corrupt every later reader at this geometry.
            # 返回副本。若把缓存力包按引用交出去，任何就地写入的调用方（缩放力的积分器、清零数组
            # 的诊断）都会污染同一几何下的所有后续读取。
            return self._copy(self._cache, xp)

        packet = self.evaluator.compute(state, context, properties)
        bead_r = xp.asarray(extension.bead_r)
        P = int(bead_r.shape[0])
        q_c = centroid_of(bead_r)
        cell = getattr(state, "box", None)
        side_array = None
        if self.pairs_provider is not None:
            side_array = self.pairs_provider(q_c, cell)
        if side_array is None:
            bias = self.bias.evaluate(q_c, cell)
        else:
            bias = self.bias.evaluate(q_c, cell, side_array)
        bias_energy = float(bias["energy"])
        bias_forces = xp.asarray(bias["forces"])
        bias_virial = xp.asarray(bias["virial"])

        available = list(packet.available)
        forces = energy = virial = None
        if packet.forces is not None:
            # Owned copy: the inner packet is a cache and must not be touched.
            forces = xp.array(packet.forces, copy=True) + bias_forces[None, :, :]
        if packet.energy is not None:
            # Per-bead energy V(q_c): its bead average is U_bias and its bead sum is
            # P*V(q_c) = H_bias.  P 个 bead 的均值是 U_bias，求和是 H_bias。
            energy = xp.array(packet.energy, copy=True) + bias_energy
        if packet.virial is not None:
            virial = xp.array(packet.virial, copy=True) + bias_virial[None, :, :]

        merged = BeadForcePacket(
            forces=forces,
            energy=energy,
            virial=virial,
            available=available,
            P=packet.P,
            N=packet.N,
        )
        self._cache_key = key
        self._cache = merged
        self._last = {
            "key": key,
            "cv": float(bias.get("cv", float("nan"))) if "cv" in bias else None,
            "energy": bias_energy,
        }
        return merged
