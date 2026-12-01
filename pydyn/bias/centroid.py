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
from collections.abc import Mapping
from typing import Any, Optional

import numpy as np

from ..dynamics.pimd.beadforce import BeadForceEvaluator, BeadForcePacket
from ..dynamics.pimd.ringpolymer import _array_module
from ..forces.cache import copy_key, exact_equal
from ._centroid_geometry import _call_with_pbc, _normalize_pbc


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
        self._k = float(k)
        if center is None:
            self._center = None
            self._parameters = {"k": self._k, "center": None}
        else:
            xp = _array_module(center)
            owned = xp.array(center, dtype=float, copy=True)
            if xp is np:
                owned.setflags(write=False)
            self._center = owned
            host = np.asarray(owned.get() if hasattr(owned, "get") else owned, dtype=float)
            self._parameters = {"k": self._k, "center": tuple(host.ravel().tolist())}

    @property
    def k(self) -> float:
        """Spring constant in eV/A^2 (read-only). / 弹簧常数（只读）。"""
        return self._k

    @property
    def center(self) -> Optional[Any]:
        """Reference center (read-only view or owned copy). / 参考中心（只读）。"""
        if self._center is None:
            return None
        xp = _array_module(self._center)
        return xp.array(self._center, copy=True)

    def parameters(self) -> dict:
        """Cache identity (defensive copy). / 缓存身份（返回副本）。"""
        return dict(self._parameters)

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
        center = self._center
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


def _checked_array(value, shape, name, reference, xp):
    """Check the producer's device before conversion can move a CUDA array."""
    if _array_module(value) is not xp or (
        xp is not np and value.device != reference.device
    ):
        raise ValueError(f"{name} must be on the same device as the bead coordinates")
    array = xp.asarray(value)
    BeadForceEvaluator._check_shape(array, shape, name, getattr(reference, "device", None))
    return array


def _checked_scalar(value, name, reference, xp, check_finite):
    backend = _array_module(value)
    if backend is not np and (backend is not xp or value.device != reference.device):
        raise ValueError(f"bias {name} must be on the same device as the bead coordinates")
    array = backend.asarray(value)
    if array.shape != () or array.dtype.kind not in "iuf":
        raise ValueError(
            f"bias {name} must be a real scalar, got shape {array.shape} and dtype {array.dtype}"
        )
    number = float(array)
    if check_finite and not math.isfinite(number):
        raise ValueError(f"non-finite bias {name}")
    return number


def _check_finite(array, name, xp):
    if not bool(xp.isfinite(array).all()):
        raise ValueError(f"non-finite {name}")


class CentroidBiasBeadEvaluator:
    """Wrap a bead evaluator with a centroid bias (route B).
    用质心偏置（路线 B）包装 bead 求值器。

    The physics stays per bead and untouched; the bias is evaluated **once per geometry**
    at the centroid and broadcast to every bead.  The returned packet is a new, owned
    object: the wrapped evaluator's cached packet is never modified, because that cache
    would otherwise carry the bias into the next ring at the same geometry.

    The physical per-bead potential, effective bias energy and optional scalar CV
    accompany the total forces, potential and virial from that evaluation.

    物理力仍逐 bead、不被改写；偏置**每个几何只求一次**（在质心上），再广播到每个 bead。
    返回的是新建、独立拥有的力包：被包装求值器的缓存力包永不修改，否则该缓存会把偏置带到
    同一几何的下一次调用。

    Args:
        evaluator: Inner bead evaluator. / 内层 bead 求值器。
        bias: Object with ``evaluate(positions, cell)`` and ``parameters()``.
            It receives the pair indices if supplied by the provider.
            / 具有 ``evaluate`` 与 ``parameters`` 的对象。
        pairs_provider: Optional callable ``pairs_provider(positions, cell)``
            for the current centroid. Both callbacks may declare a ``pbc``
            keyword to receive the three periodic-axis flags from the state,
            or ``None`` when unspecified.
    """

    def __init__(self, evaluator: Any, bias: Any, *, pairs_provider: Any = None) -> None:
        self.evaluator = evaluator
        self._bias = bias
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
        # Bias reuse requires identical bead geometry and settings. An external
        # pairs provider runs on each request. The inner evaluator owns physical
        # routing, cache validation and the choice of requested properties.
        self._last: Optional[dict] = None

    # -- identity ---------------------------------------------------------------
    def bias_component_name(self) -> str:
        """Marker the checkpoint guard looks for. / 检查点守卫查找的标记。"""
        return type(self.bias).__name__

    def validate_properties(self, properties: Optional[Any] = None) -> None:
        """Delegate to the inner evaluator. / 交给内层求值器。"""
        validate = getattr(self.evaluator, "validate_properties", None)
        if callable(validate):
            validate(properties)

    @property
    def bias(self) -> Any:
        """Bound centroid bias object (read-only)."""
        return self._bias

    @property
    def check_finite(self) -> bool:
        """Apply the physical evaluator's finite-output policy to the bias and totals."""
        return getattr(self.evaluator, "check_finite", True)

    def invalidate(self, *args: Any, **kwargs: Any) -> None:
        """Drop cached bias diagnostics and invalidate the inner evaluator."""
        self._last = None
        invalidate = getattr(self.evaluator, "invalidate", None)
        if callable(invalidate):
            invalidate(*args, **kwargs)

    def _matches(self, bead_r, box, pbc, params):
        last = self._last
        return (
            last is not None
            and last["bias"] is self.bias
            and last["pairs_provider"] is self.pairs_provider
            and last["check_finite"] == self.check_finite
            and last["pbc"] == pbc
            and exact_equal(last["params"], params)
            and exact_equal(last["bead_r"], bead_r)
            and exact_equal(last["box"], box)
        )

    def _configuration(self):
        describe = getattr(self.bias, "evaluation_configuration", None)
        return describe() if callable(describe) else (self.bias.parameters(), True)

    def last_evaluation(self, state: Any) -> dict:
        """Return the CV and bias energy of the most recent evaluation.

        Raises if invalidated or if bead geometry, box, PBC, or bias parameters changed.
        """
        if self._last is None:
            raise ValueError("the bias has not been evaluated yet")
        extension = state.get_extension("ring_polymer")
        if extension is None or extension.bead_r is None:
            raise ValueError("the bias values are stale: ring_polymer extension missing")
        params, _ = self._configuration()
        pbc = _normalize_pbc(getattr(state, "pbc", None))
        if not self._matches(extension.bead_r, getattr(state, "box", None), pbc, params):
            raise ValueError(
                "the bias values are stale: the ring-polymer geometry or bias "
                "configuration changed since the evaluation"
            )
        return {"cv": self._last["cv"], "energy": self._last["energy"]}

    def compute(
        self,
        state: Any,
        context: Any = None,
        properties: Optional[Any] = None,
    ) -> BeadForcePacket:
        """Serve the inner evaluator's configured superset."""
        packet = self.evaluator.compute(state, context, properties)
        return self._merge(state, packet)

    def evaluate(self, state: Any, context: Any = None, properties: Any = None) -> BeadForcePacket:
        """Merge precisely the properties requested from the inner bead evaluator."""
        packet = self.evaluator.evaluate(state, context, properties)
        return self._merge(state, packet)

    def _merge(self, state, packet):
        extension = state.get_extension("ring_polymer")
        if extension is None or extension.bead_r is None:
            raise ValueError(
                "the centroid bias needs a populated ring-polymer extension"
            )

        if not packet.available:
            return packet
        bead_r, cell = extension.bead_r, getattr(state, "box", None)
        pbc = _normalize_pbc(getattr(state, "pbc", None))
        P, N = bead_r.shape[:2]
        xp = _array_module(bead_r)
        finite = self.check_finite
        # An opaque CV can depend on closure state or a custom derivative.
        # Its observation remains readable, while each force call runs the CV.
        bias = None
        params = None
        if self.pairs_provider is None and (self._last is None or self._last["reusable"]):
            params, reusable = self._configuration()
            if reusable and self._matches(bead_r, cell, pbc, params):
                bias = self._last
            if not reusable:
                params = None
        if bias is None:
            params = copy_key(params)
            q_c = centroid_of(bead_r)
            side_array = None
            if self.pairs_provider is not None:
                side_array = _call_with_pbc(self.pairs_provider, (q_c, cell), pbc)
            args = (q_c, cell) if side_array is None else (q_c, cell, side_array)
            values = _call_with_pbc(self.bias.evaluate, args, pbc)
            if not isinstance(values, Mapping):
                raise TypeError("a centroid bias must return a mapping of energy, forces and virial")
            for name in ("energy", "forces", "virial"):
                if name not in values:
                    raise ValueError(f"centroid bias did not return {name}")
            energy = _checked_scalar(values["energy"], "energy", bead_r, xp, finite)
            cv = values.get("cv")
            if cv is not None:
                cv = _checked_scalar(cv, "cv", bead_r, xp, finite)
            bias = {"energy": energy, "cv": cv}
            for name, shape in (("forces", (N, 3)), ("virial", (3, 3))):
                array = _checked_array(values[name], shape, f"bias {name}", bead_r, xp)
                if finite:
                    _check_finite(array, f"bias {name}", xp)
                bias[name] = array.copy()
            if params is None:
                # Capture identifiable settings and hooks at completion even
                # when a CV updates internal diagnostic counters during forward.
                current, reusable = self._configuration()
                params = copy_key(current)
            bias.update(
                bias=self.bias, pairs_provider=self.pairs_provider, params=params, reusable=reusable,
                bead_r=bead_r.copy(), box=copy_key(cell), pbc=pbc, check_finite=finite,
            )

        totals = {}
        for name, shape in (("forces", (P, N, 3)), ("energy", (P,)), ("virial", (P, 3, 3))):
            source = getattr(packet, name)
            if source is None:
                totals[name] = None
                continue
            source = _checked_array(source, shape, f"bead {name}", bead_r, xp)
            try:
                total = source + bias[name]
            except FloatingPointError as error:
                raise FloatingPointError(f"non-finite merged {name}") from error
            if finite:
                _check_finite(total, f"merged {name}", xp)
            totals[name] = total

        physical = getattr(packet, "physical_energy", packet.energy)
        if physical is not None:
            distinct_physical = physical is not packet.energy
            physical = _checked_array(physical, (P,), "physical energy", bead_r, xp).copy()
            if finite and distinct_physical:
                _check_finite(physical, "physical energy", xp)
        bias_energy = bias["energy"]
        inner_bias = getattr(packet, "bias_energy", None)
        if inner_bias is not None:
            bias_energy += inner_bias
            if finite and not math.isfinite(bias_energy):
                raise ValueError("non-finite merged bias energy")
        merged = BeadForcePacket(
            **totals, available=packet.available, P=P, N=N, physical_energy=physical,
            bias_energy=bias_energy, cv=bias["cv"],
        )
        # Publish a cacheable bias or last-observer snapshot only after all
        # arithmetic (including a possible overflow in the sum) succeeded.
        self._last = bias
        return merged
