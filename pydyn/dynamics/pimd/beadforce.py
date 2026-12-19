"""Bead-resolved force routing for path-integral MD.
路径积分分子动力学的 bead 级力路由。

A force provider expects a single-bead ``State``: positions ``(N, 3)``, a cell, a
mass vector and a handful of scalars.  In PIMD the geometry lives in the
ring-polymer extension as ``(P, N, 3)``, so each bead needs a read-only window
onto it.  This module provides that window and the evaluator that turns P
bead-wise evaluations into one packet.

力场 provider 期望单个 bead 的 ``State``：位置 ``(N, 3)``、盒子、质量矢量与若干标量。
PIMD 里几何存在环聚合物扩展的 ``(P, N, 3)`` 中，因此每个 bead 需要一扇只读窗口。本模块
提供该窗口，以及把 P 次 bead 求值合并成一个力包的求值器。

Two ownership rules drive the design:

1. **The view owns its arrays.**  A provider that writes to ``view.r`` must not be
   able to corrupt ``bead_r``; every field is therefore a private copy, and
   NumPy copies are additionally marked non-writeable.  The copy is O(P*N*3)
   bytes per evaluation, negligible next to a force call.
2. **The packet owns its arrays.**  ``ForceEvaluator`` and the models behind it
   keep a single ``results`` dict, and native providers such as NEP return
   arrays borrowed from engine storage that are only valid until the next call.
   Each bead's output is therefore copied into the packet immediately.

两条所有权规则决定了设计：

1. **视图拥有自己的数组。** 写 ``view.r`` 的 provider 不能破坏 ``bead_r``；因此每个字段
   都是私有副本，NumPy 副本另外标记为不可写。副本每次求值 O(P*N*3) 字节，相对一次力评估
   可忽略。
2. **力包拥有自己的数组。** ``ForceEvaluator`` 与其背后的模型只保留一份 ``results``，而
   NEP 等原生 provider 返回的是引擎存储的借用数组，仅在下一次调用前有效。因此每个 bead 的
   输出都立即复制进力包。
"""

from types import MethodType
from typing import Any, Dict, FrozenSet, Optional, Sequence, Tuple

import cupy as cp
import numpy as np
from ase import Atoms

from ..._state_fields import CACHE_FIELDS
from ...forces._validation import validate_provider_neighbors
from ...forces.cache import copy_key, exact_equal
from ...forces.checkpoint import evaluator_identity
from ...forces.evaluator import (
    _batch_force_method,
    _force_routes_match,
)
from ...forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from ...neighbors._rebuild_policy import check_independent_geometries
from .ringpolymer import _array_module
from .routes import describe_force_routes, same_force_routes

__all__ = ["BeadView", "BeadForcePacket", "BeadForceEvaluator"]

#: State fields a provider may depend on.  Anything else is outside the
#: geometry the cache is keyed on and must be rejected rather than guessed at.
#: provider 允许依赖的状态字段。其余字段不在缓存键覆盖的几何之内，必须拒绝而不是猜测。
GEOMETRY_STATE_FIELDS: FrozenSet[str] = frozenset(
    key for key, field in CACHE_FIELDS.items() if field.geometry
)


def _adapter_geometry_only(member):
    owner = member.owner
    fields = getattr(owner, "cache_state_fields", None)
    context = getattr(owner, "cache_context_fields", None)
    if fields is None or context is None:
        # A declared unknown (None) takes precedence over a forwarding claim.
        return (member.role == "forward" and not hasattr(owner, "cache_state_fields")
                and not hasattr(owner, "cache_context_fields"))
    return set(fields).issubset(GEOMETRY_STATE_FIELDS) and not set(context)


def _copy_bead_key(value):
    """Keep the lightweight cache-key types whose mutable contents can be owned."""
    if type(value) in (tuple, list):
        return type(value)(_copy_bead_key(item) for item in value)
    if type(value) is dict:
        if not all(type(key) in (str, int, bool, float, type(None)) for key in value):
            raise TypeError("unsupported bead cache mapping key")
        return {key: _copy_bead_key(item) for key, item in value.items()}
    if isinstance(value, (np.ndarray, cp.ndarray)):
        if type(value) not in (np.ndarray, cp.ndarray) or value.dtype.hasobject:
            raise TypeError("bead cache keys require plain, independently copyable arrays")
    elif not (type(value) in (str, bool, int, float, type(None))
              or isinstance(value, (np.generic, type))):
        raise TypeError("unsupported bead cache key")
    if isinstance(value, np.generic) and value.dtype.hasobject:
        raise TypeError("bead cache scalar contains Python objects")
    return copy_key(value)


def _check_provider_dependencies(provider: Any) -> None:
    """Require a provider to declare geometry-only dependencies.
    要求 provider 声明只依赖几何。

    A provider that declares nothing, or declares a context dependence, cannot be
    cached by geometry alone: the wrapper would return the previous packet before
    the provider ever gets a chance to notice that its inputs changed.  The
    existing ``ForceModel`` classes declare both sets explicitly, so this only
    rejects genuinely unknown providers.

    未声明依赖或声明了上下文依赖的 provider 不能只按几何缓存：封装层会在 provider 有机会
    察觉输入变化之前就返回上一次的力包。现有 ``ForceModel`` 都会显式声明这两组字段，因此
    这里只会拒绝真正未知的 provider。

    Args:
        provider: Candidate provider.

    Raises:
        ValueError: If dependencies are undeclared or not purely geometric.
    """
    state_fields = getattr(provider, "cache_state_fields", None)
    context_fields = getattr(provider, "cache_context_fields", None)
    name = type(provider).__name__
    if state_fields is None or context_fields is None:
        raise ValueError(
            f"provider {name} does not declare cache dependencies; only "
            "geometry-only providers are supported (set cache_state_fields and "
            "cache_context_fields explicitly)"
        )
    outside = set(state_fields) - GEOMETRY_STATE_FIELDS
    if outside:
        raise ValueError(
            f"provider {name} depends on state fields {sorted(outside)} which the "
            f"bead geometry cache cannot cover; supported: "
            f"{sorted(GEOMETRY_STATE_FIELDS)}"
        )
    if set(context_fields):
        raise ValueError(
            f"provider {name} depends on context fields {sorted(context_fields)}; "
            "only geometry-only providers are supported"
        )


class BeadView:
    """Read-only single-bead window onto a ring-polymer state.
    环聚合物状态上单个 bead 的只读窗口。

    Every array is an owned copy, so a provider cannot mutate the simulation
    state through this object.  NumPy copies are marked non-writeable as an
    extra guard; CuPy has no such flag, which is why the copy itself, not the
    flag, is the actual protection.

    每个数组都是自有副本，provider 无法通过本对象改动模拟状态。NumPy 副本另标记为不可写
    作为额外防线；CuPy 没有这个标志，因此真正的保护来自副本本身而非标志。

    Attributes:
        r: Positions ``(N, 3)`` in Angstrom. / 位置 ``(N, 3)``，单位 Å。
        p: Momenta ``(N, 3)`` in ``amu*Angstrom/ps``. / 动量，单位 ``amu·Å/ps``。
        m: Masses ``(N,)`` in amu. / 质量 ``(N,)``，单位 amu。
        box: Cell vectors ``(3, 3)`` in Angstrom, or ``None``. / 盒矢量，单位 Å。
        atomic_number: Atomic numbers ``(N,)``. / 原子序数。
        pbc: Periodic boundary flags ``(3,)``, or ``None``. / 周期性标志。
        N: Number of atoms. / 原子数。
        volume: Cell volume as a 0-d array (providers call ``.item()``).
            / 盒子体积，0 维数组（provider 会调 ``.item()``）。
        bead_index: Index of this bead within the ring polymer.
            / 本 bead 在环聚合物中的下标。
    """

    def __init__(self, state: Any, bead_index: int) -> None:
        """Build the view from a state carrying a ring-polymer extension.
        从带有环聚合物扩展的状态构建视图。

        Args:
            state: Simulation state with a registered ``ring_polymer`` extension.
                / 注册了 ``ring_polymer`` 扩展的模拟状态。
            bead_index: Bead to expose. / 要暴露的 bead。

        Raises:
            ValueError: If the extension is missing or the index is out of range.
        """
        extension = state.get_extension("ring_polymer")
        if extension is None or extension.bead_r is None:
            raise ValueError(
                "BeadView requires a populated ring_polymer extension"
            )
        P = int(extension.bead_r.shape[0])
        if not 0 <= int(bead_index) < P:
            raise IndexError(
                f"bead_index {bead_index} is outside [0, {P})"
            )

        xp = _array_module(extension.bead_r, state.local.r)
        self.bead_index: int = int(bead_index)
        self.N: int = int(extension.bead_r.shape[1])

        self.r = self._own(xp, extension.bead_r[self.bead_index])
        self.p = self._own(xp, extension.bead_p[self.bead_index])
        self.m = self._own(xp, state.local.m)
        self.box = None if state.box is None else self._own(xp, state.box)
        self.atomic_number = self._own(xp, state.local.atomic_number)
        self.pbc = None if state.pbc is None else self._own(xp, state.pbc)
        self.volume = self._own(xp, xp.asarray(state.volume).reshape(()))

    @staticmethod
    def _own(xp: Any, source: Any) -> Any:
        """Copy ``source`` into a fresh array owned by the view."""
        owned = xp.array(xp.asarray(source), copy=True)
        if xp is np:
            owned.setflags(write=False)
        return owned

    def to_atoms(self) -> Atoms:
        """Build an independent ASE geometry for this bead's force calculation."""
        return Atoms(
            numbers=cp.asnumpy(self.atomic_number),
            positions=cp.asnumpy(self.r),
            masses=cp.asnumpy(self.m),
            cell=None if self.box is None else cp.asnumpy(self.box),
            pbc=None if self.pbc is None else cp.asnumpy(self.pbc),
        )

    def has_extension(self, name: str) -> bool:
        """Report that no per-bead extension exists.
        报告不存在逐 bead 扩展。

        Per-bead extensions would have to be defined bead by bead; the first
        version supports position- and cell-driven providers only, so silently
        forwarding a state-level extension (a spin tensor, for instance) would
        hand the provider a physically wrong object.  Providers that need one
        should be adapted explicitly.

        逐 bead 扩展必须按 bead 定义；首版只支持位置与盒子驱动的 provider，因此静默转发状态
        级扩展（例如自旋张量）会把物理上错误的对象交给 provider。需要这类扩展的 provider
        应显式适配。

        Args:
            name: Extension name. / 扩展名。

        Returns:
            Always ``False``.
        """
        return False

    def get_extension(self, name: str, required: bool = False) -> None:
        """Refuse to forward a state-level extension to a provider.
        拒绝把状态级扩展转发给 provider。

        Args:
            name: Extension name. / 扩展名。
            required: Ignored. / 忽略。

        Raises:
            KeyError: Always, because no per-bead extension exists.
        """
        raise KeyError(
            f"per-bead extension {name!r} is not available; "
            "position- and cell-driven providers only"
        )


class BeadForcePacket:
    """Forces, energies and virials for every bead, assembled by the evaluator.
    由求值器组装的逐 bead 力、能量与维里。

    Arrays are owned by the packet.  Properties that were not requested are
    ``None``, and ``available`` records which ones are present so a caller can
    fail loudly instead of reading a stale field.

    数组归力包所有。未请求的属性为 ``None``，``available`` 记录哪些存在，使调用方能明确
    报错而不是读到过期字段。

    Attributes:
        forces: ``(P, N, 3)`` in eV/Angstrom, or ``None``.
            / ``(P, N, 3)``，单位 eV/Å，或 ``None``。
        energy: ``(P,)`` total potential energies used by the integrator, in eV.
        physical_energy: ``(P,)`` physical potential energies in eV. For an
            unbiased packet this aliases ``energy``.
        bias_energy: Effective centroid bias energy in eV, or ``None``.
        cv: Scalar collective variable of a biased packet, when available.
        virial: ``(P, 3, 3)`` virials in eV, or ``None``.
            / ``(P, 3, 3)`` 维里，单位 eV，或 ``None``。
        available: Property names present in this packet.
            / 本力包中存在的属性名。
        P: Number of beads. / bead 数。
        N: Number of atoms. / 原子数。
    """

    __slots__ = ("forces", "energy", "physical_energy", "bias_energy", "cv",
                 "virial", "available", "P", "N")

    def __init__(
        self,
        forces: Optional[Any],
        energy: Optional[Any],
        virial: Optional[Any],
        available: FrozenSet[str],
        P: int,
        N: int,
        *,
        physical_energy: Optional[Any] = None,
        bias_energy: Optional[float] = None,
        cv: Optional[float] = None,
    ) -> None:
        self.forces = forces
        self.energy = energy
        self.physical_energy = energy if physical_energy is None else physical_energy
        self.bias_energy = bias_energy
        self.cv = cv
        self.virial = virial
        self.available = frozenset(available)
        self.P = int(P)
        self.N = int(N)

    def require(self, name: str) -> Any:
        """Return a property or raise if it was not requested.
        返回某个属性；未请求时抛错。

        Args:
            name: Property name, e.g. ``"forces"``. / 属性名。

        Returns:
            The stored array. / 存储的数组。

        Raises:
            KeyError: If the property is not in this packet.
        """
        if name not in self.available:
            raise KeyError(
                f"property {name!r} was not requested; available: "
                f"{sorted(self.available)}"
            )
        return getattr(self, _FIELD_NAMES[name])


#: Mapping from provider property names to packet attributes.
_FIELD_NAMES: Dict[str, str] = {
    FORCES: "forces",
    POTENTIAL_ENERGY: "energy",
    VIRIAL: "virial",
}

#: Properties this evaluator can assemble.
_SUPPORTED_PROPERTIES: Tuple[str, ...] = (FORCES, POTENTIAL_ENERGY, VIRIAL)


def _supports_batch_storage(bead_r, centroid, xp):
    """Require plain FP64 positions on one backend and the current device."""
    if (type(bead_r) is not xp.ndarray or type(centroid) is not xp.ndarray
            or bead_r.ndim != 3 or bead_r.shape[0] == 0 or bead_r.shape[2] != 3
            or centroid.shape != bead_r.shape[1:]
            or bead_r.dtype != xp.float64 or centroid.dtype != xp.float64):
        return False
    return xp is np or bead_r.device.id == centroid.device.id == cp.cuda.runtime.getDevice()


class BeadForceEvaluator:
    """Evaluate bead forces and cache the owned packet.
    求值 bead 力并缓存自有力包。

    A homogeneous built-in force route may opt in with a callable
    ``compute_batch`` for explicitly declared properties. Other routes use
    the checked single-bead evaluator.

    Cache reuse requires exact geometry, the live provider for each property,
    and explicit parameter keys. External adapters declare their own dependencies
    and key, or opt into pure forwarding with ``bead_route_passthrough = True``.
    They identify children with ``model_for(property)`` or a single ``providers()``
    entry. Opaque adapters evaluate every bead afresh.

    缓存复用要求几何精确相同、每个属性的 provider 相同，并有显式参数键。无 registry
    的适配器可以用 ``providers()`` 声明单一 provider，或用 ``model_for(property)``
    声明属性路由。路由无法解析时重新求值每个 bead。

    The exact comparison is what makes the reuse contract testable: the last
    kick of a step and the first kick of the next step see identical geometry
    (only momenta and the thermostat changed in between), so the second one
    hits, while the two kicks inside one step are separated by the free
    propagation and therefore miss.

    正是精确比较使复用契约可测：一步的末次力踢与下一步的首个力踢面对相同几何（中间只改了
    动量与恒温器），所以第二次命中；而同一步内的两次力踢之间隔着自由传播，不会命中。

    Attributes:
        properties: The configured property superset requested by ``compute``.
            / ``compute`` 请求的属性超集。
    """

    def __init__(
        self,
        evaluator: Any,
        properties: Sequence[str] = (FORCES,),
        *,
        check_finite: bool = True,
        extra_key: Optional[Any] = None,
    ) -> None:
        """Wrap a force evaluator for bead-wise use.
        封装求值器以供逐 bead 使用。

        Args:
            evaluator: Object with ``compute_fresh(state, context, properties)``
                and ``validate_properties(properties)``.
                / 具有这两个方法的求值器。
            properties: Property superset for ``compute``. A single call fills
                it for subsequent estimator reads at the same geometry.
                / ``compute`` 一次填满属性超集，供同一几何上的估计量读取。
            check_finite: Check each requested result for finite values.
                Shape, dtype and device are always checked.
                / 对请求的结果检查有限性。形状、类型与设备始终检查。
            extra_key: Optional callable ``f(state) -> object`` whose result joins
                the cache key.  This is the seam for neighbour-list identity or
                any other input the cache cannot derive from geometry.
                / 可选的可调用对象 ``f(state) -> object``，其结果并入缓存键。邻居表身份或
                其他无法从几何推出的输入通过这个接缝纳入。

        Raises:
            ValueError: If no properties are given or one is unsupported.
        """
        properties = tuple(properties)
        if not properties:
            raise ValueError("at least one property must be requested")
        unsupported = tuple(p for p in properties if p not in _SUPPORTED_PROPERTIES)
        if unsupported:
            raise ValueError(
                f"unsupported bead properties: {unsupported}; "
                f"supported: {_SUPPORTED_PROPERTIES}"
            )
        self._evaluator = evaluator
        self.properties: Tuple[str, ...] = tuple(dict.fromkeys(properties))
        self.check_finite = bool(check_finite)
        self._extra_key = extra_key

        self._provider_routes(self.properties)
        self._packet: Optional[BeadForcePacket] = None
        self._geometry: Optional[Tuple[Any, ...]] = None
        self.evaluations = 0

    def _scope_components(self):
        return (self._evaluator,)

    def checkpoint_identity(self):
        extra_key = None
        if self._extra_key is not None:
            describe = getattr(self._extra_key, "checkpoint_identity", None)
            if not callable(describe):
                raise TypeError("BeadForceEvaluator extra_key requires checkpoint_identity()")
            extra_key = describe()
        return {"inner": evaluator_identity(self._evaluator),
                "properties": list(self.properties), "check_finite": self.check_finite,
                "extra_key": extra_key}

    def validate_properties(self, properties: Optional[Sequence[str]] = None) -> None:
        """Ask the wrapped evaluator to confirm it provides every property.
        让被封装求值器确认它能提供全部属性。

        Accepts the driver's ``validate_properties(properties)`` call shape as
        well as a no-argument call; the argument only narrows the check.

        既接受 driver 的 ``validate_properties(properties)`` 调用形式，也接受无参调用；
        参数只用于收窄检查范围。

        Args:
            properties: Properties to confirm; defaults to the configured
                superset. / 要确认的属性；默认用配置的超集。

        Raises:
            ValueError: If a requested property is unavailable.
        """
        requested = self.properties if properties is None else tuple(properties)
        outside = set(requested) - set(self.properties)
        if outside:
            raise ValueError(
                f"properties {sorted(outside)} are outside the configured "
                f"superset {sorted(self.properties)}"
            )
        self._evaluator.validate_properties(list(requested))

    def validate_neighbor_binding(self, properties, *, state=None):
        """A kick requests forces but compute() fills the configured superset."""
        validate_provider_neighbors(self._evaluator, self.properties, state=state)

    def _provider_routes(self, properties, *, check_capabilities=False):
        registry, routes = describe_force_routes(
            self._evaluator, properties, check_capabilities=check_capabilities
        )
        checked = set()
        for route in routes:
            for member in route.members:
                if member.role == "model" and id(member.owner) not in checked:
                    _check_provider_dependencies(member.owner)
                    checked.add(id(member.owner))
        return registry, routes

    def _current_key(self, state, bead_r, xp, properties, routes):
        """Own geometry and parameter values. Keep callable and route identity by reference."""
        identities, configuration, parameters = [], [], []
        seen = set()
        for route in routes:
            for member in route.members:
                if member.role == "unresolved":
                    return None
                owner = member.owner
                identities.append(owner)
                configuration.append((member.path, member.role, member.configuration))
                if id(owner) in seen:
                    continue
                seen.add(id(owner))
                if member.role == "dispatch":
                    continue
                if member.role in ("forward", "transform"):
                    if not _adapter_geometry_only(member):
                        return None
                method = getattr(owner, "cache_parameter_key", None)
                if member.role != "sum":
                    if callable(method):
                        value = method()
                        if value is None:
                            return None
                        parameters.append(value)
                    elif member.role != "forward":
                        return None
                for name in ("compute_fresh", "compute"):
                    callback = getattr(owner, name, None)
                    if isinstance(callback, MethodType):
                        identities.extend((callback.__self__, callback.__func__))
                    else:
                        identities.append(callback)
        extra = self._extra_key(state) if self._extra_key is not None else None
        try:
            dynamic_keys = _copy_bead_key((parameters, extra))
        except (TypeError, RecursionError):
            return None
        box, pbc = state.box, state.pbc
        return tuple(identities), (
            properties, self.check_finite, tuple(configuration),
            xp.array(bead_r, copy=True), None if box is None else xp.array(box, copy=True),
            xp.array(state.local.atomic_number, copy=True), None if pbc is None else xp.array(pbc, copy=True),
            dynamic_keys,
        )

    @staticmethod
    def _keys_match(cached: Any, current: Any) -> bool:
        """Compare routing and callables by identity and key values exactly."""
        old_routes, old_values = cached
        routes, values = current
        return (
            len(old_routes) == len(routes)
            and all(old is new for old, new in zip(old_routes, routes))
            and exact_equal(old_values, values)
        )

    def compute(
        self,
        state: Any,
        context: Any = None,
        properties: Optional[Sequence[str]] = None,
    ) -> BeadForcePacket:
        """Return the force packet, reusing it when all cache inputs match.
        返回力包，所有缓存输入均匹配时复用。

        Args:
            state: Simulation state with a populated ring-polymer extension.
                / 具有已填充环聚合物扩展的模拟状态。
            context: Context forwarded to the provider. / 传给 provider 的上下文。
            properties: Subset of the configured superset that the caller needs;
                used as an assertion, not as a cache key.
                / 调用方需要的、配置超集的子集；用作断言，不作缓存键。

        Returns:
            The cached or freshly assembled packet.

        Raises:
            ValueError: If ``properties`` lies outside the configured superset,
                or the extension is missing.
        """
        if properties is not None:
            requested = set(properties)
            missing = requested - set(self.properties)
            if missing:
                raise ValueError(
                    f"properties {sorted(missing)} are outside the configured "
                    f"superset {sorted(self.properties)}"
                )
        return self.evaluate(state, context)

    def evaluate(
        self,
        state: Any,
        context: Any = None,
        properties: Optional[Sequence[str]] = None,
    ) -> BeadForcePacket:
        """Evaluate exactly the requested bead properties.

        Omit ``properties`` for the configured superset. An explicit empty
        request returns an empty packet without a provider call.
        """
        requested = self.properties
        if properties is not None:
            requested = tuple(dict.fromkeys(properties))
            missing = set(requested) - set(self.properties)
            if missing:
                raise ValueError(
                    f"properties {sorted(missing)} are outside the configured "
                    f"superset {sorted(self.properties)}"
                )
        extension = state.get_extension("ring_polymer")
        if extension is None or extension.bead_r is None:
            raise ValueError("BeadForceEvaluator requires a populated ring_polymer extension")
        bead_r = extension.bead_r
        if not requested:
            P, N = bead_r.shape[:2]
            return BeadForcePacket(None, None, None, frozenset(), P, N)
        xp = _array_module(bead_r, state.local.r)
        evaluator = self._evaluator
        registry, routes = self._provider_routes(requested)
        current = self._current_key(state, bead_r, xp, requested, routes)
        batch_method = None
        if registry is not None:
            models = tuple(route.model for route in routes)
            if _supports_batch_storage(bead_r, state.local.r, xp) and all(
                member.role != "unresolved" for route in routes for member in route.members
            ):
                batch_method = _batch_force_method(registry, requested, models, bead_r.shape[0])
        # Reading a provider parameter key or extra_key can change the active route.
        # The scalar call below resolves it again. Never publish under the old key or
        # bypass dispatch with a batch method selected from the previous configuration.
        if current is not None or batch_method is not None:
            # A cached packet and a batch call both bypass scalar property validation.
            # Check live capabilities before confirming the route after metadata reads.
            validate = getattr(self._evaluator, "validate_properties", None)
            if callable(validate):
                validate(list(requested))
            has_adapter = any(member.role in ("forward", "transform", "sum")
                              for route in routes for member in route.members)
            if self._evaluator is not evaluator or has_adapter:
                live_registry, live_routes = self._provider_routes(requested, check_capabilities=True)
                matches = live_registry is registry and same_force_routes(routes, live_routes)
            elif registry is not None:
                matches = _force_routes_match(evaluator, registry, requested, models)
                if not matches:
                    self._provider_routes(requested)
            else:
                matches = True
            if not matches:
                current = batch_method = None
        if current is not None:
            identities, values = current
            method_identity = (
                (batch_method.__self__, batch_method.__func__)
                if isinstance(batch_method, MethodType) else (batch_method,)
            )
            current = identities + (registry,) + method_identity, values
        if current is None:
            self._packet = None
            self._geometry = None
        elif self._geometry is not None and self._keys_match(self._geometry, current):
            return self._packet

        # Evaluate into locals and publish only once the whole packet is valid.
        # Publishing the key first would leave a "new identity, old result" pair
        # behind whenever a provider raises, and the next call would then return
        # the previous packet as if it belonged to the new geometry.
        # 先在局部完成求值，全部成功后再发布。若先发布键，一旦 provider 抛异常就会留下
        # 「新身份 + 旧结果」的组合，下一次调用会把上一个力包当成新几何的结果返回。
        with check_independent_geometries(bead_r.shape[0]):
            packet = self._evaluate(state, context, bead_r, xp, requested, batch_method)
        if current is not None:
            self._packet = packet
            self._geometry = current
        return packet

    def _evaluate(
        self,
        state: Any,
        context: Any,
        bead_r: Any,
        xp: Any,
        properties: Sequence[str],
        batch_method: Optional[Any],
    ) -> BeadForcePacket:
        """Assemble an owned packet from the selected execution route."""
        P = int(bead_r.shape[0])
        N = int(bead_r.shape[1])
        device = getattr(bead_r, "device", None)
        shapes = {FORCES: (N, 3), POTENTIAL_ENERGY: (), VIRIAL: (3, 3)}

        if batch_method is not None:
            views = tuple(BeadView(state, index) for index in range(P))
            result = batch_method(views, context, properties=properties)
            arrays = {}
            for prop, value in self._requested_results(result, properties):
                if type(value) is not xp.ndarray:
                    raise TypeError(f"property {prop!r} must be a {xp.__name__} array")
                self._check_shape(value, (P, *shapes[prop]), prop, device)
                arrays[prop] = value.copy()
            self.evaluations += P
        else:
            arrays = {prop: xp.empty((P, *shapes[prop]), dtype=xp.float64)
                      for prop in properties}
            for index in range(P):
                view = BeadView(state, index)
                result = self._evaluator.compute_fresh(view, context, list(properties))
                for prop, value in self._requested_results(result, properties):
                    # Copy borrowed results before the next provider call.
                    owned = xp.array(xp.asarray(value), copy=True)
                    self._check_shape(owned, shapes[prop], prop, device)
                    arrays[prop][index] = owned
                self.evaluations += 1

        if self.check_finite:
            for prop, name in _FIELD_NAMES.items():
                array = arrays.get(prop)
                if array is not None and not bool(xp.isfinite(array).all()):
                    raise ValueError(
                        f"non-finite {name} returned by the provider"
                    )

        return BeadForcePacket(
            forces=arrays.get(FORCES),
            energy=arrays.get(POTENTIAL_ENERGY),
            virial=arrays.get(VIRIAL),
            available=frozenset(properties),
            P=P,
            N=N,
        )

    @staticmethod
    def _requested_results(result, properties):
        if not isinstance(result, dict):
            raise TypeError(
                f"force evaluator returned {type(result).__name__}, expected a property dict"
            )
        for prop in properties:
            if prop not in result:
                raise ValueError(f"provider did not return requested property {prop!r}")
            yield prop, result[prop]

    @staticmethod
    def _check_shape(
        array: Any, expected: Tuple[int, ...], prop: str, device: Any = None
    ) -> None:
        """Reject a wrong shape, dtype or device before it enters the packet."""
        if array.shape != expected:
            raise ValueError(
                f"property {prop!r} has shape {tuple(array.shape)}, "
                f"expected {expected}"
            )
        if array.dtype != cp.float64:
            raise ValueError(
                f"property {prop!r} has dtype {array.dtype}, expected float64"
            )
        if device is not None:
            actual = getattr(array, "device", None)
            if actual is not None and actual != device:
                raise ValueError(
                    f"property {prop!r} is on device {actual}, expected {device}"
                )

    def invalidate(
        self,
        fields: Optional[Sequence[str]] = None,
        *,
        state: Any = None,
        context: Any = None,
    ) -> None:
        """Drop the cached packet.
        丢弃缓存的力包。

        Supports both call shapes used in the engine: a driver passes ``fields``
        positionally with ``state``/``context`` keywords, while an opaque
        boundary may call it with no arguments at all.

        支持引擎中的两种调用形式：driver 位置传 ``fields``、关键字传 ``state``/``context``；
        opaque 边界可以完全无参调用。

        Args:
            fields: Changed field names, or ``None`` for everything.
                / 变化的字段名；``None`` 表示全部。
            state: Ignored, accepted for signature compatibility.
                / 忽略，仅为签名兼容。
            context: Ignored, accepted for signature compatibility.
                / 忽略，仅为签名兼容。
        """
        self._packet = None
        self._geometry = None
        if hasattr(self._evaluator, "invalidate"):
            self._evaluator.invalidate(fields, state=state, context=context)
