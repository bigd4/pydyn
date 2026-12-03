"""Ring-polymer ensembles for NVE, PILE-L NVT and isotropic BZP NPT."""

from hashlib import sha256
import math
from typing import Any, Dict, Optional

from ...constants import Constants
from ...constraints import RemoveCOMMomentum
from ...context import pressure_from_eVA3
from ...forces.ownership import component_evaluators
from ...forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from ...schedules import Constant
from ..ensembles.base import Ensemble
from .beadforce import BeadForceEvaluator
from .estimators import (
    _centroid_virial_tensor,
    _estimate_observables,
    _estimate_pressure_stress,
    _has_positive_volume,
    kinetic_cv,
)
from .operators import (
    BZPBarostatKickOp,
    BZPBarostatOUOp,
    BZPCentroidCellOp,
    BeadKickOp,
    CentroidDriftOp,
    ModePropagationOp,
    PILELangevinOp,
    _extension,
    _extension_geometry,
)
from .ringpolymer import _array_module, bead_to_mode, build_mode_matrix, spring_energy
from .routes import centroid_bias_name as _centroid_bias_name

__all__ = ["PIMDBase", "PIMDNVE", "PIMDNVT", "PIMDNPT"]


# Captured at import so a later class-level monkeypatch is detectable: the support
# claim is about the built-in operation, and ``type(x) is RemoveCOMMomentum`` alone
# still passes when ``RemoveCOMMomentum.apply`` itself has been replaced.
# 在导入时捕获，使之后的类级 monkeypatch 可被发现：支持声明针对的是内建操作，而只查
# ``type(x) is RemoveCOMMomentum`` 在 ``RemoveCOMMomentum.apply`` 被替换时仍然放行。
_ORIGINAL_REMOVE_COM_APPLY = RemoveCOMMomentum.apply


def _free_ring_steps(kind, first_drift, second_drift):
    """Combine commuting centroid and internal-mode flows for one MD timestep."""
    modes = ModePropagationOp(kind)
    if kind == "cayley":
        # Two half-duration Cayley maps do not compose to the full Cayley map.
        return [(first_drift, 0.5), (modes, 1.0), (second_drift, 0.5)]
    return [(first_drift, 0.5), (modes, 0.5), (second_drift, 0.5), (modes, 0.5)]


def _trajectory_entropy(seed: int) -> bytes:
    # Include every bit of the root, while keeping checkpoint integers bounded.
    return sha256(seed.to_bytes((seed.bit_length() + 7) // 8, "little")).digest()


def _component_seed(entropy: bytes, role: str, index: int) -> int:
    # Fixed, delimited role and index domains stay distinct even when NumPy
    # concatenates the seed's integer words with the stream ID and draw index.
    domain = f"pydyn.pimd.trajectory_seed.v1/{role}/{index:x}/".encode("ascii")
    return int.from_bytes(domain + entropy + b"\x01", "little")


class _WithoutConstraints:
    """Read-only view of a context whose ``constraints`` tuple is empty.
    把 ``constraints`` 视为空元组的上下文只读视图。

    ``ResolvedSimulationContext`` is frozen, so suppressing the parent's
    constraint pass by assignment raises.  This proxy delegates every other
    attribute to the original object and never writes to it.

    ``ResolvedSimulationContext`` 是 frozen 的，用赋值去屏蔽父类的约束步骤会抛异常。本代理
    把其余属性全部转发给原对象，且绝不写入它。
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "_inner", inner)

    @property
    def constraints(self) -> tuple:
        """Empty tuple: the constraints are applied by the ensemble instead."""
        return ()

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)


class PIMDBase(Ensemble):
    """Shared PIMD estimators, pressure, stress and ring-polymer Hamiltonian.
    共享的 PIMD 估计量、压力、应力与环聚合物哈密顿量。

    Every output here consumes the force packet that the integration step already
    produced, so reporting never triggers an extra force evaluation: the packet
    cache is keyed on the geometry, and at the end of a step the last kick has
    just evaluated exactly that geometry.

    这里的每项输出都消费积分步已经产生的力包，因此输出不会触发额外的力评估：力包缓存以
    几何为键，而一步结束时最后一次力踢求值的正是该几何。

    Attributes:
        force_evaluator: The bead force evaluator. / bead 力求值器。
    """

    _requires_potential_energy = True
    _variable_cell = False

    def __init__(self, force_evaluator: Any) -> None:
        """Store the evaluator used for every reported quantity.
        保存用于所有输出量的求值器。

        Args:
            force_evaluator: Evaluator with the ensemble's required properties.
                / 提供系综所需属性的求值器。

        Raises:
            ValueError: If the ensemble needs potential energy and the evaluator
                lacks it.
        """
        available = tuple(getattr(force_evaluator, "properties", ()))
        if self._requires_potential_energy and POTENTIAL_ENERGY not in available:
            raise ValueError(
                "PIMD ensembles need the potential energy for the ring-polymer "
                "Hamiltonian. Construct BeadForceEvaluator with "
                f"properties=(FORCES, POTENTIAL_ENERGY[, VIRIAL]), got {available}"
            )
        self.force_evaluator = force_evaluator

    def _trajectory_initializers(self, initializers, root_seed):
        """Resolve local generators without changing the supplied initializers."""
        from .initializer import RingPolymerInitializer

        entropy = _trajectory_entropy(root_seed)
        bound = {}
        for initializer in initializers:
            if type(initializer) is RingPolymerInitializer:
                key = id(initializer)
                if key not in bound:
                    local = initializer
                    if initializer.rng is None:
                        seed = _component_seed(entropy, "initializer", len(bound))
                        local = initializer._with_trajectory_seed(seed)
                    bound[key] = local
                initializer = bound[key]
            yield initializer

    def _plan_trajectory_noise(self, root_seed):
        """Allocate one stream per active stochastic operator, in role order."""
        entropy = _trajectory_entropy(root_seed)
        roles = {PILELangevinOp: "pile", BZPBarostatOUOp: "bzp-piston"}
        seen = {role: set() for role in roles.values()}
        bindings = []
        for op, _ in self.op_list:
            role = roles.get(type(op))
            key = id(op)
            if role is None or key in seen[role]:
                continue
            index = len(seen[role])
            seen[role].add(key)
            if getattr(op, "_trajectory_seed_bound", False):
                raise ValueError("A trajectory-seeded PIMD operator belongs to one Simulation")
            if op.seed is None and op.rng is None:
                bindings.append((op, _component_seed(entropy, role, index)))

        def bind():
            if any(op.seed is not None or op.rng is not None for op, _ in bindings):
                raise RuntimeError("A PIMD random source changed during trajectory seed binding")
            for op, seed in bindings:
                op.seed = seed
                op._trajectory_seed_bound = True

        return {id(op): seed for op, seed in bindings}, bind

    def _require_consistent_entry(self, state: Any) -> None:
        """Refuse to integrate if state and beads already disagree.
        若状态与 bead 在进入时就不一致，拒绝继续积分。

        The driver reconciles the centroid and the beads after applying constraints,
        so a supported configuration arrives here consistent.  This check remains the
        guard for the paths that do not go through the driver -- a direct ensemble call
        or an external writer -- where the two representations can still disagree and
        the first kick would silently restore the momentum the constraint removed.

        driver 在施加约束后会同步质心与 bead，因此受支持的配置到达这里时是一致的。本检查仍是
        不经过 driver 的路径（直接调用系综、外部写入）的守卫：那里两种表示仍可能不一致，而首个
        力踢会静默把被去掉的动量恢复回来。

        Args:
            state: Simulation state about to be integrated.
                / 即将积分的模拟状态。

        Raises:
            ValueError: If the centroid and the bead mean disagree.
        """
        # Checked on every step, not once per state identity.  An external writer
        # can desynchronise the two representations between steps, and certifying a
        # state object once would let every later modification through.  The check
        # is two reductions, which is negligible next to a force evaluation.
        # 每步都检查，而不是按 state 身份只查一次。外部写入可能在任何两步之间破坏两种表示的一致
        # 性，而"认证一次"会放过之后的所有修改。该检查是两次归约，相对一次力评估可以忽略。
        extension = _extension(state)
        extension.validate_physical_parameters()
        mismatch_r, mismatch_p = extension.centroid_mismatch(state)
        # The maximum absolute gap is non-finite if any bead or centroid entry
        # is non-finite, including matching infinities in both representations.
        if not math.isfinite(mismatch_r) or not math.isfinite(mismatch_p):
            raise ValueError("non-finite bead or centroid coordinates or momenta at step entry")
        scale_r = max(1.0, float(abs(state.r).max()))
        scale_p = max(1.0, float(abs(state.p).max()))
        if mismatch_r > 1e-10 * scale_r or mismatch_p > 1e-10 * scale_p:
            raise ValueError(
                "state.r/state.p disagree with the bead means at the start of "
                "the step (dr={:.3e}, dp={:.3e}).  The driver's initialization "
                "path applies constraints without broadcasting; configure no "
                "constraints, or route them through this ensemble."
                .format(mismatch_r, mismatch_p)
            )

    def check_preconditions(self, state: Any, context: Any) -> None:
        """Validate the trajectory configuration before initialization, integration or restore.

        The context is resolved at the relevant clock. The cell and periodicity
        may come from a staged checkpoint with no populated bead arrays yet.
        """
        self.check_constraints(getattr(context, "constraints", ()))
        if self._variable_cell:
            owners = (self, *(op for op, _ in self.op_list))
            evaluators = (evaluator for owner in owners for evaluator in component_evaluators(owner))
            name = _centroid_bias_name(evaluators, variable_cell=True)
            if name is not None:
                raise ValueError(
                    f"centroid bias {name} requires a fixed cell; "
                    f"{type(self).__name__} changes the cell. If the bias is an inactive "
                    "candidate, declare the selected provider with model_for(property)."
                )
        check_context = getattr(self, "check_context", None)
        if callable(check_context):
            check_context(context)
        check_state = getattr(self, "check_state", None)
        if callable(check_state):
            check_state(state)

    def check_step_entry(self, state: Any, context: Any) -> None:
        """Validate the live frame before a step callback or a PIMD operator runs."""
        self.check_preconditions(state, context)
        self._require_consistent_entry(state)

    def _prepare_step(self, state: Any, context: Any) -> None:
        """Set ensemble-specific masses after the entry checks have passed."""

    def step(self, state: Any, context: Any, dt: float, *, hooks: Any = ()) -> None:
        """Integrate one step with constraints routed through the centroid bridge.
        积分一步，约束经质心桥接。

        ``Ensemble.step`` applies ``context.constraints`` to ``State.p`` only.
        For a ring polymer that is silently wrong: the bead momenta keep the old
        centroid, and the next operator restores it from their mean, undoing the
        projection.  The constraints are therefore applied here and immediately
        broadcast, which is the same rule the operators follow.

        ``Ensemble.step`` 只把约束作用在 ``State.p`` 上。对环聚合物这是静默错误：bead 动量
        仍带着旧质心，下一个算子又用它们的均值把质心恢复回去，投影等于没做。因此这里接管约束
        并立刻广播，与算子遵循同一规则。

        .. note::
           The driver calls this from both its initialization and step paths, so one
           rule covers both instead of the step entry discovering damage the
           initialization already did.

           driver 在初始化与步进两条路径上都会调用它，因此一条规则覆盖两者，而不是让步入口去
           发现初始化已经造成的损坏。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep in picoseconds. / 时间步（ps）。
            hooks: Geometry hooks forwarded to the operator loop.
                / 转发给算子循环的几何 hook。
        """
        self.check_step_entry(state, context)
        self._prepare_step(state, context)
        constraints = tuple(getattr(context, "constraints", ()) or ())
        if not constraints:
            super().step(state, context, dt, hooks=hooks)
            return

        # The resolved context is a frozen dataclass, so it cannot be mutated to
        # suppress the constraint pass.  Hand the operator loop a read-only view
        # with an empty ``constraints`` instead, then apply them here and
        # broadcast; nothing in the caller's context is written.
        # 解析后的上下文是 frozen dataclass，无法通过赋值屏蔽约束步骤。改为把 ``constraints``
        # 为空的只读视图交给算子循环，然后在这里施加约束并广播；不写调用方的任何东西。
        super().step(state, _WithoutConstraints(context), dt, hooks=hooks)
        self.apply_constraints(state, context)

    #: Constraint types a PIMD ensemble can honour.  Only mode-0 momentum
    #: projections: anything else has to be adapted explicitly.
    #: PIMD 系综能正确处理（模 0 动量投影）的约束类型。
    SUPPORTED_CONSTRAINTS: tuple = (RemoveCOMMomentum,)

    @classmethod
    def _check_constraint(cls, constraint: Any) -> None:
        """Accept only the exact built-in type with its original ``apply``.
        只接受精确的内建类型及其原始 ``apply``。

        ``isinstance`` is not enough: a subclass, or an instance that binds its own
        ``apply``, would be accepted and then run arbitrary code under the
        "mode-0 momentum projection" rubric.  Both are checked, because the
        support claim is about the operation, not about inheriting from a class
        that happens to be named the right thing.

        ``isinstance`` 不够：子类、或在实例上自行绑定 ``apply`` 的对象都会被接受，然后在
        "模 0 动量投影"的名义下跑任意代码。两者都要查，因为支持声明针对的是**操作本身**，而不是
        "继承了名字正确的类"。

        Args:
            constraint: Candidate constraint. / 候选约束。

        Raises:
            NotImplementedError: If the type or ``apply`` differs from the
                supported built-in.
        """
        exact = tuple(
            supported for supported in cls.SUPPORTED_CONSTRAINTS
            if type(constraint) is supported
        )
        if not exact:
            raise NotImplementedError(
                f"constraint type {type(constraint).__name__} is not supported by "
                f"the PIMD ensembles; supported exactly: "
                f"{[c.__name__ for c in cls.SUPPORTED_CONSTRAINTS]}"
            )
        if "apply" in vars(constraint):
            raise NotImplementedError(
                f"constraint {type(constraint).__name__} overrides apply on the "
                "instance; only the built-in operation is supported"
            )
        if type(constraint).apply is not _ORIGINAL_REMOVE_COM_APPLY:
            raise NotImplementedError(
                f"constraint {type(constraint).__name__}.apply is not the built-in "
                "operation; a class-level override needs an explicit adapter"
            )

    def check_constraints(self, constraints: Any) -> None:
        """Validate constraints before anything is applied.
        在施加任何约束之前校验。

        Called by the driver's initialization path and by :meth:`step`, so both go
        through one rule instead of the step entry discovering damage the
        initialization already did.

        由 driver 的初始化路径与 :meth:`step` 共同调用，使两者走同一条规则，而不是让步入口去
        发现初始化已经造成的损坏。

        Args:
            constraints: Iterable of constraints. / 约束的可迭代对象。

        Raises:
            NotImplementedError: If a constraint is not one of the supported
                built-ins applied unchanged. / 约束不是原样使用的受支持内建类型时。
        """
        for constraint in constraints or ():
            self._check_constraint(constraint)

    def reconcile_after_constraints(self, state: Any, context: Any) -> None:
        """Broadcast the centroid to the beads after constraints have run.
        约束运行后把质心广播到 bead。

        Without this the initialization leaves ``state.p`` projected while the
        beads still hold the unprojected momentum, and the first kick restores it.

        没有这一步，初始化会留下"``state.p`` 已投影、bead 仍持未投影动量"的状态，首个力踢就会
        把它恢复回来。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
        """
        extension = _extension(state)
        extension.broadcast_centroid(state, p=state.p)

    def apply_constraints(self, state: Any, context: Any) -> None:
        """Apply the configured constraints to the centroid and broadcast.
        把配置的约束作用到质心并广播。

        Only the mode-0 (whole-system) momentum constraint is supported: applying
        a centre-of-mass removal to every bead independently would remove
        momentum from each bead separately and change the internal modes, which
        is a different physical operation.  A constraint that moves the centroid
        is rejected explicitly, because the next ``sync_from_beads`` would
        overwrite that move.

        只支持模 0（全体系）的**动量**约束：对每个 bead 独立去质心动量会分别从每个 bead 去掉
        动量并改变内部模，那是另一种物理操作。改变质心**位置**的约束会被显式拒绝，因为下一次
        ``sync_from_beads`` 会覆盖它。

        .. warning::
           The driver's initialization path applies constraints to ``State``
           directly and does **not** come through here yet, so a configuration
           with constraints is still unsupported end-to-end.  Wiring the driver
           is an open item, not something this method can fix on its own.

           driver 的初始化路径仍直接对 ``State`` 施加约束，**不**经过这里，因此带约束的配置
           端到端仍不受支持。接通 driver 是未完成项，本方法无法独自解决。

        对环聚合物只有模 0（全体系）的约束有意义：对每个 bead 独立去质心动量会分别从每个
        bead 去掉动量并改变内部模，那是另一种物理操作。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
        """
        constraints = tuple(getattr(context, "constraints", ()) or ())
        if not constraints:
            return
        extension = _extension(state)
        xp = _array_module(state.r, state.p)
        # Reject unsupported constraints *before* running any of them: the check
        # used to happen after, so a failed configuration had already written to
        # the state.  A runtime refusal at the entry is what makes an unsupported
        # driver configuration fail instead of quietly bouncing on the first kick.
        # 在施加**之前**拒绝不支持的约束：原来的检查在之后，失败的配置已经写进了状态。
        # 在入口处运行时拒绝，才能让不支持的 driver 配置直接失败，而不是在首步力踢时被弹回去。
        self.check_constraints(constraints)
        centroid_before = xp.array(state.r, copy=True)
        for constraint in constraints:
            constraint.apply(state, context)

        # A constraint that moves the centroid cannot be honoured here: the next
        # ``sync_from_beads`` would overwrite it from the bead coordinates.  Only
        # mode-0 momentum projections are supported, and an unknown constraint is
        # rejected rather than silently treated as one.
        # 改变质心位置的约束在这里无法被正确实现：下一次 ``sync_from_beads`` 会用 bead 坐标
        # 把它覆盖掉。此处只支持模 0 的动量投影，未知约束显式拒绝而不是默认当作动量投影。
        if not bool(xp.array_equal(state.r, centroid_before)):
            raise NotImplementedError(
                "only mode-0 momentum constraints are supported by the PIMD "
                "ensemble; a constraint that moves the centroid would be undone "
                "by the next sync_from_beads"
            )
        extension.broadcast_centroid(state, p=state.p)

    def _packet(self, state: Any, context: Any) -> Any:
        """Return the packet, requiring the virial for pressure outputs."""
        packet = self.force_evaluator.compute(state, context)
        if VIRIAL not in packet.available:
            raise ValueError(
                "pressure and stress need the virial; construct "
                "BeadForceEvaluator with properties including VIRIAL"
            )
        return packet

    def get_kinetic_energy(self, state: Any, context: Any) -> float:
        """Return the centroid-virial kinetic energy in eV using bead forces."""
        extension = _extension(state)
        xp = _array_module(extension.bead_r)
        packet = self.force_evaluator.compute(state, context, properties=(FORCES,))
        tensor = _centroid_virial_tensor(extension, packet.forces, xp)
        return kinetic_cv(
            int(extension.P), context.target_temp, int(state.m.shape[0]), float(xp.trace(tensor))
        )

    def get_estimators(self, state: Any, context: Any) -> Dict[str, Any]:
        """Return every documented estimator for the current configuration.
        返回当前构型下的全部已记录估计量。

        Energies are in eV and pressures in GPa. Use ``K_cv``, ``PE`` and
        ``p_cv`` for physical observables. The alternative kinetic estimators
        are the primitive ``K_prim`` and the bead-zero-reference ``K_vir``.

        能量单位 eV，压力单位 GPa。物理输出使用 ``K_cv``、``PE`` 和 ``p_cv``。
        ``K_prim`` 是原始动能估计量，``K_vir`` 是以第一个珠子为参考的维里动能估计量。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。

        Returns:
            A dict with keys ``K_prim``, ``K_vir``, ``K_cv``, ``V_spring``,
            ``PE``, ``stress_cv``, ``p_prim``, ``p_cv``. A biased packet
            adds ``U_bias`` and ``CV`` from the same evaluation. Pressure and
            stress are ``None`` without a finite positive cell volume.
        """
        extension = _extension(state)
        P = int(extension.P)
        temperature = context.target_temp
        xp = _array_module(extension.bead_r, extension.bead_p)
        packet = self._packet(state, context)
        if POTENTIAL_ENERGY not in packet.available:
            raise ValueError("the full PIMD estimators need the potential energy")

        return _estimate_observables(state, extension, P, temperature, xp, packet)

    def _pressure_estimators(self, state: Any, context: Any) -> dict[str, Any]:
        estimate = self.get_estimators
        if (
            self._requires_potential_energy
            or getattr(estimate, "__func__", None) is not _ORIGINAL_GET_ESTIMATORS
        ):
            return estimate(state, context)
        properties = getattr(self.force_evaluator, "properties", None)
        if properties is None or VIRIAL not in properties or POTENTIAL_ENERGY in properties:
            return estimate(state, context)

        extension = _extension(state)
        xp = _array_module(extension.bead_r, extension.bead_p)
        packet = self._packet(state, context)
        if FORCES not in packet.available:
            raise ValueError("pressure and stress need the bead forces")
        return _estimate_pressure_stress(state, extension, xp, packet)

    def get_pressure(self, state: Any, context: Any) -> Optional[float]:
        """Centroid-virial pressure in GPa.
        质心-维里压力，单位 GPa。

        Only this estimator is a valid barostat target: the naive pressure carries
        a ``(P-1)*rho*k_B*T`` offset.

        只有该估计量可作为恒压器目标：朴素压力带有 ``(P-1)*ρ*k_B*T`` 偏置。
        """
        return self._pressure_estimators(state, context)["p_cv"]

    def get_stress(self, state: Any, context: Any, unit: str = "GPa") -> Any:
        """Centroid-virial stress tensor, positive in compression.
        质心-维里应力张量，压缩为正。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            unit: Target pressure unit. / 目标压力单位。

        Returns:
            A ``(3, 3)`` tensor in the requested unit.
        """
        stress = self._pressure_estimators(state, context)["stress_cv"]
        if unit == "GPa":
            return stress
        conversion = pressure_from_eVA3(1.0, unit)
        return None if stress is None else stress / pressure_from_eVA3(1.0, "GPa") * conversion

    def get_ring_polymer_hamiltonian(self, state: Any, context: Any) -> float:
        """Instantaneous Hamiltonian ``sum_b K_b + sum_b V_b + V_spring`` in eV.
        瞬时环聚合物哈密顿量，单位 eV。

        The bead kinetic and potential energy terms are summed over all beads.
        动能与势能项均对所有 bead 求和。
        """
        extension = _extension(state)
        xp = _array_module(extension.bead_r, extension.bead_p)
        P = int(extension.P)
        temperature = context.target_temp
        if callable(getattr(temperature, "value_at", None)):
            if P > 1 and not isinstance(temperature, Constant):
                raise ValueError("resolve the temperature schedule at the observation clock "
                                 "before requesting the instantaneous Hamiltonian")
            # Every spring frequency vanishes at P=1. A constant schedule also
            # gives the same spring coefficient at every clock.
            temperature = temperature.value_at(step=0, time=0.0)
        packet = self.force_evaluator.compute(state, context)
        if POTENTIAL_ENERGY not in packet.available:
            raise ValueError(
                "the force packet lacks the potential energy needed by the "
                "ring-polymer Hamiltonian"
            )
        kinetic = (
            0.5
            * xp.sum(extension.bead_p**2 / state.m[None, :, None])
            * Constants.mv2_to_e
        )
        modes_q = bead_to_mode(extension.bead_r, build_mode_matrix(P, xp=xp))
        springs = spring_energy(modes_q, P, temperature, state.m, xp=xp)
        return float(kinetic + xp.sum(packet.energy) + springs)

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Return the Hamiltonian conserved by free-ring and physical-force flow."""
        if int(_extension_geometry(state).P) > 1:
            temperature = context.target_temp
            static = getattr(context, "target_temp_is_static", None)
            if static is None:
                static = isinstance(temperature, Constant) or not callable(
                    getattr(temperature, "value_at", None)
                )
            if not static:
                return None
        return self.get_ring_polymer_hamiltonian(state, context)


# Preserve estimator overrides when selecting the force-and-virial path.
_ORIGINAL_GET_ESTIMATORS = PIMDBase.get_estimators


class PIMDNVT(PIMDBase):
    """PILE-L thermostatted path-integral MD.
    PILE-L 恒温的路径积分分子动力学。

    The Langevin operator is applied at both ends of the step, so it acts on half
    steps and every mode relaxes towards ``m*k_B*T_eff``.

    恒温算子施加在一步的两端，因此作用在半步上，每个模都向 ``m*k_B*T_eff`` 弛豫。

    Attributes:
        thermostat: The PILE-L operator. / PILE-L 算子。
    """

    _requires_potential_energy = False

    def __init__(
        self,
        force_evaluator: Any,
        pilescale: float = 1.0,
        tau: float = 0.1,
        rng: Optional[Any] = None,
        kind: str = "exact",
        seed: Optional[int] = None,
    ) -> None:
        """Compose the NVT operator list.
        组合 NVT 算子序列。

        Args:
            force_evaluator: Bead force evaluator. / bead 力求值器。
            pilescale: Internal-mode damping multiplier. / 内部模阻尼倍数。
            tau: Centroid damping time in picoseconds. / 质心阻尼时间（ps）。
            rng: Random source for the thermostat. / 恒温器的随机源。
            kind: Propagator family. / 传播子族。
        """
        super().__init__(force_evaluator)
        self.thermostat = PILELangevinOp(
            pilescale=pilescale, tau=tau, rng=rng, seed=seed
        )
        kick = BeadKickOp(force_evaluator)
        self.op_list = [
            (self.thermostat, 0.5),
            (kick, 0.5),
            *_free_ring_steps(kind, CentroidDriftOp(), CentroidDriftOp()),
            (kick, 0.5),
            (self.thermostat, 0.5),
        ]

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Return ``None`` because PILE-L exchanges untracked heat with its bath."""
        return None


class PIMDNPT(PIMDBase):
    """BZP isothermal-isobaric path-integral MD (isotropic).
    BZP 等温等压路径积分分子动力学（各向同性）。

    Operator order follows the reference: the piston kick precedes the particle
    kick at both ends, both ends carry a particle and a piston thermostat, and the
    centroid/cell affine flow happens twice, interleaved with the free
    propagation.

    算子顺序照参考实现：两端都由活塞踢先于粒子踢，两端都带粒子与活塞恒温，质心/盒子的仿射流
    出现两次并与自由传播交错。

    The piston mass is ``W = 3*N*tau_p^2*P*k_B*T_ref`` in ``amu*Angstrom^2``.
    It remains fixed at the value derived from the reference temperature.

    活塞质量为 ``W = 3·N·τ_p²·P·k_B·T_ref``，单位 ``amu·Å²``，按参考温度固定。

    Attributes:
        barostat: The piston OU operator, exposed for its velocity and mass.
            / 活塞 OU 算子，暴露速度与质量。
        pressure: External pressure in GPa. / 外部压强（GPa）。
    """

    _variable_cell = True

    def __init__(
        self,
        force_evaluator: Any,
        pressure: float = 0.0,
        tau_p: float = 0.5,
        tau_t: float = 0.1,
        pilescale: float = 1.0,
        rng: Optional[Any] = None,
        kind: str = "exact",
        seed: Optional[int] = None,
    ) -> None:
        """Compose the NPT operator list.

        Args:
            force_evaluator: Bead force evaluator.
            pressure: External pressure in GPa.
            tau_p: Barostat coupling time in picoseconds.
            tau_t: Centroid thermostat coupling time in picoseconds.
            pilescale: Internal-mode damping multiplier.
            rng: Random source shared by the thermostats.
            kind: Propagator family.
        """
        super().__init__(force_evaluator)
        for name, value in (("pressure", pressure), ("tau_p", tau_p),
                            ("tau_t", tau_t), ("pilescale", pilescale)):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite, got {value}")
        if not (float(tau_p) > 0.0 and float(tau_t) > 0.0):
            raise ValueError("tau_p and tau_t must be > 0")
        if not (float(pilescale) > 0.0):
            raise ValueError("pilescale must be > 0")
        self.pressure = float(pressure)
        self.tau_p = float(tau_p)
        # The barostat draws noise too; leaving it on the global stream made the
        # public ``seed`` argument ineffective for NPT, which the review caught by
        # changing the global seed and watching the first step move.
        # 活塞也抽噪声；把它留在全局流上会让 NPT 的公开 ``seed`` 参数失效——审阅正是通过改变
        # 全局种子、观察首步变化发现了这一点。
        self.barostat = BZPBarostatOUOp(
            tau_p=tau_p, rng=rng, seed=seed, stream_id=1
        )
        # Exposed as an attribute and seeded, not local and unseeded: a checkpoint
        # has to reach both random operators, and the public ``seed`` argument was
        # silently dropped here, leaving NPT on the global stream.
        # 暴露为属性并传入种子，而不是局部且无种子：检查点必须能触达两个随机算子，而这个公开的
        # ``seed`` 参数在这里被静默丢弃，使 NPT 落在全局随机流上。
        self.thermostat = PILELangevinOp(
            pilescale=pilescale, tau=tau_t, rng=rng, seed=seed, stream_id=0
        )
        kick = BeadKickOp(force_evaluator)
        piston_kick = BZPBarostatKickOp(
            pressure=pressure, barostat=self.barostat
        )
        piston_kick.force_evaluator = force_evaluator
        affine = BZPCentroidCellOp(self.barostat)
        self.op_list = [
            (self.thermostat, 0.5),
            (self.barostat, 0.5),
            (piston_kick, 0.5),
            (kick, 0.5),
            *_free_ring_steps(kind, affine, affine),
            (piston_kick, 0.5),
            (kick, 0.5),
            (self.thermostat, 0.5),
            (self.barostat, 0.5),
        ]

    def check_state(self, state: Any) -> None:
        """Require a finite positive volume and three periodic axes for isotropic scaling."""
        pbc = state.pbc
        periodic = _array_module(pbc).asarray(pbc, dtype=bool)
        if periodic.shape != (3,) or not bool(periodic.all()):
            raise ValueError(
                "The isotropic BZP barostat requires periodic boundaries on all three axes"
            )
        if not _has_positive_volume(state.volume):
            raise ValueError("the isotropic BZP barostat requires a finite, positive volume")

    def check_context(self, context: Any) -> None:
        """Reconcile the constructor pressure with any stress target on the context.

        The constructor's ``pressure`` is what drives the piston while
        ``context.target_stress`` is otherwise ignored -- so an anisotropic or
        conflicting target was accepted and silently not applied.  Only one semantic is
        supported: no target at all, or a static isotropic target equal to
        ``pressure``.

        构造器的 ``pressure`` 才驱动活塞，``context.target_stress`` 原本被忽略——于是各向异性
        或互相冲突的目标会被接受却静默不生效。只支持一种语义：不设目标，或设一个与
        ``pressure`` 相等的静态各向同性目标。

        Args:
            context: Simulation context. / 模拟环境。

        Raises:
            ValueError: If the target is anisotropic, dynamic, or disagrees with the
                constructor pressure.
        """
        if not math.isfinite(self.pressure) or any(
            op.pressure != self.pressure for op, _ in self.op_list
            if isinstance(op, BZPBarostatKickOp)
        ):
            raise ValueError("the BZP piston pressure must agree with the ensemble pressure")
        target = getattr(context, "target_stress", None)
        if target is None:
            return

        from ...context import pressure_to_eVA3

        expected = pressure_to_eVA3(float(self.pressure), "GPa")

        # ``check_context`` may be handed either the declared ``TargetStress`` or an
        # already-resolved platform context; both have to work, otherwise the check
        # only fires on one of the two entry paths.
        # ``check_context`` 可能收到声明的 ``TargetStress``，也可能收到已解析的平台上下文；
        # 两者都必须能用，否则检查只在其中一条入口生效。
        if hasattr(target, "resolve"):
            static = getattr(target, "is_static", None)
            is_static = static() if callable(static) else static
            resolved = dict(target.resolve(step=0, time=0.0))
        else:
            is_static = getattr(context, "target_stress_is_static", True)
            resolved = dict(target)
        if is_static is False:
            raise ValueError(
                "the NPT ensemble takes a constant pressure from its constructor; a "
                "dynamic stress schedule is not supported"
            )

        # A resolved context with no stress target turns into an *empty* mapping, not
        # ``None``; treating that as "partial target" refused the perfectly legal case
        # of an ensemble whose pressure comes only from its constructor.
        # 没有应力目标的已解析上下文会变成**空映射**而不是 ``None``；把它当成"部分目标"
        # 会拒绝掉"压强只来自构造器"这个完全合法的情形。
        if not resolved:
            return

        names = sorted(str(name) for name in resolved)
        if names != ["x", "y", "z"]:
            raise ValueError(
                f"the NPT ensemble drives an isotropic pressure but the context "
                f"targets {names}; anisotropic control is not supported"
            )
        values = [float(resolved[name]) for name in names]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("the context pressure must be finite")
        if max(values) - min(values) > 1e-9 * max(abs(expected), 1.0):
            raise ValueError(
                f"the NPT ensemble drives one isotropic pressure but the context "
                f"targets {dict(zip(names, values))}; anisotropic control is not "
                "supported"
            )
        for name in names:
            value = float(resolved[name])
            if abs(value - expected) > 1e-9 * max(abs(expected), 1.0):
                raise ValueError(
                    f"the context asks for {name}={value:.6e} eV/A^3 but the ensemble "
                    f"pressure is {expected:.6e}; the two pressure inputs must agree "
                    "or the context target must be left unset"
                )

    def prepare_barostat(self, state: Any, context: Any) -> None:
        """Set the piston mass from the current state and reference temperature.
        按当前状态与参考温度设置活塞质量。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
        """
        self.check_preconditions(state, context)
        # Only the geometry is needed here; requiring the bead arrays made this
        # impossible on a driver that has not been stepped yet.
        # 这里只需要几何信息；要求 bead 数组存在会让未步进过的 driver 无法调用。
        extension = _extension_geometry(state)
        reference = extension.T_ref if extension.T_ref is not None else context.target_temp
        atoms = int(state.m.shape[0])
        self.barostat.mass = (
            3.0 * atoms * self.tau_p**2 * int(extension.P)
            * Constants.kB * reference * Constants.e_to_mv2
        )

    def _prepare_step(self, state: Any, context: Any) -> None:
        if self.barostat.mass is None:
            self.prepare_barostat(state, context)

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Return ``None`` because the Langevin baths exchange untracked heat."""
        return None

    def get_extended_enthalpy(self, state: Any, context: Any) -> float:
        """Instantaneous enthalpy ``H_R/P + ½Wv²/P + p_ext V − k_B T ln V`` in eV.
        瞬时扩展焓，单位 eV。

        The ring-polymer Hamiltonian and piston kinetic energy are divided by
        the bead count. Bath heat is excluded from this diagnostic.
        """
        self.check_preconditions(state, context)
        if self.barostat.mass is None:
            raise ValueError(
                "barostat mass is not set; call prepare_barostat(state, context) "
                "or take one step first"
            )
        extension = _extension(state)
        internal = self.get_ring_polymer_hamiltonian(state, context)
        P = int(extension.P)
        conversion = pressure_from_eVA3(1.0, "GPa")
        volume = float(state.volume)
        enthalpy = internal / P
        enthalpy += 0.5 * self.barostat.mass * self.barostat.velocity**2 * (
            Constants.mv2_to_e / P
        )
        enthalpy += self.pressure / conversion * volume
        enthalpy -= Constants.kB * context.target_temp * math.log(volume)
        return float(enthalpy)


class PIMDNVE(PIMDBase):
    """Microcanonical ring-polymer dynamics with physical forces.
    含物理力的微正则环聚合物动力学。

    Two physical half kicks enclose the free ring evolution. Exact propagation
    interleaves the two centroid half drifts with two exact internal half steps.
    Cayley propagation applies one full internal step between the centroid drifts.

    两个物理力半踢之间推进自由环。精确传播时，两个质心半步漂移各跟一个内部模精确半步。
    Cayley 传播时，在两个质心半步漂移之间对内部模施加一个整步 Cayley 变换。

    Attributes:
        force_evaluator: The bead force evaluator. / bead 力求值器。
        op_list: The operator sequence. / 算子序列。
    """

    def __init__(
        self, force_evaluator: BeadForceEvaluator, kind: str = "exact"
    ) -> None:
        """Build the NVE operator list.
        构建 NVE 算子序列。

        Args:
            force_evaluator: Evaluator whose property superset includes the
                potential energy, which the conserved quantity needs.
                / 属性超集包含势能的求值器，守恒量需要它。
            kind: Propagator family passed to :class:`ModePropagationOp`.
                / 传给 :class:`ModePropagationOp` 的传播子族。

        Raises:
            ValueError: If the evaluator cannot provide the potential energy.
        """
        super().__init__(force_evaluator)
        self.kind = kind
        kick = BeadKickOp(force_evaluator)
        self.op_list = [
            (kick, 0.5),
            *_free_ring_steps(kind, CentroidDriftOp(), CentroidDriftOp()),
            (kick, 0.5),
        ]

    # get_conserved_energy is inherited from PIMDBase.
