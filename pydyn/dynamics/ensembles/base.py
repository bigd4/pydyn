"""Base classes for molecular dynamics integration schemes.
分子动力学积分方案的基础类。
"""
from collections.abc import Mapping
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional, Any

from ...forces.planning import OperatorEffects, compile_force_plan, operator_effects, plan_signature
from ..._state_fields import effect_ids, effect_names
from ...constants import Constants
from ...forces.properties import FORCES


_HOOK_GEOMETRY = frozenset(("r", "box"))
_NO_REQUESTS = MappingProxyType({})
# An opaque step (including PIMD) may explicitly delegate to Ensemble.step.
# Scope the policy to that invocation, leaving its arguments untouched.
_CHECKED_OVERRIDE = ContextVar("pydyn_checked_override", default=None)


def geometry_changes(modifies):
    """Translate operator writes to the position/cell names used by hooks."""
    names = effect_names(modifies)
    if names is None:
        return _HOOK_GEOMETRY
    return _HOOK_GEOMETRY.intersection(names)


@dataclass(frozen=True, slots=True, eq=False)
class _Operation:
    """One occurrence. The operator consumes its own request during apply()."""

    source_index: int
    operator: object
    scale: float
    effects: OperatorEffects
    geometry: frozenset[str]
    requests: Mapping


def _operator_program(op_list, *, lookahead):
    """Bind the declared order and effects without resolving any live values."""
    source = tuple(op_list)
    effects = tuple(operator_effects(op) for op, _ in source)
    planned = compile_force_plan(source, effects=effects) if lookahead else None
    return tuple(
        _Operation(i, op, scale, effects[i], geometry_changes(effects[i].writes),
                   planned[i].requests if planned is not None else _NO_REQUESTS)
        for i, (op, scale) in enumerate(source)
    )


def _apply_constraints(state, context, validate=None):
    """The final operation uses this substep's resolved constraints."""
    for constraint in context.constraints:
        constraint.apply(state, context)
        if validate is not None:
            validate()


class Ensemble:
    """Base ensemble integrator combining multiple operators.
    组合多个操作符的基础系综积分器。

    Uses operator splitting to compose elementary operators (position
    updates, force/momentum updates, thermostat/barostat operations)
    into a complete integration scheme.
    / 使用算子分裂将基本算子（位置更新、力/动量更新、
    恒温器/恒压器操作）组成完整的积分方案。
    """
    @staticmethod
    def _ordered_union(op_list, attribute):
        """Return a tuple of unique metadata entries in operator order."""
        entries = {}
        for op, _ in op_list:
            if attribute in ("reads", "modifies"):
                fields = effect_ids(getattr(op, attribute, None))
                if fields is None:
                    return None
            else:
                fields = getattr(op, attribute, ())
            entries.update(dict.fromkeys(fields))
        return tuple(entries)

    @property
    def required_properties(self):
        """Force properties required by this ensemble's operators."""
        return self._ordered_union(self.op_list, "required_properties")

    @property
    def required_extensions(self):
        """State extensions required by this ensemble's operators."""
        return self._ordered_union(self.op_list, "required_extensions")

    @property
    def reads(self):
        """Direct State inputs in first-use order, or None if any are unknown."""
        return self._ordered_union(self.op_list, "reads")

    @property
    def modifies(self):
        """Possible State writes in first-use order, or None if any are unknown."""
        return self._ordered_union(self.op_list, "modifies")

    def validate_state(self, state):
        """Validate that the state provides all required extensions."""
        missing = [
            name for name in self.required_extensions
            if not state.has_extension(name)
        ]
        if missing:
            missing_text = ", ".join(missing)
            raise ValueError(f"Missing required state extensions: {missing_text}")

    def step(self, state, context, dt, *, hooks=()):
        """Execute one integration step using operator splitting.
        使用算子分裂执行一个积分步。

        Args:
            state: Simulation state to update. / 要更新的模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep in picoseconds. / 时间步（皮秒）。
        """
        lookahead = _CHECKED_OVERRIDE.get() is not self
        signature = plan_signature(self.op_list)
        if (getattr(self, "_program_signature", None) != signature
                or self._program_lookahead != lookahead):
            self._program = _operator_program(self.op_list, lookahead=lookahead)
            self._program_signature = signature
            self._program_lookahead = lookahead
        for item in self._program:
            if item.requests:
                with ExitStack() as scopes:
                    for evaluator, requests in item.requests.items():
                        scopes.enter_context(evaluator.planned_requests(state, requests))
                    item.operator.apply(state, context, dt * item.scale)
            else:
                item.operator.apply(state, context, dt * item.scale)
            if hooks and item.geometry:
                for hook in hooks:
                    callback = getattr(hook, "geometry_changed", None)
                    if callback is not None:
                        callback(state, context, item.geometry)
        _apply_constraints(state, context)

    def get_conserved_energy(self, state: Any, context: Any) -> Optional[float]:
        """Compute conserved energy quantity for this ensemble (optional).
        计算此系综的守恒能量量（可选）。

        For ensemble-specific integrators like Nosé-Hoover that maintain
        a specific ensemble and conserve a modified Hamiltonian, this method
        should be implemented to return the conserved quantity.
        / 对于维持特定系综并守恒修改的哈密顿量的特定系综积分器
        （如 Nosé-Hoover），应实现此方法以返回守恒量。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。

        Returns:
            Conserved energy value, or None if not applicable.
            / 守恒能量值，或如果不适用则返回 None。
        """
        return None

    def get_pressure(self, state: Any, context: Any) -> Optional[float]:
        """Compute pressure for this ensemble (optional).
        计算此系综的压力（可选）。

        For ensemble-specific integrators that compute pressure (e.g., NPT),
        this method should be implemented to return the pressure.
        / 对于计算压力的特定系综积分器（例如 NPT），
        应实现此方法以返回压力。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。

        Returns:
            Pressure value in appropriate units, or None if not applicable.
            / 压力值（以适当的单位），或如果不适用则返回 None。
        """
        return None


class Operator:
    """Base class for elementary operations in integration schemes.
    积分方案中基本操作的基础类。

    Operators are the building blocks of integration schemes, each performing
    a single type of update (position, momentum, thermostat, barostat, etc.).
    / 算子是积分方案的构建块，每个都执行单一类型的更新
    （位置、动量、恒温器、恒压器等）。

    Declare direct State reads and writes with physical field IDs. Force
    inputs belong to the provider selected for each required property.
    None means unknown for either declaration. Use () for no effects.
    """
    planning_mode = "opaque"
    required_properties = ()
    required_extensions = ()
    reads = None
    modifies = None

    def apply(self, state, context, dt):
        """Apply operation to system state for timestep dt.
        在时间步dt内对系统状态应用操作。

        Args:
            state: Simulation state to modify. / 要修改的模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration. / 时间步长。

        Raises:
            NotImplementedError: If not overridden by subclass.
                / 如果未被子类重写，则引发 NotImplementedError。
        """
        raise NotImplementedError


class PositionOp(Operator):
    """Position update operator: r' = r + dt * v.
    位置更新算子：r' = r + dt * v。

    Updates atomic positions based on current momenta using
    velocity Verlet integration.
    / 使用速度 Verlet 积分根据当前动量更新原子位置。
    """
    planning_mode = "read_then_write"
    reads = ("atom.position", "atom.momentum", "atom.mass")
    modifies = ("atom.position",)

    def apply(self, state, context, dt):
        """Update positions by dt.
        按 dt 更新位置。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration. / 时间步长。
        """
        from . import _cupy_kernels as kernels

        atoms = state.local
        if kernels.is_cupy_fp64(atoms.r, atoms.p, atoms.m):
            kernels.position_update_fp64(atoms.p, atoms.m[:, None], dt, atoms.r)
        else:
            atoms.r += dt * atoms.p / atoms.m[:, None]


class MomentumOp(Operator):
    """Momentum update operator from forces: p' = p + dt * F.
    来自力的动量更新算子：p' = p + dt * F。

    Computes forces and updates atomic momenta using a ForceEvaluator.
    / 使用 ForceEvaluator 计算力并更新原子动量。
    """
    planning_mode = "read_then_write"
    required_properties = (FORCES,)
    reads = ("atom.momentum",)
    modifies = ("atom.momentum",)

    def __init__(self, force_evaluator):
        """Initialize with a force evaluator.
        使用力评估器初始化。

        Args:
            force_evaluator: ForceEvaluator instance.
                / ForceEvaluator 实例。
        """
        self.force_evaluator = force_evaluator

    def apply(self, state, context, dt):
        """Compute forces and update momenta by dt.
        计算力并按 dt 更新动量。

        Args:
            state: Simulation state. / 模拟状态。
            context: Simulation context. / 模拟环境。
            dt: Timestep duration. / 时间步长。
        """
        results = self.force_evaluator.compute(state, context, properties=[FORCES])
        self._apply_forces(state, context, dt, results[FORCES])

    def _apply_forces(self, state, context, dt, forces):
        """Consume an already evaluated packet; fallback must not evaluate twice."""
        from . import _cupy_kernels as kernels

        if kernels.is_cupy_fp64(state.local.p, forces):
            kernels.momentum_update_fp64(forces, dt * Constants.e_to_mv2, state.local.p)
        else:
            state.local.p += dt * forces * Constants.e_to_mv2

# Snapshot the original, immutable declarations alongside the implementation.
# Only the exact built-ins listed by their defining modules are eligible.
_ORIGINAL_STEP = Ensemble.step
_CONTRACT = ("apply", "reads", "modifies", "required_properties", "required_extensions", "planning_mode")
_ORIGINAL_OPERATORS = {}


def _compiler_originals(*classes):
    originals = {cls: tuple(getattr(cls, name) for name in _CONTRACT) for cls in classes}
    _ORIGINAL_OPERATORS.update(originals)
    return originals


def original_effects(op):
    """Reject inherited, instance-specific and replaced built-in contracts."""
    cls = type(op)
    original = _ORIGINAL_OPERATORS.get(cls)
    return original is not None and all(
        name not in vars(op) and getattr(cls, name, None) is expected
        for name, expected in zip(_CONTRACT, original)
    )


_compiler_originals(PositionOp, MomentumOp)
_POINTWISE_ORIGINALS = (PositionOp.apply, MomentumOp.apply, MomentumOp._apply_forces)
