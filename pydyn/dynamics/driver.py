"""Molecular dynamics simulation driver.
分子动力学模拟驱动程序。

This module provides the main Simulation class for running MD simulations
with configurable ensembles, initializers, and observers.
"""

from typing import List, Optional, Any
import inspect
from numbers import Integral
from operator import index
import time

from .hooks import StepCandidate
from .._driver_checkpoint import SINGLE_GPU, CheckpointDriver
from ..forces._validation import validate_provider_neighbors
from ..forces.cache import normalize_fields
from ..forces.evaluator import ForceEvaluator
from ..forces.ownership import component_evaluators, distinct_evaluators
from ..forces.planning import operator_effects
from ..forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL

from ..observers import (
    CallbackObserver,
    due_observers,
    finalize_observers,
    initialize_observers,
    notify_observer,
)
from ..protocols import (
    EnsembleLike,
    InitializerLike,
    ObserverCallable,
    UpdaterLike,
)


class Simulation(CheckpointDriver):
    """Main simulation driver for molecular dynamics.
    分子动力学模拟的主驱动程序。

    Coordinates the simulation state, ensemble propagation, initialization,
    constraints, and observation throughout a trajectory.

    Attributes:
        state: Simulation state containing atomic positions, momenta, etc.
            / 包含原子位置、动量等的模拟状态。
        context: Simulation context with thermodynamic parameters.
            / 包含热力学参数的模拟环境。
        ensemble: Ensemble (NVE, NVT, NPT, etc.) for propagation.
            / 用于传播的系综（NVE、NVT、NPT 等）。
        dt: Timestep in picoseconds. / 时间步长（皮秒）。
        initializer: List of velocity/configuration initializers.
            / 速度/配置初始化程序的列表。
        observers: List of trajectory observers. / 轨迹观察者列表。
        time: Elapsed simulation time in picoseconds. / 已运行的模拟时间（皮秒）。
        step_count: Number of simulation steps completed.
            / 已完成的模拟步数。
    """

    def __init__(
        self,
        state: Any,
        context: Any,
        dt: float,
        initializer: List[InitializerLike],
        ensemble: EnsembleLike,
        observers: Optional[List[ObserverCallable]] = None,
        updaters: Optional[List[UpdaterLike]] = None,
        hooks: Optional[List[Any]] = None,
        *,
        trajectory_seed: Optional[int] = None,
        execution_scope: str = SINGLE_GPU,
        default_force_route: Optional[ForceEvaluator] = None,
    ) -> None:
        """Initialize a molecular dynamics simulation.
        初始化分子动力学模拟。

        Args:
            state: State object with atomic positions and momenta.
                / 包含原子位置和动量的状态对象。
            context: SimulationContext with target thermodynamic conditions.
                / 带有目标热力学条件的 SimulationContext。
            dt: Timestep in picoseconds. / 时间步长（皮秒）。
            initializer: List of initializer objects. / 初始化程序对象列表。
            ensemble: Ensemble object for propagating dynamics.
                / 用于传播动力学的系综对象。
            observers: Optional list of observer objects to track trajectory.
                / 用于跟踪轨迹的观察者对象的可选列表。
            updaters: Optional state updates after propagation, before history
                commit. / 在传播之后、历史提交之前运行的可选状态更新器。
            hooks: Optional lifecycle/geometry hooks. Commit callbacks run
                after integration and before observers.
            trajectory_seed: Nonnegative integer for independent PIMD startup and
                PILE noise streams. Explicit component RNGs and seeds take precedence.
                / PIMD 初始化和 PILE 噪声的非负整数根种子，组件显式设置优先。
            execution_scope: Trajectory layout, currently only ``"single_gpu"``.
                / 轨迹执行范围，当前仅支持单 GPU。
            default_force_route: Evaluator instance for public result reads.
                / 公开读取结果时默认选择的求值器实例。
        """
        super().__init__(execution_scope=execution_scope)
        if trajectory_seed is not None:
            if isinstance(trajectory_seed, bool) or not isinstance(trajectory_seed, Integral):
                raise TypeError("trajectory_seed must be a nonnegative integer")
            trajectory_seed = int(trajectory_seed)
            if trajectory_seed < 0:
                raise ValueError("trajectory_seed must be a nonnegative integer")
        self._trajectory_seed = trajectory_seed
        self._trajectory_noise_pending = trajectory_seed is not None
        self.state = state
        self.ensemble = ensemble
        self.default_force_route = default_force_route
        self.context = context
        self.dt = dt
        self.initializer = initializer

        self.time: float = 0.0
        self.step_count: int = 0
        self.conditions: Any = None
        self.observers: List[ObserverCallable] = observers or []
        self.updaters: List[UpdaterLike] = list(updaters or [])
        self.hooks = list(hooks or [])
        if len({id(hook) for hook in self.hooks}) != len(self.hooks):
            raise ValueError("The same simulation hook cannot be registered twice")
        self._failed = False
        self._observing = False

        self._initialized: bool = False
        self._execution_plan = None
        self._prepared_run_depth = 0
        self._step_from_run = False

    @staticmethod
    def _checkpoint_adapter():
        from . import checkpoint
        return checkpoint

    def attach(self, callback: ObserverCallable, interval: int = 1) -> CallbackObserver:
        """Register ``callback(sim)`` after every N completed steps.

        Callbacks run in registration order, after updaters and sampling commit.
        They are not called at step zero. Intervals use the total step count,
        including across multiple run() calls. Register before prepare(), or
        prepare again after changing callbacks. Existing observers remain valid.

        Returns the CallbackObserver registration, which can be removed from
        ``sim.observers`` before preparing again.
        """
        self._require_active()
        observer = CallbackObserver(callback, interval=interval)
        if self._initialized:
            try:
                initialize_observers((observer,), self._output_segments)
            except BaseException as error:
                self._mark_failed(error)
                raise
        self.observers.append(observer)
        return observer

    def _call_hooks(self, method, *args):
        plan = self._execution_plan
        bound = getattr(plan, 'hook_calls', None)
        if bound is not None and method in bound:
            for callback, checked in bound[method]:
                callback(*args)
                if checked:
                    plan.validate()
            return
        for hook in self.hooks:
            callback = getattr(hook, method, None)
            if callback is not None:
                callback(*args)
                if self._execution_plan is not None:
                    from ._execution import trusted_hook
                    if not trusted_hook(hook):
                        self._execution_plan.validate()

    def _check_commit_callbacks(self):
        """Reject obsolete callback signatures before startup or restoration writes."""
        for owners, name, arg in ((self.updaters, "update", "state"),
                                  (self.hooks, "after_step", "sim")):
            for owner in owners:
                callback = getattr(owner, name, None)
                if callback is None and name == "after_step":
                    continue
                expected = f"{type(owner).__name__}.{name}({arg}, candidate)"
                if not callable(callback):
                    raise TypeError(f"Expected {expected}")
                try:
                    signature = inspect.signature(callback)
                except (ValueError, TypeError):
                    continue  # A compiled callable may not expose a signature.
                try:
                    signature.bind(None, None)
                except TypeError as error:
                    raise TypeError(f"Use {expected} with StepCandidate") from error

    def _resolve_conditions(self, check_entry=None):
        """Resolve and check this clock's conditions before publishing them."""
        conditions = self.context.resolve(
            step=self.step_count,
            time=self.time,
        )
        validate = getattr(self.ensemble, "validate_resolved_targets", None)
        if validate is not None:
            validate(conditions)
        if check_entry is not None:
            check_entry(self.state, conditions)
        self.conditions = conditions
        self._conditions_clock = (self.step_count, self.time)
        return conditions

    def _mtk_operators(self):
        return [op for op, _ in getattr(self.ensemble, "op_list", ())
                if "mttk_barostat" in getattr(op, "required_extensions", ())]

    def _force_requests(self):
        """Use the same routes for neighbor preflight and property validation."""
        for updater in self.updaters:
            requests = getattr(updater, "force_requests", None)
            if callable(requests):
                yield from requests()
        operators = getattr(self.ensemble, "op_list", ())
        if not operators:
            evaluator = getattr(self.ensemble, "force_evaluator", None)
            if evaluator is not None:
                yield evaluator, getattr(self.ensemble, "required_properties", ())
            return
        for op, _ in operators:
            effects = operator_effects(op)
            properties = effects.required_properties
            evaluator = effects.force_evaluator
            if evaluator is None:
                evaluator = getattr(self.ensemble, "force_evaluator", None)
            if properties and evaluator is not None:
                yield evaluator, properties

    def _prepare_force_routes(self):
        """Resolve current model declarations before validating actual operator requests."""
        for evaluator in self.force_evaluators():
            prepare = getattr(evaluator, "_prepare_force_routes", None)
            if prepare is not None:
                prepare()
        for evaluator, properties in self._force_requests():
            # Check derived groups (including retained energy) before writes.
            # Initial validation of other properties follows extension setup.
            probe = getattr(evaluator, "_validate_result_properties", None)
            if probe is not None:
                probe(properties, groups_only=not self._initialized)

    def _validate_neighbor_bindings(self):
        """Check metadata before a thermostat or another operator can write."""
        requests = {}
        for evaluator, properties in self._force_requests():
            if properties:
                _, requested = requests.setdefault(id(evaluator), (evaluator, []))
                requested.extend(properties)
        for evaluator, properties in requests.values():
            validate_provider_neighbors(evaluator, tuple(dict.fromkeys(properties)), state=self.state)

    def _check_step_entry(self, state, conditions):
        plan = self._execution_plan
        if plan is not None:
            from ._execution import custom_conditions
            if custom_conditions(self.context):
                plan.validate()
            if plan.atomic_reference is not None and conditions.reference_target_temp != plan.atomic_reference:
                raise ValueError("Existing thermostat configuration mismatch (reference_target_temp)")
        stage = getattr(self.ensemble, "prepare_pressure_step", None)
        if stage is not None:
            stage(state, self.conditions, conditions, self._clear_execution_plan)
            # A changed load can replace the piston reference arrays. Keep an
            # explicit checked request even when that invalidates the plan.
            if self._execution_plan is None and plan is not None and plan.backend == "checked":
                from ._execution import ExecutionPlan
                self._execution_plan = ExecutionPlan(self, backend="checked")
        else:
            check = getattr(self.ensemble, "check_step_entry", None)
            if check is not None:
                check(state, conditions)

    def _validate_mtk_entry(self):
        operators = self._mtk_operators()
        if operators:
            from .ensembles.barostat import validate_mtk_cell
            validate_mtk_cell(self.state.box)
            piston = self.state.get_extension("mttk_barostat")
            if piston is not None:
                for op in operators:
                    check_layout = getattr(op, "check_piston_layout", None)
                    if check_layout is not None:
                        try:
                            check_layout(piston)
                        except ValueError:
                            # A changed prepared configuration requires a new plan.
                            # Check its signature without rebinding resident arrays.
                            if self._execution_plan is not None:
                                self._execution_plan.validate_structure()
                            raise

    def initialize(self) -> None:
        """Initialize state, extensions, hooks and observers once."""
        self._checkpoint_started = True
        self._require_active()
        if self._initialized:
            return

        self._prepare_force_routes()
        self._validate_neighbor_bindings()
        self._validate_mtk_entry()
        if self.hooks:
            try:
                inspect.signature(self.ensemble.step).bind(self.state, None, self.dt, hooks=self.hooks)
            except TypeError as error:
                raise TypeError("Ensemble does not support simulation hooks") from error
        validate_context = getattr(self.ensemble, "validate_context", None)
        if validate_context is not None:
            validate_context(self.context)

        check_entry = getattr(self.ensemble, "check_initial_entry", None)
        if check_entry is None:
            check_entry = getattr(self.ensemble, "check_step_entry", None)
        conditions = self._resolve_conditions(check_entry)
        self._call_hooks("validate", self)
        self._check_commit_callbacks()

        initializers = self.initializer
        # Check the original sequence before seeding wraps it in a generator.
        check_initializers = getattr(self.ensemble, "check_initializers", None)
        if check_initializers is not None:
            check_initializers(self.state, initializers)
        if self._trajectory_seed is not None:
            seeded_initializers = getattr(self.ensemble, "_trajectory_initializers", None)
            if seeded_initializers is not None:
                initializers = seeded_initializers(initializers, self._trajectory_seed)
        # Without initializers or extension setup, validation still precedes
        # any writes. A missing extension or force route can then be corrected.
        writes_started = False
        try:
            for init in initializers:
                writes_started = True
                init.initialize(self.state, conditions)

            for op, _ in self.ensemble.op_list:
                if hasattr(op, "extend_state"):
                    writes_started = True
                    op.extend_state(self.state, conditions)

            if hasattr(self.ensemble, "validate_state"):
                self.ensemble.validate_state(self.state)

            for evaluator, properties in self._force_requests():
                evaluator.validate_properties(properties)

            writes_started = True
            self._initialize_components(conditions)
        except BaseException as error:
            if writes_started:
                self._mark_failed(error)
            raise

    def _initialize_components(self, conditions):
        for constraint in conditions.constraints:
            constraint.apply(self.state, conditions)
        if conditions.constraints:
            reconcile = getattr(self.ensemble, "reconcile_after_constraints", None)
            if reconcile is not None:
                reconcile(self.state, conditions)

        self.invalidate_caches()
        for updater in self.updaters:
            try:
                updater.initialize(self.state, conditions)
            except BaseException:
                try:
                    self.invalidate_caches()
                except BaseException:
                    pass
                raise
            self.invalidate_caches()

        self._call_hooks("on_initialize", self)
        initialize_observers(self.observers)

        self._initialized = True

    def _clear_execution_plan(self):
        """Publish resident state and release owned execution resources."""
        previous = self._execution_plan
        if previous is not None and getattr(previous, "resident_state", None) is not None:
            native = getattr(previous, "resident_execution", None)
            if native is not None and not self._failed:
                try:
                    previous.validate()
                except RuntimeError:
                    # Changed structure can be cleared/reprepared, never replayed.
                    pass
                else:
                    try:
                        native.publish_boundary()
                    except BaseException as error:
                        self._mark_failed(error)
                        raise
            try:
                previous.resident_state.close()
            except BaseException as error:
                self._mark_failed(error)
                raise
        self._execution_plan = None

    def prepare(self, optimize=True, *, backend="auto"):
        """Prepare dispatch without advancing dynamics beyond initialization.

        ``checked`` calls the original operations in order without request
        lookahead or execution optimizations. ``auto`` prepares local dispatch
        and fusion. ``device`` also requests the supported resident backend.
        The report describes actual coverage.
        ``optimize=False`` clears the plan while retaining the current state.
        Structural edits require another prepare(); numerical arrays stay live.
        """
        self._require_active()
        if self._checkpoint_busy:
            raise RuntimeError("Cannot prepare during an active MD step")
        self._checkpoint_started = True
        if backend not in ("auto", "device", "checked"):
            raise ValueError("backend must be auto, device or checked")
        start = time.perf_counter()
        if optimize and self._initialized:
            self._prepare_force_routes()
            self._validate_neighbor_bindings()
        self._clear_execution_plan()
        if not optimize:
            return {
                "optimized": [],
                "fallbacks": [],
                "backend": "generic",
                "execution_scope": self.execution_scope,
                "captured": [],
                "operator_compilation": [],
                "execution_type": "fallback",
                "native_fragments": [],
                "python_boundaries": [],
                "readback_boundaries": [],
                "buffer_bytes": 0,
                "prepare_seconds": time.perf_counter() - start,
            }

        if (self._initialized and hasattr(self.ensemble, "prepare_pressure_step")
                and getattr(self.conditions, "target_stress_spec", None) is not self.context.target_stress):
            self.ensemble.validate_context(self.context)
            self._resolve_conditions(self._check_step_entry)
        self.initialize()
        from ._execution import ExecutionPlan

        plan = ExecutionPlan(self, backend=backend)
        self._execution_plan = plan
        has_native_loop = getattr(plan, "resident_execution", None) is not None
        if has_native_loop:
            native_fragments = [
                "op_list native integration", "shared neighbors", "NEP candidate CSR",
                plan.resident_execution.sampling_implementation, "commit",
            ]
            python_boundaries = ["public run/step", "observers and output events"]
            readback_boundaries = [
                "neighbor validity/rebuild/allocation", "NEP allocation status",
            ]
            if plan.resident_execution.binding.cv_size:
                readback_boundaries.extend(["dynamic sampling pair count", "sampling output and commit validation"])
        else:
            native_fragments = list(plan.captured)
            hybrid = getattr(plan, "hybrid_execution", None)
            python_boundaries = (["step lifecycle", *sorted({b.reason for b in hybrid.boundaries})]
                                 if hybrid is not None else ["per-step Python dispatch"])
            readback_boundaries = ["existing provider checks"]
        if self._mtk_operators():
            readback_boundaries.append("MTK cell determinant at public run/step entry")
        return {
            "optimized": list(plan.optimized),
            "fallbacks": list(plan.fallbacks),
            "backend": plan.backend,
            "execution_scope": self.execution_scope,
            "execution_type": getattr(plan, "execution_type", "fallback"),
            "native_fragments": native_fragments,
            "python_boundaries": python_boundaries,
            "readback_boundaries": readback_boundaries,
            "captured": list(plan.captured),
            "operator_compilation": list(getattr(plan, "operator_compilation", ())),
            "buffer_bytes": plan.buffer_bytes,
            "buffer_bytes_scope": (
                "Resident CuPy storage and captured CuPy pools only; excludes Torch "
                "graph pools, candidate buffers, NEP allocations and driver graph "
                "metadata. Use allocation traces for peak memory."
            ),
            "prepare_seconds": time.perf_counter() - start,
        }

    def _resident_executor(self):
        native = getattr(self._execution_plan, "resident_execution", None)
        if native is not None and native.pressure_changed:
            # The captured drive binds the previous pressure specification.
            # Return to ordinary step preflight before any propagation writes.
            self._clear_execution_plan()
            return None
        return native

    def step(self) -> None:
        """Advance one full timestep, then commit hooks before observation."""
        self._checkpoint_started = True
        # Only the run loop's own call shares its entry check.
        from_run = self._step_from_run
        self._step_from_run = False
        self._require_active()
        if self._checkpoint_busy:
            raise RuntimeError("Cannot start a step during an active MD step")
        if not self._initialized:
            self.initialize()
        elif not from_run:
            self._validate_neighbor_bindings()
            self._validate_mtk_entry()
        if self._execution_plan is not None and not self._prepared_run_depth:
            self._execution_plan.validate()
        native = self._resident_executor()
        if native is None:
            conditions = self._resolve_conditions(self._check_step_entry)
        self._checkpoint_busy = True
        try:
            if native is not None:
                native.run(1)
            else:
                self._step(conditions)
        except BaseException as error:
            self._mark_failed(error)
            raise
        finally:
            self._checkpoint_busy = False
        self._checkpoint_ready = True
        if not from_run:
            self._checkpoint_after_step()

    def _step(self, conditions) -> None:
        """Propagate, commit, publish the clock once, then observe."""
        self._call_hooks("before_step", self)
        if self._trajectory_noise_pending:
            bind_noise = getattr(self.ensemble, "_bind_trajectory_noise", None)
            if bind_noise is not None:
                bind_noise(self._trajectory_seed)
            self._trajectory_noise_pending = False
        dt = self.dt
        if self._execution_plan is not None:
            self._execution_plan.execute(self.state, conditions, dt)
        elif self.hooks:
            self.ensemble.step(self.state, conditions, dt, hooks=self.hooks)
        else:
            self.ensemble.step(self.state, conditions, dt)

        step, end_time = self.step_count + 1, self.time + dt
        if self.updaters or self.hooks:
            candidate = StepCandidate(step, end_time, conditions, self._conditions_clock)
            self._commit(candidate)
        self.step_count, self.time = step, end_time
        self._observe()

    def _commit(self, candidate):
        """Invalidate after each update, then commit history before publishing either clock."""
        for updater in self.updaters:
            try:
                changed = updater.update(self.state, candidate)
            except BaseException:
                try:
                    self.invalidate_caches()
                except BaseException:
                    pass  # Preserve the original updater error.
                raise
            self.invalidate_caches(changed)
            if self._execution_plan is not None:
                self._execution_plan.validate()
        self._call_hooks("after_step", self, candidate)

    def _observe(self, native=None):
        """Finish output and boundary checks before any requested publication."""
        self._observing = True
        try:
            if native is None:
                if self.hooks:
                    self._call_hooks("on_output", self)
            else:
                interval = native.binding.log_interval
                if interval is not None and self.step_count % interval == 0:
                    native.binding.write_logs()
            for observer in due_observers(self.observers, self.step_count):
                notify_observer(observer, self)
                if self._execution_plan is not None:
                    self._execution_plan.validate()
                # A callback can replace a view before the next step of this run.
                self._validate_neighbor_bindings()
                if native is not None:
                    native.publish_boundary()
        finally:
            self._observing = False

    def get_forces(self, *, route=None, component=None):
        """Return an independent snapshot of the current atomic forces (eV/Å).

        At an initialized boundary, select a dynamics evaluator by identity.
        A named component gives its unscaled contribution to a linear sum.
        / 在初始化后的边界按求值器实例取力。指定分量时返回未加权快照。
        """
        return self._read_result(FORCES, route, component)

    def get_potential_energy(self, *, route=None, component=None):
        """Return a scalar potential energy snapshot in eV. See get_forces().
        按 get_forces() 的规则返回势能标量快照（eV）。
        """
        return self._read_result(POTENTIAL_ENERGY, route, component)

    def get_virial(self, *, route=None, component=None):
        """Return the full (3, 3) virial snapshot in eV. See get_forces().
        按 get_forces() 的规则返回完整的 (3, 3) 维里张量快照（eV）。
        """
        return self._read_result(VIRIAL, route, component)

    def _read_result(self, prop, route, component):
        from ..forces._binding import snapshot_result
        from ._evaluator_routes import result_evaluator

        self._require_active()
        if not self._initialized or (self._checkpoint_busy and not self._observing):
            raise RuntimeError("Read results after initialization or at a completed MD step")
        if self._execution_plan is not None:
            self._execution_plan.validate()
        if route is None:
            route = self.default_force_route
        evaluator = result_evaluator(self.ensemble, prop, route)
        return snapshot_result(self, evaluator, prop, component)

    def force_evaluators(self):
        """All declared force routes owned by this simulation's components."""
        owners = (*(op for op, _ in getattr(self.ensemble, "op_list", ())),
                  self.ensemble, *self.hooks, *self.updaters)
        return distinct_evaluators(evaluator for owner in owners
                                   for evaluator in component_evaluators(owner))

    def invalidate_caches(self, fields=None):
        """Notify caches after external writes; None denotes unknown changes."""
        fields = normalize_fields(fields)
        if fields == frozenset():
            return
        callback = getattr(self.ensemble, "on_state_modified", None)
        if callable(callback):
            callback(fields)
        for evaluator in self.force_evaluators():
            invalidate = getattr(evaluator, "invalidate", None)
            if callable(invalidate):
                invalidate(fields, state=self.state, context=self.conditions)
        # A public full notification can also change optional Python outputs.
        # Internal step updates and resident publication only discard results.
        if fields is None and self._initialized and (not self._checkpoint_busy or self._observing):
            self._prepare_force_routes()

    def run(self, nsteps: int) -> None:
        """Run the simulation for a specified number of steps.
        运行模拟指定的步数。

        Args:
            nsteps: Number of timesteps to simulate. / 要模拟的时间步数。
        """
        self._require_active()
        if self._checkpoint_busy:
            raise RuntimeError("Cannot start a run during an active MD step")
        self._checkpoint_started = True
        nsteps = index(nsteps)
        if nsteps <= 0:
            self._run(nsteps)
            return
        # An observer can request an earlier publication. End the current
        # batch first, then resume only after the requested files are complete.
        stop = self.step_count + nsteps
        while self.step_count < stop:
            count = stop - self.step_count
            if self._checkpoint_interval is not None:
                count = min(count, self._checkpoint_interval - self.step_count % self._checkpoint_interval)
            self._run(count)
            self._checkpoint_after_step()

    def _run(self, nsteps):
        # The batch end was chosen with this cadence. A callback can change
        # it, including making the current boundary due for a save.
        save_interval = self._checkpoint_interval
        # A fresh positive-length run checks once, at initialization.
        if self._initialized and nsteps > 0:
            self._validate_neighbor_bindings()
        if self._initialized or nsteps <= 0:
            self._validate_mtk_entry()
        if self._execution_plan is not None:
            self._execution_plan.validate()
        begin_run = getattr(self.ensemble, "begin_run", None)
        end_run = getattr(self.ensemble, "end_run", None)
        if begin_run is not None:
            try:
                begin_run()
                if self._execution_plan is not None:
                    self._execution_plan.validate()
            except BaseException as error:
                self._mark_failed(error)
                raise
        self._prepared_run_depth += 1
        try:
            native = self._resident_executor() if nsteps > 0 else None
            if native is not None:
                self._checkpoint_busy = True
                try:
                    native.run(nsteps)
                    if nsteps > 0:
                        self._checkpoint_ready = True
                except BaseException as error:
                    self._mark_failed(error)
                    raise
                finally:
                    self._checkpoint_busy = False
            else:
                for _ in range(nsteps):
                    self._step_from_run = True
                    self.step()
                    if self._pending_checkpoints or self._checkpoint_interval != save_interval:
                        break
        except BaseException as error:
            if end_run is not None:
                try:
                    end_run()
                except BaseException:
                    self._mark_failed(error)
            raise
        else:
            if end_run is not None:
                try:
                    end_run()
                except BaseException as error:
                    self._mark_failed(error)
                    raise
        finally:
            self._step_from_run = False
            self._prepared_run_depth -= 1

    def finalize(self) -> None:
        """Finalize the simulation.
        最终确定模拟。

        Calls finalize() on all observers to perform cleanup and final output.
        / 调用所有观察者的 finalize()，以执行清理和最终输出。
        """
        try:
            for updater in self.updaters:
                finalize = getattr(updater, "finalize", None)
                if finalize is not None:
                    finalize()
            finalize_observers(self.observers, self._output_segments)
        except BaseException as error:
            self._mark_failed(error)
            try:
                self._call_hooks("on_finalize", self)
            except BaseException:
                pass  # Keep the first output failure.
            raise
        try:
            self._call_hooks("on_finalize", self)
        except BaseException as error:
            self._mark_failed(error)
            raise
