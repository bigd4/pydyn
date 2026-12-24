"""Instance-local, explicitly prepared operator execution (no state validity cache)."""
from contextlib import ExitStack
from inspect import getattr_static
from types import MethodType
from ..forces.planning import plan_signature
from .._state_fields import PERSISTENT_FIELDS
from .ensembles.base import (
    _CHECKED_OVERRIDE, _ORIGINAL_STEP, _apply_constraints, _operator_program,
)
from .hooks import _EMPTY_STEP_METHODS


def function(value):
    return getattr(value, '__func__', value)


def configuration(value):
    from .ensembles.barostat import BarostatConfig
    if type(value) is BarostatConfig:
        return (id(value), value.components, value.couple, value.component_taus,
                tuple((k, id(v)) for k, v in sorted(vars(value).items()) if callable(v)),
                tuple(id(function(getattr(value,k))) for k in ('rate_tensor','component_values','coupled_values')))
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(configuration(v) for v in value)
    return id(value)


def layout(value):
    if not hasattr(value, 'shape') or not hasattr(value, 'dtype'):
        return type(value)
    return (type(value), value.shape, str(value.dtype), getattr(value, 'strides', None),
            getattr(getattr(value, 'device', None), 'id', None))


def state_layout(state):
    fields = tuple((field.name, layout(field.read(state))) for field in PERSISTENT_FIELDS)
    extensions = tuple((k, type(v), tuple((name, layout(a)) for name, a in
                       sorted(vars(v).items()) if hasattr(a, 'shape')))
                       for k, v in sorted(getattr(state, '_extensions', {}).items()))
    return state.local.n_owned, state.n_global, fields, extensions


def ownership_key(obj):
    from ..forces.ownership import component_evaluators
    return (id(function(getattr(obj, 'force_evaluators', None))),
            tuple(evaluator_key(item) for item in component_evaluators(obj)))


def callback_key(obj):
    import inspect
    return (id(obj), tuple((name, id(inspect.getattr_static(obj, name, None))) for name in
            ('apply', 'update', '__call__', 'before_step', 'after_step', 'on_output', 'on_error', 'geometry_changed')),
            ownership_key(obj))


def observer_key(observer):
    from ..observers import CallbackObserver, scheduled_interval
    registration = None
    if type(observer) is CallbackObserver:
        registration = (callback_key(observer.callback),
                        id(function(observer.observe)), observer.interval)
    return callback_key(observer), scheduled_interval(observer), registration


def evaluator_key(evaluator):
    if evaluator is None:
        return None
    registry = getattr(evaluator, 'registry', None)
    routes = None if registry is None else (
        id(registry), id(registry.default_model),
        tuple((k, id(v), id(function(v.compute))) for k, v in sorted(registry._providers.items())),
        id(function(getattr(registry.default_model, 'compute', None))))
    from ..forces.evaluator import _EXECUTION_ORIGINALS
    from ._execution_adapters import provider_key
    provider_keys = (() if registry is None else tuple(provider_key(p) for p in
        (registry.default_model, *registry._providers.values()) if p is not None))
    return (id(evaluator), tuple(id(function(getattr(evaluator, name, None)))
                                for name in _EXECUTION_ORIGINALS), id(function(evaluator.compute)),
            id(function(getattr(evaluator, 'planned_requests', None))), routes,
            id(getattr(evaluator, 'bias', None)),
            evaluator_key(evaluator.base) if hasattr(evaluator, 'base') else None, provider_keys)


def trusted_evaluator(evaluator):
    if evaluator is None:
        return True
    import sys
    from ..forces.evaluator import ForceEvaluator, _EXECUTION_ORIGINALS
    from ._execution_adapters import evaluator_adapter, provider_adapter
    adapter = evaluator_adapter(evaluator)
    if adapter is not None:
        return adapter[0](evaluator)
    if type(evaluator) is not ForceEvaluator or any(
            function(getattr(evaluator, name)) is not original
            for name, original in _EXECUTION_ORIGINALS.items()):
        return False
    registry = evaluator.registry
    providers = [registry.default_model, *registry._providers.values()]
    classes = tuple(getattr(sys.modules.get('pydyn.forces.'+m), name, None) for m, name in
                    [('nep_force','NEPForceModel'),('emt_force','EMTForceModel')])
    return all(p is None or (type(p) in classes and 'compute' not in vars(p))
               or (provider_adapter(p) is not None and provider_adapter(p)[0](p))
               for p in providers)


def signature(sim):
    from ..constraints import RemoveCOMMomentum
    from .ensembles.nhc import _NATIVE_CHAIN_METHOD_NAMES, FOURTH_ORDER_COEFFS
    from .compiler.planner import configuration_key
    from ._execution_adapters import signature as adapters_signature
    ops = sim.ensemble.op_list
    return (adapters_signature(), id(sim.ensemble), id(function(sim.ensemble.step)), sim.dt, tuple(FOURTH_ORDER_COEFFS),
            id(function(sim.context.resolve)), id(function(getattr(sim.context,"get_temperature",None))),
            id(function(getattr(sim.context,"particle_dof",None))),
            plan_signature(ops), tuple((configuration_key(op), id(function(op.apply)), id(function(getattr(op, '_apply_forces', None))),
                evaluator_key(getattr(op, 'force_evaluator', None)), ownership_key(op),
                tuple(id(function(getattr(op,name,None))) for name in _NATIVE_CHAIN_METHOD_NAMES),
                tuple((k, configuration(getattr(op, k, None))) for k in
                      ('config', 't_tau', 'tchain', 'tloop', 'pchain', 'ploop', 'thermostat_descriptor')))
                for op, _ in ops),
            tuple(callback_key(h) for h in sim.hooks),
            tuple(callback_key(u) for u in sim.updaters),
            tuple(observer_key(o) for o in sim.observers),
            tuple((callback_key(c), id(getattr_static(c, 'removed_dof'))
                   if type(c) is RemoveCOMMomentum else None) for c in sim.context.constraints),
            state_layout(sim.state),
            evaluator_key(getattr(sim.ensemble, 'force_evaluator', None)), ownership_key(sim.ensemble))


def trusted_hook(hook):
    # Public/custom hooks are barriers even when they inherit a built-in class.
    from ._execution_adapters import hook_is_trusted
    return hook_is_trusted(hook)


def _bind_step_hooks(hooks, name, empty_method):
    """Omit only bound no-ops. The signature still covers every hook."""
    for hook in hooks:
        callback = getattr(hook, name, None)
        if (type(callback) is MethodType and callback.__self__ is hook
                and callback.__func__ is empty_method):
            continue
        if callable(callback):
            yield callback, not trusted_hook(hook)


def trusted_operator(op):
    from .ensembles import npt, nhc, base
    cls = type(op)
    if not base.original_effects(op):
        return False
    if cls in (nhc.MTTKNPTBarostatOp, nhc.NoseHooverChainThermostatOp):
        return all(function(getattr(op, name, None)) is original
                   for name, original in nhc._NATIVE_CHAIN_ORIGINALS[cls].items())
    if cls in npt._COMPILER_ORIGINALS:
        original = npt._COMPILER_ORIGINALS[cls][0]
        if cls is npt.MomentumOp and function(op._apply_forces) is not npt._COMPILER_MOMENTUM_FORCES:
            return False
    elif cls is base.PositionOp:
        original = base._POINTWISE_ORIGINALS[0]
    elif cls is base.MomentumOp:
        original = base._POINTWISE_ORIGINALS[1]
        if function(op._apply_forces) is not base._POINTWISE_ORIGINALS[2]:
            return False
    else:
        return False
    return function(op.apply) is original


def compile_executor(nodes, validate):
    """Bind a bounded straight-line call sequence; user text never enters code.

    Nested with statements preserve request lifetime/unwinding. Empty requests
    need no context manager. Opaque boundaries still invoke full validation.
    """
    if len(nodes) > 128 or sum(len(node[2]) for node in nodes) > 128:
        return None
    namespace = {'validate': validate, 'apply_constraints': _apply_constraints}
    lines = ['def execute(state, context, dt):']
    for index, (apply, scale, requests, geometry, callbacks, opaque) in enumerate(nodes):
        namespace[f'apply_{index}'] = apply
        namespace[f'scale_{index}'] = scale
        scopes = []
        for request_index, (evaluator, properties) in enumerate(requests.items()):
            name = f'request_{index}_{request_index}'
            namespace[name] = evaluator.planned_requests
            namespace[name+'_properties'] = properties
            scopes.append(f'{name}(state, {name}_properties)')
        indent = '    '
        if scopes:
            lines.append(indent + 'with ' + ', '.join(scopes) + ':')
            indent += '    '
        lines.append(indent + f'apply_{index}(state, context, dt * scale_{index})')
        if opaque:
            lines.append('    validate()')
        namespace[f'geometry_{index}'] = geometry
        for callback_index, callback in enumerate(callbacks):
            name = f'callback_{index}_{callback_index}'
            namespace[name] = callback
            lines.append(f'    {name}(state, context, geometry_{index})')
            if not trusted_hook(getattr(callback, '__self__', None)):
                lines.append('    validate()')
    lines.append('    apply_constraints(state, context, validate)')
    source = '\n'.join(lines) + '\n'
    exec(compile(source, '<pydyn prepared execution>', 'exec'), namespace)
    return namespace['execute']


class ExecutionPlan:
    atomic_reference = None

    def __init__(self, sim, *, backend="auto", pressure_changed=False):
        self.resident_state = None
        self.resident_execution = None
        checked = backend == "checked"
        self.execution_type = "checked" if checked else "fallback"
        self.backend = "checked" if checked else "auto"
        self.captured = []
        self.buffer_bytes = 0
        self.device_executors = []
        self.sim = sim
        self.generic = getattr_static(sim.ensemble, "step", None) is not _ORIGINAL_STEP
        if not self.generic:
            self.program = _operator_program(sim.ensemble.op_list, lookahead=not checked)
            if backend == "device":
                from ._atomic_nodes import thermal_inputs
                self.thermal = thermal_inputs(sim, self.program)
        if pressure_changed:
            # Rebinding external work changes the physical reference cell. Reject
            # known thermal conflicts first, then freeze the updated piston layout.
            sim.ensemble.validate_context(sim.context)
            sim._resolve_conditions(sim._check_step_entry)
        self.expected = signature(sim)
        self.nodes = []
        self.hook_calls = {
            name: tuple(_bind_step_hooks(sim.hooks, name, empty_method))
            for name, empty_method in _EMPTY_STEP_METHODS.items()
        }
        self.optimized = []
        self.fallbacks = []
        self.operator_compilation = []
        self.compiler_regions = {}
        if self.generic:
            self.fallbacks.append('Custom ensemble.step: original execution retained')
            if checked:
                self.operator_compilation.append({
                    "operator_indices": [], "operators": [type(sim.ensemble).__name__ + ".step"],
                    "kind": "boundary", "reason": "Custom whole-step implementation",
                })
            return
        from ._boundaries import operator_reductions
        self.reductions = tuple(operator_reductions(sim.ensemble, sim.context, program=self.program))
        if backend == "device":
            if self.thermal.fallback:
                self.fallbacks.append(self.thermal.fallback)
                self.block_legacy_device = True
            else:
                from .compiler.npt import prepare
                if prepare(self, sim):
                    return
                from ._hybrid_execution import prepare as prepare_hybrid
                if prepare_hybrid(self, sim):
                    self.atomic_reference = self.thermal.reference
                    return

        if checked:
            self.operator_compilation = [
                {"operator_indices": [item.source_index], "operators": [type(item.operator).__name__],
                 "kind": "boundary", "reason": "Checked operator.apply",
                 "coefficient": item.scale, "required_properties": item.effects.required_properties}
                for item in self.program
            ]
            self._bind_nodes()
            return

        from ._npt_fusion import compile_fragment
        fused = (None if getattr(self, "block_legacy_device", False) else
                 compile_fragment(sim))
        self.native_executor = getattr(fused, "native_executor", None)
        native_nodes = getattr(fused, "native_nodes", {})
        self.chain_executors = tuple(node.chain_executor for node in native_nodes.values() if hasattr(node,"chain_executor"))
        if self.chain_executors:
            self.optimized.append("Native complete NPT thermostat/barostat chain loops")
        if native_nodes:
            self.optimized.append("Native CUDA NPT affine executor (momentum/position, box, momentum)")
        elif fused is not None:
            self.fallbacks.append("Native NPT extension unavailable or fragment unsupported: CuPy fusion retained")
        from .compiler.planner import compile_regions
        self.compiler_regions, self.operator_compilation = compile_regions(sim, self.program, self.reductions)
        self._bind_nodes(fused)
        compiled = compile_executor(self.nodes, self.validate)
        if compiled is not None:
            self.execute = compiled
            self.optimized.append('Generated fixed operator call sequence')
        else:
            self.fallbacks.append('Large operator/request sequence: interpreted dispatch retained')
        self.optimized.insert(0, 'Prepared force requests and operator dispatch')
        if fused is None:
            self.fallbacks.append('NPT fusion unavailable for this sequence/configuration/hooks/storage')

    def _bind_nodes(self, fused=None):
        native_nodes = getattr(fused, "native_nodes", {})
        index = 0
        while index < len(self.program):
            item = self.program[index]
            op = item.operator
            count = 1
            apply = native_nodes.get(index, op.apply)
            if fused is not None and index == fused.first_index:
                apply = fused
                count = 2
                self.optimized.append('NPT momentum half-step + position full-step')
            elif index in self.compiler_regions:
                apply, count, _ = self.compiler_regions[index]
                self.optimized.append(f'IR-generated CUDA region: operators {index}..{index + count - 1}')
            geometry = item.geometry
            if count > 1:
                # Required notifications already end a region at the write.
                geometry = geometry.union(*(op.geometry for op in self.program[index + 1:index + count]))
            callbacks = tuple(getattr(h, 'geometry_changed') for h in self.sim.hooks
                              if geometry and callable(getattr(h, 'geometry_changed', None)))
            lowered = index in self.compiler_regions
            unknown = not lowered and not trusted_operator(op)
            opaque = unknown or (not lowered and not trusted_evaluator(item.effects.force_evaluator))
            self.nodes.append((apply, item.scale, item.requests, geometry, callbacks, opaque))
            if unknown:
                self.fallbacks.append(type(op).__name__ + ': opaque Python operator')
            index += count

    def validate_structure(self):
        if signature(self.sim) != self.expected:
            raise RuntimeError('Prepared simulation structure/layout changed; call prepare() again')

    def validate(self):
        self.validate_structure()
        if self.resident_state is not None:
            if self.sim.state is not self.resident_state.state:
                raise RuntimeError("Prepared state object changed; call prepare() again")
            self.resident_state.rebind()
        if self.resident_execution is not None:
            self.resident_execution.validate()
        if getattr(self, "hybrid_execution", None) is not None:
            self.hybrid_execution.validate()

    def execute(self, state, context, dt):
        if self.generic:
            ensemble = self.sim.ensemble
            token = _CHECKED_OVERRIDE.set(ensemble) if self.backend == "checked" else None
            try:
                if self.sim.hooks:
                    ensemble.step(state, context, dt, hooks=self.sim.hooks)
                else:
                    ensemble.step(state, context, dt)
            finally:
                if token is not None:
                    _CHECKED_OVERRIDE.reset(token)
            self.validate()
            return
        for apply, scale, requests, geometry, callbacks, opaque in self.nodes:
            if requests:
                with ExitStack() as scopes:
                    for evaluator, properties in requests.items():
                        scopes.enter_context(evaluator.planned_requests(state, properties))
                    apply(state, context, dt * scale)
            else:
                apply(state, context, dt * scale)
            if opaque:
                self.validate()
            for callback in callbacks:
                callback(state, context, geometry)
                if not trusted_hook(getattr(callback, '__self__', None)):
                    self.validate()
        _apply_constraints(state, context, self.validate)


def custom_conditions(context):
    from ..context import SimulationContext, TargetStress
    from ..schedules import Constant, LinearRamp
    if type(context) is not SimulationContext or 'resolve' in vars(context):
        return True
    target = context.target_stress
    if target is None:
        return False
    if type(target) is not TargetStress or 'resolve' in vars(target):
        return True
    return any(type(s.source) not in (Constant, LinearRamp) for s in target._schedules.values())
