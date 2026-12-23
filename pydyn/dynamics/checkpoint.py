"""Checkpoint adapter for a configured molecular dynamics trajectory."""
from copy import copy
from dataclasses import replace
import math
from types import MappingProxyType

from .._driver_checkpoint import config_value, require_match, typename
from ..checkpoint import _components, collect_component_state, restore_component_state
from ..forces.ownership import component_evaluators


def component_config(component):
    from .compiler.operators import PointwiseOp
    from .ensembles import (
        BerendsenTemperatureOp, MomentumOp, MTTKNPH, MTTKNPT, NVTBerendsen,
        NVTNoseHoover, OptimizedVelocityVerlet, PositionOp, SpinLLG, SpinMTTKNPT,
        SpinNVTNoseHoover, TSPINDriftOp, TSPINKickOp, TSPINNVE, TSPINNVT,
        VelocityVerlet,
    )
    from .ensembles.barostat import BarostatConfig
    from .ensembles.nhc import (
        MTTKNPTBarostatOp, NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp,
    )
    from .ensembles.nph import _NPHBarostatOp
    from .ensembles.npt import BoxMomentumOp, BoxOp, MomentumOp as NPTMomentumOp
    from .ensembles.npt import PositionOp as NPTPositionOp
    from .pimd.ensembles import PIMDNVE, PIMDNVT
    from .pimd.mtk import (
        PIMDMTKNPH, PIMDMTKNPT, _MTKBeadKickOp, _MTKBoxMomentumOp,
        _MTKCentroidCellOp, _PIMDBarostatConfig,
    )
    from .pimd.operators import BeadKickOp, CentroidDriftOp, ModePropagationOp
    from .pimd.piston import PIMDMTKBarostatOp

    cls = type(component)
    if cls is PointwiseOp:
        # Compare the ordered mathematical operations, independent of the
        # device, generated code and transient compiled kernels.
        def describe(expr):
            if expr.kind == "constant":
                return expr.kind, float(expr.args[0]).hex()
            if expr.kind in ("field", "parameter"):
                return expr.kind, expr.args[0]
            return expr.kind, tuple(describe(child) for child in expr.args)

        return {"statements": [(store.target, describe(store.value))
                               for store in component.program.statements]}
    if cls in (MomentumOp, PositionOp, VelocityVerlet, OptimizedVelocityVerlet,
               NVTBerendsen, NVTNoseHoover, MTTKNPH, MTTKNPT, SpinLLG,
               SpinMTTKNPT, SpinNVTNoseHoover, TSPINDriftOp, TSPINKickOp,
               TSPINNVE, TSPINNVT, PIMDNVE, PIMDNVT, PIMDMTKNPH, PIMDMTKNPT,
               BeadKickOp, CentroidDriftOp):
        return {}
    if cls in (BerendsenTemperatureOp, NoseHooverChainThermostatOp,
               TSPINNoseHooverChainThermostatOp, ModePropagationOp):
        fields = ("kind",) if cls is ModePropagationOp else ("t_tau",)
        if cls in (NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp):
            fields += ("tchain", "tloop")
        return {field: config_value(getattr(component, field)) for field in fields}
    if cls in (BoxMomentumOp, BoxOp, NPTMomentumOp, NPTPositionOp, _MTKBeadKickOp,
               _MTKBoxMomentumOp, _MTKCentroidCellOp, MTTKNPTBarostatOp,
               _NPHBarostatOp, PIMDMTKBarostatOp):
        config = component.config
        if type(config) not in (BarostatConfig, _PIMDBarostatConfig):
            raise TypeError(f"{typename(config)} is not a supported checkpoint barostat")
        settings = {"components": list(config.components), "couple": config.couple,
                    "component_taus": list(config.component_taus)}
        if cls in (MTTKNPTBarostatOp, _NPHBarostatOp, PIMDMTKBarostatOp):
            settings.update(pchain=component.pchain, ploop=component.ploop)
        return settings
    config = getattr(component, "checkpoint_config", None)
    if callable(config):
        if (not callable(getattr(component, "state_dict", None))
                and getattr(component, "checkpoint_stateless", False) is not True):
            raise TypeError(f"{typename(component)} must declare checkpoint_stateless or export state")
        return config()
    raise TypeError(f"{typename(component)} needs checkpoint_config and a state export for restart")


def _routes(sim):
    records = []
    indices, evaluators = {}, []
    for descriptor, component in _components(sim):
        kind = descriptor["slots"][0][0]
        if kind == "extension":
            continue
        routes = []
        describe = getattr(component, "checkpoint_evaluators", None)
        actual = component_evaluators(component) if describe is None else tuple(describe())
        for evaluator in actual:
            if id(evaluator) not in indices:
                indices[id(evaluator)] = len(evaluators)
                evaluators.append(evaluator)
            routes.append(indices[id(evaluator)])
        records.append({**descriptor, "parameters": component_config(component),
                        "evaluators": routes})
    return records, evaluators


def configuration(sim):
    from ..forces.checkpoint import evaluator_graph

    # Restore compares identities before initialization. Resolve declarations
    # in the same order as startup without running initializers or force models.
    if not sim._initialized:
        sim._prepare_force_routes()
    records, evaluators = _routes(sim)
    return {"dt": float(sim.dt), "components": records,
            "models": evaluator_graph(evaluators, sim.hooks),
            "operator_times": [float(ts) for _, ts in sim.ensemble.op_list],
            "context": config_value(sim.context), "trajectory_seed": sim._trajectory_seed}


def _evaluator_state_methods(evaluator):
    save = getattr(evaluator, "state_dict", None)
    load = getattr(evaluator, "load_state_dict", None)
    if (save is not None or load is not None) and not (callable(save) and callable(load)):
        raise TypeError("Stateful evaluators need paired checkpoint methods")
    return save, load


def _resolved_targets(conditions, context):
    static_components = conditions.static_stress_components
    return {
        "target_temp": conditions.target_temp,
        "reference_target_temp": conditions.reference_target_temp,
        "target_stress": dict(conditions.target_stress),
        "target_stress_is_static": conditions.target_stress_is_static,
        "target_temp_is_static": conditions.target_temp_is_static,
        "static_stress_components": None if static_components is None else sorted(static_components),
        "current_stress_spec": conditions.target_stress_spec is context.target_stress,
    }


def _restore_conditions(sim, clock, targets):
    from ..context import ResolvedSimulationContext

    step, time = clock
    current = sim.context.resolve(step=step, time=time)
    live_targets = _resolved_targets(current, sim.context)
    if targets == live_targets:
        return current
    # The caller may have changed targets since the last completed step.
    # Reconstruct the stage still bound to the piston until the next step.
    if type(current) is not ResolvedSimulationContext or set(targets) != set(live_targets):
        raise ValueError("Unsupported MD resolved conditions in checkpoint")
    static_components = targets["static_stress_components"]
    stress = targets["target_stress"]
    flags = ("target_stress_is_static", "target_temp_is_static", "current_stress_spec")
    if (not isinstance(stress, dict)
            or any(type(value) not in (int, float) for value in stress.values())
            or any(type(targets[key]) is not bool for key in flags)
            or any(targets[key] is not None and type(targets[key]) not in (int, float)
                   for key in ("target_temp", "reference_target_temp"))
            or (static_components is not None and (
                not isinstance(static_components, list)
                or any(type(name) is not str or name not in stress for name in static_components)))):
        raise ValueError("Invalid MD resolved conditions in checkpoint")
    return replace(
        current, target_temp=targets["target_temp"],
        reference_target_temp=targets["reference_target_temp"],
        target_stress=MappingProxyType(stress.copy()),
        target_stress_is_static=targets["target_stress_is_static"],
        target_temp_is_static=targets["target_temp_is_static"],
        static_stress_components=None if static_components is None else frozenset(static_components),
        target_stress_spec=current.target_stress_spec if targets["current_stress_spec"] else None,
    )


def collect(sim):
    components = collect_component_state(sim)
    for descriptor in components["layout"]:
        if descriptor["slots"][0][0] == "extension" and not descriptor["stateful"]:
            raise TypeError(f"Missing checkpoint state export for {descriptor['type']}")
    evaluator_payloads = []
    for evaluator in _routes(sim)[1]:
        save, _ = _evaluator_state_methods(evaluator)
        payload = None if save is None else save(sim.state, sim.conditions)
        if save is not None and not isinstance(payload, dict):
            raise TypeError("Evaluator state_dict must return a dictionary")
        evaluator_payloads.append(payload)
    return {"time": sim.time, "conditions_clock": sim._conditions_clock,
            "resolved_targets": _resolved_targets(sim.conditions, sim.context),
            "components": components, "trajectory_noise_pending": sim._trajectory_noise_pending,
            "evaluators": evaluator_payloads}


def _align_md_components(saved, records, builtin_extensions):
    """Match built-in extension owners by all their slots, never by insertion order."""
    layout = [desc for desc, _ in records]

    # An owner with a hook/operator role is still ordered. Only the local
    # configured type can opt a pure extension into name-based matching.
    def slots(desc):
        return tuple(sorted(name for kind, name in desc["slots"] if kind == "extension"))

    named = {slots(desc): desc for desc, owner in records
             if type(owner) in builtin_extensions
             and all(kind == "extension" for kind, _ in desc["slots"])}
    matched = {}
    ordered = []
    for desc, payload in zip(saved["layout"], saved["payloads"]):
        key = slots(desc)
        if key not in named:
            ordered.append((desc, payload))
            continue
        if key in matched:
            raise ValueError("Duplicate MD checkpoint extension owner")
        expected = named[key]
        # Alias order is incidental, but the full set of roles, type and
        # state contract must agree before associating a payload with a slot.
        require_match({**desc, "slots": sorted(desc["slots"])},
                      {**expected, "slots": sorted(expected["slots"])}, "component layout")
        matched[key] = payload
    if matched.keys() != named.keys() or len(ordered) + len(matched) != len(layout):
        raise ValueError("Checkpoint mismatch at component layout or extension aliases")

    remaining = iter(ordered)
    aligned = [(desc, matched[slots(desc)]) if slots(desc) in matched else next(remaining)
               for desc in layout]
    require_match([desc for desc, _ in aligned], layout, "component layout")
    return {**saved, "layout": layout, "payloads": [payload for _, payload in aligned]}


def _stage_piston(op, state, conditions, payload):
    """Check the original inertia binding independently of the current bath."""
    import cupy as cp
    from .._validation import _validate_positive_real

    if not isinstance(payload, dict) or payload.get("chain_reference_temp") is None:
        raise ValueError("Checkpoint lacks the piston chain reference temperature")
    chain_temp = _validate_positive_real(
        payload["chain_reference_temp"], "piston chain reference temperature"
    )
    mass_temp = chain_temp
    if op.ring_piston:
        binding = payload.get("ring_inertia")
        if not isinstance(binding, tuple) or len(binding) != 3:
            raise ValueError("Missing PIMD piston inertia binding")
        mass_temp = _validate_positive_real(binding[2], "PIMD piston reference temperature")

    # The operator supplies layout, coupling, damping and mass convention.
    # It checks P and N against the staged ring/core, and an explicit ring
    # temperature takes precedence over the saved fallback when matching.
    template = op._piston_template(state, conditions, mass_temp=mass_temp, chain_temp=chain_temp)
    require_match(payload.get("ring_inertia"), template.ring_inertia, "piston.ring_inertia")
    for name in ("W", "R"):
        expected = cp.asnumpy(getattr(template, name))
        require_match(payload.get(name), expected, f"piston.{name}")
        if not (expected > 0).all():
            raise ValueError(f"Nonpositive piston inertia {name}")
    if not state.has_extension(template.descriptor):
        state.register_extension(template)


def _stage_layout(sim, core, saved, conditions):
    """Create private reader templates without touching the live State."""
    from ..state import (
        CanonicalSpinExtension, MTTKBarostatExtension, NHThermostatExtension,
        RingPolymerExtension, SpinExtension, TSPINNHThermostatExtension,
    )
    from .ensembles.nhc import (
        MTTKNPTBarostatOp, NoseHooverChainThermostatOp, TSPINNoseHooverChainThermostatOp,
    )
    from .ensembles.nph import _NPHBarostatOp
    from .pimd.initializer import RingPolymerInitializer
    from .pimd.piston import PIMDMTKBarostatOp

    stage = copy(sim)
    stage.state = copy(sim.state)
    stage.state._extensions = sim.state._extensions.copy()
    stage.state._bind_core(**core)
    extensions = {slot: payload
                  for descriptor, payload in zip(saved["layout"], saved["payloads"])
                  for kind, slot in descriptor["slots"] if kind == "extension"}

    def install_template(original, template):
        for name, ext in stage.state.iter_extensions():
            if ext is original:
                stage.state.register_extension(template, name=name)

    ring = stage.state.get_extension("ring_polymer")
    if type(ring) is RingPolymerExtension and "ring_polymer" in extensions:
        template = copy(ring)
        # Restore skips sampling. Validate the caller's ring first, so an
        # initializer cannot override its explicit reference on the staged copy.
        template.load_state_dict(extensions["ring_polymer"], stage.state, conditions)
        for initializer in sim.initializer:
            if type(initializer) is RingPolymerInitializer and initializer.target_temp is not None:
                require_match(template.T_ref, float(initializer.target_temp),
                              "ring_polymer.T_ref (initializer)")
        install_template(ring, template)

    extension_ops = {
        MTTKNPTBarostatOp: MTTKBarostatExtension,
        _NPHBarostatOp: MTTKBarostatExtension,
        PIMDMTKBarostatOp: MTTKBarostatExtension,
        NoseHooverChainThermostatOp: NHThermostatExtension,
        TSPINNoseHooverChainThermostatOp: TSPINNHThermostatExtension,
    }
    creators = {id(op): op for op, _ in sim.ensemble.op_list if type(op) in extension_ops}.values()
    if sim._initialized:
        # Publication checks run on the writer. Exercise fresh-reader setup
        # on its private copy, retaining caller-supplied slots and aliases.
        generated = {extension_ops[type(op)] for op in creators}
        for desc, ext in _components(stage):
            if type(ext) in generated and desc["slots"] == [["extension", ext.descriptor]]:
                stage.state.remove_extension(ext.descriptor)
    for op in creators:
        if extension_ops[type(op)] is MTTKBarostatExtension:
            name = MTTKBarostatExtension.descriptor
            existing = stage.state.get_extension(name)
            if existing is None or type(existing) is MTTKBarostatExtension:
                _stage_piston(op, stage.state, conditions, extensions.get(name))
        # A bound piston must follow the adoption checks, including at zero
        # live temperature. The aligned payload below restores its history.
        op.extend_state(stage.state, conditions)

    records = _components(stage)
    staged_extensions = (CanonicalSpinExtension, SpinExtension, MTTKBarostatExtension,
                         NHThermostatExtension, TSPINNHThermostatExtension)
    saved = _align_md_components(saved, records, (*staged_extensions, RingPolymerExtension))
    for (descriptor, ext), payload in zip(records, saved["payloads"]):
        if descriptor["slots"][0][0] == "extension" and type(ext) in staged_extensions:
            template = copy(ext)
            template.load_state_dict(payload, stage.state, conditions)
            install_template(ext, template)
    stage.ensemble.validate_state(stage.state)
    stage._validate_mtk_entry()
    check_entry = getattr(stage.ensemble, "check_step_entry", None)
    if check_entry is not None:
        check_entry(stage.state, conditions)
    new_extensions = {name: ext for name, ext in stage.state.iter_extensions()
                      if not sim.state.has_extension(name)}
    return new_extensions, saved


def validate_progress(sim, step, core, progress):
    """Validate the saved piston against the applied load, without rebinding it."""
    time = progress["time"]
    if type(time) not in (float, int) or not math.isfinite(time) or time < 0:
        raise ValueError("Invalid MD checkpoint time")
    saved = progress["components"]
    if saved["schema"] != "pydyn-components-v1":
        raise ValueError("Unsupported MD component checkpoint schema")
    if saved["clock"] != {"step": step, "dt": sim.dt, "time": time}:
        raise ValueError("Checkpoint MD/component clock mismatch")
    if (not isinstance(saved["layout"], list) or not isinstance(saved["payloads"], list)
            or len(saved["layout"]) != len(saved["payloads"])
            or type(progress["trajectory_noise_pending"]) is not bool):
        raise ValueError("Invalid MD checkpoint progress")
    for descriptor, payload in zip(saved["layout"], saved["payloads"]):
        if (descriptor["stateful"] and not isinstance(payload, dict)) or (
                not descriptor["stateful"] and payload is not None):
            raise ValueError("Invalid MD component checkpoint payload")
    clock = progress["conditions_clock"]
    if type(clock) is not tuple or len(clock) != 2:
        raise ValueError("Invalid MD thermodynamic conditions clock")
    conditions_step, conditions_time = clock
    if (type(conditions_step) is not int
            or conditions_step not in (step, max(0, step - 1))
            or type(conditions_time) not in (int, float)
            or not 0 <= conditions_time <= time
            or (conditions_step == step and conditions_time != time)):
        raise ValueError("Invalid MD thermodynamic conditions clock")
    conditions = _restore_conditions(sim, clock, progress["resolved_targets"])
    validate = getattr(sim.ensemble, "validate_resolved_targets", None)
    if validate is not None:
        validate(conditions)
    new_extensions, aligned = _stage_layout(sim, core, saved, conditions)

    evaluator_payloads = progress["evaluators"]
    evaluators = _routes(sim)[1]
    if not isinstance(evaluator_payloads, list) or len(evaluator_payloads) != len(evaluators):
        raise ValueError("Invalid MD evaluator checkpoint layout")
    loads = [_evaluator_state_methods(evaluator)[1] for evaluator in evaluators]
    for load, payload in zip(loads, evaluator_payloads):
        if (load is None and payload is not None) or (load is not None and not isinstance(payload, dict)):
            raise ValueError("Invalid MD evaluator checkpoint payload")

    return conditions, new_extensions, aligned, list(zip(loads, evaluator_payloads))


def restore(sim, step, core, progress, model_states=()):
    """Restore a validated boundary without replaying startup or changing load."""
    conditions, new_extensions, saved, evaluators = validate_progress(sim, step, core, progress)
    sim._check_commit_callbacks()
    try:
        sim.state._bind_core(**core)
        for name, ext in new_extensions.items():
            sim.state.register_extension(ext, name=name)
        sim.step_count, sim.time = step, progress["time"]
        sim._trajectory_noise_pending = progress["trajectory_noise_pending"]
        sim.conditions = conditions
        sim._conditions_clock = progress["conditions_clock"]
        sim._call_hooks("validate", sim)
        restore_component_state(sim, saved, model_states=model_states)
        sim.ensemble.validate_state(sim.state)
        sim._validate_mtk_entry()
        check_entry = getattr(sim.ensemble, "check_step_entry", None)
        if check_entry is not None:
            check_entry(sim.state, sim.conditions)
        for load, payload in evaluators:
            if load is not None:
                load(payload, sim.state, sim.conditions)
        sim._call_hooks("on_initialize", sim)
        sim._initialized = True
    except BaseException as error:
        sim._mark_failed(error)
        raise
