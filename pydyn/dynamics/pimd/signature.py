"""Extract a run signature from a live driver.
从运行中的 driver 提取运行签名。

The checkpoint module cannot see a driver, so an earlier version asked the caller to
hand-write the signature -- and the review was right that this leaves the strict entry
depending on the caller remembering every field. The signature extracts the live
driver configuration. An optional artifact fingerprint is supplied by the caller.

检查点模块看不到 driver，因此早先的版本要求调用方手写签名——审阅指出这会让严格入口依赖调用方
是否记得每一项。签名从 driver 提取当前配置，可选的模型指纹由调用方提供。

Example / 示例::

    from pydyn.dynamics import build_signature

    signature = build_signature(simulation)
    payload = capture_checkpoint(..., signature=signature)
    restore_simulation_checkpoint(..., signature=build_signature(resume_driver))
"""

import hashlib
import inspect
import json
import math
import struct
from collections import OrderedDict
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from ...constants import Constants
from ...schedules import Constant, as_schedule

#: This implementation is RPMD only; the coupling mode is not a free parameter yet.
#: 本实现只有 RPMD，耦合模式不是可选参数。
_COUPLING = "rpmd"
_IDENTITY_SCHEMA = "pimd-config-v1"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _propagator_kind(ensemble):
    """The kind of the propagation operator in the ensemble's operator list."""
    from .operators import ModePropagationOp

    # ``op_list`` holds ``(operator, coefficient)`` pairs, not bare operators.
    # ``op_list`` 里是 ``(算子, 系数)`` 对，不是裸算子。
    for entry in getattr(ensemble, "op_list", ()):
        operator = entry[0] if isinstance(entry, (tuple, list)) else entry
        if type(operator) is ModePropagationOp:
            return str(operator.kind)
    raise ValueError(
        "the ensemble has no operator exposing a propagator 'kind'; the signature "
        "cannot be built"
    )


def _extension(state):
    getter = getattr(state, "get_extension", None)
    _require(callable(getter), "the state has no get_extension(); cannot read the beads")
    from ...state import RingPolymerExtension

    extension = getter(RingPolymerExtension.descriptor, required=False)
    _require(
        extension is not None,
        "the state carries no ring-polymer extension; this is not a path-integral run",
    )
    return extension


def _checkpoint_temperature(context, extension):
    """Resolve the supported static temperature through the schedule interface."""
    target = getattr(context, "target_temp", extension.T_ref)
    try:
        schedule = as_schedule(target)
    except TypeError as error:
        raise ValueError("a PIMD checkpoint requires a constant temperature") from error
    _require(type(schedule) is Constant,
             "PIMD checkpoints require a constant temperature; dynamic schedules are unsupported")
    return float(schedule.value_at(step=0, time=0.0))


def _piston_mass(ensemble, state, extension, temperature):
    """Read or derive the BZP mass without preparing the live piston."""
    mass = ensemble.barostat.mass
    if mass is None:
        reference = extension.T_ref if extension.T_ref is not None else temperature
        # Same arithmetic as PIMDNPT.prepare_barostat.
        mass = (3.0 * int(state.m.shape[0]) * ensemble.tau_p**2 * int(extension.P)
                * Constants.kB * reference * Constants.e_to_mv2)
    _require(math.isfinite(float(mass)) and float(mass) > 0,
             "the piston mass must be finite and positive")
    return float(mass)


# Historical inspection import. Only the legacy reader compares these labels.
from ._legacy_provenance import _routes_of


def _value_digest(value):
    """A domain-separated SHA-256 tree. Array bytes are hashed in logical C order."""
    def record(tag, *fields):
        digest = hashlib.sha256(tag + b"\0")
        for field in fields:
            digest.update(struct.pack(">Q", len(field)))
            digest.update(field)
        return digest.digest()

    def array_record(tag, array, dtype=None):
        if array.dtype.kind not in "biufc" or array.dtype.metadata:
            raise TypeError(f"unsupported checkpoint parameter dtype {array.dtype}")
        if array.dtype.kind in "fc" and not np.isfinite(array).all():
            raise ValueError("checkpoint parameter arrays must be finite")
        data = memoryview(np.ascontiguousarray(array)).cast("B") if array.size else b""
        shape = np.asarray(array.shape, dtype=">u8").tobytes()
        return record(tag, (dtype or array.dtype.str).encode(), shape, data)

    if type(value) is np.ndarray:
        return array_record(b"numpy-array", value)
    if isinstance(value, np.generic):
        return array_record(b"numpy-scalar", np.asarray(value))
    module = type(value).__module__.split(".", 1)[0]
    if module == "cupy":
        import cupy as cp
        if type(value) is cp.ndarray:
            return array_record(b"cupy-array", value.get())
    if module == "torch":
        import torch
        if type(value) in (torch.Tensor, torch.nn.Parameter):
            tensor = value.detach().cpu()
            if tensor.layout != torch.strided or tensor.is_quantized:
                raise TypeError("unsupported checkpoint weight layout")
            if tensor.dtype == torch.bfloat16:
                if not torch.isfinite(tensor).all():
                    raise ValueError("checkpoint weights must be finite")
                return array_record(b"torch-tensor", tensor.view(torch.int16).numpy(), "bfloat16")
            return array_record(b"torch-tensor", tensor.numpy())
    if value is None:
        return record(b"none")
    if type(value) is bool:
        return record(b"bool", bytes([value]))
    if type(value) is int:
        return record(b"int", str(value).encode("ascii"))
    if type(value) is float and math.isfinite(value):
        return record(b"float", struct.pack(">d", value))
    if type(value) is complex and math.isfinite(value.real) and math.isfinite(value.imag):
        return record(b"complex", struct.pack(">dd", value.real, value.imag))
    if type(value) is str:
        return record(b"str", value.encode("utf-8"))
    if type(value) is bytes:
        return record(b"bytes", value)
    if type(value) in (tuple, list):
        return record(type(value).__name__.encode(), *(_value_digest(item) for item in value))
    if type(value) in (dict, OrderedDict, MappingProxyType):
        entries = [(_value_digest(k), _value_digest(v)) for k, v in value.items()]
        if type(value) is not OrderedDict:
            entries.sort()
        return record(type(value).__name__.encode(), *(k + v for k, v in entries))
    raise TypeError(f"unsupported checkpoint parameter type {type(value).__qualname__}")


def _declared_mapping(node, method_name):
    method = getattr(node, method_name, None)
    if not callable(method):
        return None
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        try:
            signature.bind()
        except TypeError:
            # For example, the component-state protocol takes state and conditions.
            return None
    declared = method()
    if not isinstance(declared, Mapping) or not declared:
        return None
    return declared


def _mapping_digest(node, method_name, declared):
    try:
        return _value_digest(declared).hex()
    except (TypeError, ValueError, RuntimeError, RecursionError) as error:
        raise ValueError(
            f"{type(node).__qualname__}.{method_name} returned data without a "
            f"portable parameter encoding: {error}"
        ) from error


def _declared_digest(node, method_name):
    declared = _declared_mapping(node, method_name)
    return "" if declared is None else _mapping_digest(node, method_name, declared)


def _weights_digest(node):
    """The complete typed weights digest, or an empty string for unsupported weights."""
    try:
        digest = _declared_digest(node, "state_dict")
    except ValueError:
        return ""
    return "w:" + digest if digest else ""


def _ensemble_evaluators(ensemble):
    """Keep source slot labels even when two kicks currently share an evaluator."""
    evaluator = getattr(ensemble, "force_evaluator", None)
    if evaluator is not None:
        yield "ensemble", evaluator
    for slot, (operator, _) in enumerate(getattr(ensemble, "op_list", ())):
        evaluator = getattr(operator, "force_evaluator", None)
        if evaluator is not None:
            yield f"{type(operator).__name__}#{slot}", evaluator


def _active_routes(evaluator):
    from ...forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from .beadforce import BeadForceEvaluator, _original_bead_routing
    from .routes import describe_force_routes

    if isinstance(evaluator, BeadForceEvaluator):
        if not _original_bead_routing(evaluator):
            raise ValueError("checkpoint provider routes are unknown for an overridden bead evaluator")
        inner = evaluator._evaluator
    else:
        inner = evaluator
    properties = getattr(evaluator, "properties", (FORCES, POTENTIAL_ENERGY, VIRIAL))
    return describe_force_routes(inner, properties, bead_wrappers=True)[1]


def _bead_batch_settings(ensemble, *, require_model_identity=False):
    """Record chunk limits by active route, independent of optional weight provenance."""
    from ...forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from .routes import describe_force_routes

    entries, providers, evaluators = [], {}, {}
    for slot, evaluator in _ensemble_evaluators(ensemble):
        if id(evaluator) not in evaluators:
            properties = getattr(evaluator, "properties", (FORCES, POTENTIAL_ENERGY, VIRIAL))
            evaluators[id(evaluator)] = describe_force_routes(
                evaluator, properties, bead_wrappers=True, inspect_candidates=True
            )[1]
        for route in evaluators[id(evaluator)]:
            unresolved = any(member.role == "unresolved" for member in route.members)
            for member in route.members:
                if member.role != "model":
                    continue
                owner = member.owner
                if id(owner) not in providers:
                    limits = _declared_mapping(owner, "checkpoint_bead_batch")
                    if limits and require_model_identity:
                        # Previous writers only preserved chunk settings in this digest.
                        identity = _declared_mapping(owner, "checkpoint_model_identity")
                        if not identity or any(key not in identity or identity[key] != value
                                               for key, value in limits.items()):
                            raise ValueError("the old checkpoint cannot verify this provider's bead_batch settings")
                    providers[id(owner)] = limits
                limits = providers[id(owner)]
                if limits:
                    if unresolved:
                        raise ValueError(f"cannot verify bead_batch settings on unresolved {slot}/{route.property} route")
                    entries.append({"slot": slot, "property": route.property,
                                    "path": list(member.path), "limits": dict(limits)})
    return entries


def _artifact(node):
    identity = getattr(node, "model_fingerprint", None)
    if callable(identity):
        identity = identity()
    return identity if isinstance(identity, str) and identity.strip() else None


def _qualified_name(node):
    return type(node).__module__ + "." + type(node).__qualname__


def _provider_identity(member, cache, require_weights, path):
    owner = member.owner
    label = _qualified_name(owner)
    if member.configuration:
        label += "[config:" + _value_digest(member.configuration).hex() + "]"
    if member.role not in ("model", "transform", "forward"):
        return label
    if id(owner) not in cache:
        evidence = []
        source = _declared_mapping(owner, "checkpoint_model_identity")
        if source is not None:
            scope = source.get("scope")
            input_only = isinstance(scope, str) and scope == "input-model"
            tag = "input-model" if input_only else "model"
            evidence.append((tag, _mapping_digest(owner, "checkpoint_model_identity", source)))
        for tag, method in (("w", "state_dict"), ("p", "parameters")):
            digest = _declared_digest(owner, method)
            if digest:
                evidence.append((tag, digest))
        artifact = _artifact(owner)
        identifies_execution = any(tag != "input-model" for tag, _ in evidence)
        cache[id(owner)] = tuple(evidence), artifact, identifies_execution
    evidence, artifact, identifies_execution = cache[id(owner)]
    if require_weights and member.role != "forward" and not identifies_execution:
        raise ValueError(f"the provider on {path} reports no weights or declared parameters "
                         "that identify the executing model")
    if member.role == "transform" and not (evidence or artifact):
        raise ValueError(f"provider transform on {path} needs a portable configuration")
    label += "".join(f"[{tag}:{digest}]" for tag, digest in evidence)
    if artifact:
        label += "[artifact:" + _value_digest(artifact).hex() + "]"
    if not identifies_execution and (evidence or not artifact) and member.role != "forward":
        label += "[structural-only]"
    return label


def provider_routes(ensemble, *, require_weights=False):
    """Identify each requested property, dispatch/transform role and physical contributor."""
    entries, identities, snapshots, aliases = [], {}, {}, {}
    for slot, evaluator in _ensemble_evaluators(ensemble):
        if id(evaluator) not in snapshots:
            snapshots[id(evaluator)] = _active_routes(evaluator)
        root_alias = aliases.setdefault(id(evaluator), len(aliases))
        for route in snapshots[id(evaluator)]:
            for member in route.members:
                owner = member.owner
                alias = aliases.setdefault(id(owner), len(aliases))
                path = json.dumps([slot, root_alias, _qualified_name(evaluator), route.property,
                                   *member.path, alias], separators=(",", ":"))
                if member.role == "unresolved":
                    raise ValueError(f"cannot verify incomplete checkpoint provider route {path}")
                identity = _provider_identity(member, identities, require_weights, path)
                entries.append(f"{path}:{member.role}->{identity}")
    _require(entries, "the ensemble exposes no evaluator to identify")
    return entries


def _model_artifacts(ensemble):
    """Collect live artifact declarations and whether they cover the entire physical path."""
    artifacts, complete = set(), True
    for _, evaluator in _ensemble_evaluators(ensemble):
        for route in _active_routes(evaluator):
            for member in route.members:
                if member.role in ("unresolved", "sum"):
                    complete = False
                elif member.role in ("model", "transform"):
                    identity = _artifact(member.owner)
                    if identity is None:
                        complete = False
                    else:
                        artifacts.add(identity)
    return artifacts, complete


def _live_model_fingerprint(ensemble):
    artifacts, complete = _model_artifacts(ensemble)
    return artifacts.pop() if complete and len(artifacts) == 1 else None


def provider_fingerprint(ensemble, *, require_weights=False):
    """The same property-labelled provenance used by strict checkpoint comparison."""
    return "\n".join(provider_routes(ensemble, require_weights=require_weights))


def _noise_algorithm(state, extension):
    """Identify the actual seeded generator and normal sampler without drawing trajectory noise."""
    from .ringpolymer import _array_module

    xp = _array_module(state.r)
    for array in (state.p, extension.bead_r, extension.bead_p):
        if array is not None and _array_module(array) is not xp:
            raise ValueError("seeded PIMD restore requires a single state and bead RNG backend")
    probe = xp.random.default_rng((0, 0, 0))
    return {"backend": xp.__name__, "generator": _qualified_name(probe),
            "bit_generator": _qualified_name(probe.bit_generator),
            "sampler": "seed-stream-draw/standard_normal/v1"}


# Serialized prefix retained for the original registered built-in operators.
_LEGACY_OPERATOR_MODULE = "pydyn.dynamics.ensembles.pimd"


def _callable_digest(function):
    """Short digest of a function's bytecode, so a redefined method changes identity.

    Args:
        function: Bound or plain function. / 绑定或普通函数。

    Returns:
        A ``c:`` digest, or ``""`` when no code object is available.
    """
    code = getattr(function, "__code__", None)
    if code is None:
        return ""
    digest = hashlib.sha256()
    digest.update(code.co_code)
    digest.update(repr(code.co_names).encode("utf-8"))
    digest.update(repr(code.co_consts).encode("utf-8"))
    return "c:" + digest.hexdigest()[:16]


def operator_identity(operator, coefficient=None):
    """Report one built-in operator's implementation, kind and coefficient.

    Class-level overrides report a different label. Checkpoint signatures
    require the original methods and keep the serialized v2 label.
    """
    return _operator_identity(operator, coefficient, require_original=False)


def _operator_identity(operator, coefficient, *, require_original):
    from . import operators

    operator_type = type(operator)
    methods = operators._checkpoint_operator_methods(operator)
    if not methods:
        raise ValueError(
            f"operator {operator_type.__module__}.{operator_type.__name__} is "
            "outside the supported surface for PIMD provenance"
        )
    if "apply" in vars(operator):
        raise ValueError(f"operator {operator_type.__name__} overrides apply() on the instance")

    original = operators._uses_original_checkpoint_methods(operator, methods)
    if require_original and not original:
        raise ValueError(
            f"operator {operator_type.__name__} overrides apply() or a checked helper"
        )
    module = _LEGACY_OPERATOR_MODULE if original else operators.__name__
    label = f"{module}.{operator_type.__name__}"
    kind = getattr(operator, "kind", None)
    if kind:
        label += f":{kind}"
    digest = _callable_digest(getattr(operator_type, "apply", None))
    if digest:
        label += f"#{digest}"
    if coefficient is not None:
        label += f"@{float(coefficient):g}"
    return label


def operator_identities(ensemble):
    """The ordered operator sequence, with each operator's kind and coefficient.

    Recording only "the first kind" left a reordered or substituted operator list
    undetected, which changes the trajectory just as much as a different timestep.

    只记录"第一个 kind"无法发现算子列表被重排或替换，而那与改变步长一样会改变轨迹。
    """
    identities = []
    for entry in getattr(ensemble, "op_list", ()):
        operator, coefficient = (
            entry if isinstance(entry, (tuple, list)) and len(entry) == 2
            else (entry, None)
        )
        identities.append(_operator_identity(operator, coefficient, require_original=True))
    _require(identities, "the ensemble exposes no operator list")
    return identities


def require_supported_components(simulation):
    """Refuse a driver carrying components the restore protocol does not cover.

    Constraints, observers and updaters can all change the trajectory or the clock,
    and none of them is captured today.  A strict restore refuses rather than
    pretending the configuration is fully described.

    约束、observer 与 updater 都可能改变轨迹或时钟，而它们目前都不在采集范围内。严格恢复选择
    拒绝，而不是假装配置已被完整描述。
    """
    unsupported = []
    for attribute in ("constraints", "observers", "updaters", "hooks"):
        value = getattr(simulation, attribute, None)
        if value is None:
            continue
        if attribute == "hooks" and not isinstance(value, (list, tuple, dict)):
            continue
        if len(value) if hasattr(value, "__len__") else bool(value):
            unsupported.append(attribute)
    context = getattr(simulation, "context", None)
    constraints = getattr(context, "constraints", None) if context else None
    if constraints:
        unsupported.append("context.constraints")
    # A bias is not a driver component: it hides inside the ensemble's force evaluator
    # as a wrapper, so it passes every check above while changing the Hamiltonian.  A
    # checkpoint written from such a run would restore the physics and silently drop the
    # bias, which is exactly the failure this guard exists to prevent.
    # 偏置不是 driver 组件：它作为包装层藏在系综的力求值器里，因此能通过上面所有检查，却在
    # 改变哈密顿量。从这种运行写出的检查点会恢复物理、静默丢掉偏置——正是本守卫要防的事。
    bias, static = _bias_component(simulation)
    if bias is not None and not static:
        # A bias that carries runtime state (metadynamics hills, an OPES history) cannot be
        # rebuilt from parameters, so restoring it would silently drop that history.  Only
        # an explicit ``checkpoint_static = True`` opts in; the default is refusal.
        # 带运行时状态的偏置（MetaD 的 hill、OPES 的历史）无法按参数重建，恢复会静默丢掉该
        # 历史。只有显式 ``checkpoint_static = True`` 才算选择加入，默认拒绝。
        unsupported.append(f"bias({bias})")
    if unsupported:
        raise ValueError(
            f"the driver carries {sorted(set(unsupported))}, which the restore "
            "protocol does not capture; a strict restore is refused rather than "
            "silently ignoring them"
        )




def _find_bias(evaluator):
    """Walk the evaluator chain to the bias object itself, or ``None``."""
    seen = set()
    while evaluator is not None and id(evaluator) not in seen:
        seen.add(id(evaluator))
        if hasattr(evaluator, "bias_component_name"):
            return getattr(evaluator, "bias", None)
        evaluator = getattr(evaluator, "evaluator", None)
    return None


def _iter_driver_evaluators(simulation):
    """Yield all force evaluators reachable via driver routes and ensemble ops."""
    seen = set()
    route_fn = getattr(simulation, "force_evaluators", None)
    if callable(route_fn):
        for ev in route_fn() or ():
            if ev is not None and id(ev) not in seen:
                seen.add(id(ev))
                yield ev
    ensemble = getattr(simulation, "ensemble", None)
    if ensemble is None:
        return
    root = getattr(ensemble, "force_evaluator", None)
    if root is not None and id(root) not in seen:
        seen.add(id(root))
        yield root
    for entry in getattr(ensemble, "op_list", ()) or ():
        op = entry[0] if isinstance(entry, (tuple, list)) and entry else entry
        op_eval = getattr(op, "force_evaluator", None)
        if op_eval is not None and id(op_eval) not in seen:
            seen.add(id(op_eval))
            yield op_eval


def _bias_component(simulation):
    """Name any bias wrapper on the driver's evaluators, or ``(None, False)``."""
    from .ensembles import _centroid_bias_name

    return _centroid_bias_name(_iter_driver_evaluators(simulation)), False


def build_signature(simulation, *, model_fingerprint=None, require_weights=False,
                    provenance=False):
    """Extract the signature fields a driver can actually report.

    Args:
        simulation: A ``Simulation`` with a ring-polymer ensemble.
            / 带环聚合物系综的 ``Simulation``。
        model_fingerprint: Optional caller-supplied identity of the force model.
            / 调用方可选提供的力模型身份。

    Returns:
        A signature dict accepted by :func:`require_signature`.
        / 可被 :func:`require_signature` 接受的签名字典。

    Raises:
        ValueError: If an unsupported ensemble, a missing extension, or a missing
            propagator kind makes the configuration unverifiable.
    """
    return _build_signature(simulation, model_fingerprint=model_fingerprint,
                            require_weights=require_weights, provenance=provenance, legacy=False)


def _build_signature(simulation, *, model_fingerprint, require_weights, provenance, legacy,
                     batch_in_provider_identity=False):
    # Fail with a named cause rather than an AttributeError deep inside.
    # 以具名原因失败，而不是在深处抛 AttributeError。
    for attribute in ("state", "ensemble", "context", "dt"):
        _require(
            hasattr(simulation, attribute),
            f"the driver has no {attribute!r}; a signature cannot be built from it",
        )

    # The *source* must be checked too.  Checking only the target meant a run with a
    # trajectory-changing updater produced a signature identical to a plain target's,
    # so the restore succeeded and silently omitted the updater's work.
    # **源端**也必须检查。只查目标，会让带"改变轨迹的 updater"的运行产出与普通目标相同的
    # 签名，于是恢复成功、却静默丢掉了 updater 的作用。
    require_supported_components(simulation)

    from .ensembles import PIMDNPT, PIMDNVT
    from .operators import PILELangevinOp

    ensemble = simulation.ensemble
    supported = ((PIMDNVT, "nvt"), (PIMDNPT, "npt"))
    name = next((label for cls, label in supported if type(ensemble) is cls), None)
    _require(
        name is not None,
        f"no strict signature for ensemble {type(ensemble).__name__}; "
        f"supported: {sorted(label for _, label in supported)}",
    )

    extension = _extension(simulation.state)
    context = simulation.context
    temperature = _checkpoint_temperature(context, extension)

    signature = {
        "ensemble": name,
        "bead_count": int(extension.P),
        "temperature": temperature,
        "dt_ps": float(simulation.dt),
        "propagator": _propagator_kind(ensemble),
        "coupling": _COUPLING,
    }

    bead_batch = _bead_batch_settings(ensemble, require_model_identity=batch_in_provider_identity)
    if bead_batch and not batch_in_provider_identity:
        signature["bead_batch"] = bead_batch
    if not legacy:
        signature["identity_schema"] = _IDENTITY_SCHEMA
        signature["noise_algorithm"] = _noise_algorithm(simulation.state, extension)
    # A static bias is part of the Hamiltonian, so its parameters belong in the signature.
    # A non-static bias never reaches here: require_supported_components refused it.
    # 静态偏置是哈密顿量的一部分，参数应进签名。非静态偏置到不了这里——
    # require_supported_components 已拒绝。
    bias_name, bias_static = _bias_component(simulation)
    if bias_name is not None and bias_static:
        evaluator = getattr(ensemble, "force_evaluator", None)
        bias_object = _find_bias(evaluator)
        parameters = getattr(bias_object, "parameters", None)
        if not callable(parameters):
            raise ValueError(
                f"the bias {bias_name} opted in to static checkpoints but does not expose "
                "parameters(); a static bias must be rebuildable from numbers alone"
            )
        signature["bias"] = parameters()

    thermostat = next((op for op, _ in ensemble.op_list if type(op) is PILELangevinOp), None)
    if thermostat is not None:
        signature["tau"] = float(thermostat.tau)
        signature["pilescale"] = float(thermostat.pilescale)

    if name == "npt":
        barostat = getattr(ensemble, "barostat", None)
        _require(barostat is not None, "an NPT ensemble has no barostat to report")
        signature["pressure_gpa"] = float(_pressure_gpa(ensemble))
        signature["tau_p"] = float(barostat.tau_p)
        signature["piston_mass"] = _piston_mass(ensemble, simulation.state, extension, temperature)

    # Model weights and operator identities are opt-in. Checking public chunk limits
    # in the core signature does not require serializing models or hashing operators.
    if provenance or require_weights:
        if legacy:
            from . import _legacy_provenance
            signature["provider"] = _legacy_provenance.provider_routes(ensemble)
        else:
            signature["provider"] = provider_routes(ensemble, require_weights=require_weights)
        signature["operators"] = operator_identities(ensemble)

    if model_fingerprint is not None:
        declared, _ = _model_artifacts(ensemble)
        if declared and declared != {str(model_fingerprint)}:
            raise ValueError("model_fingerprint disagrees with the live provider declarations")
        signature["model_fingerprint"] = str(model_fingerprint)
    return signature


def _pressure_gpa(ensemble):
    """The pressure target the ensemble was constructed with."""
    pressure = getattr(ensemble, "pressure", None)
    _require(
        pressure is not None,
        "the NPT ensemble exposes no pressure target; the signature cannot be built",
    )
    value = float(pressure)
    _require(math.isfinite(value), f"the pressure target is not finite: {value!r}")
    return value


def matching_signature(first, second):
    """Report the fields that differ between two signatures.

    Returns:
        A sorted list of field names, empty when they agree.  A field present in one
        and absent from the other is reported too.

        / 按名称排序的差异字段列表，一致时为空。只在一侧出现的字段也会被报告。
    """
    fields = set(first) | set(second)
    differing = []
    for field in sorted(fields):
        left, right = first.get(field), second.get(field)
        if isinstance(left, float) and isinstance(right, float):
            same = math.isclose(left, right, rel_tol=1e-12, abs_tol=0.0)
        else:
            same = left == right
        if not same:
            differing.append(field)
    return differing
