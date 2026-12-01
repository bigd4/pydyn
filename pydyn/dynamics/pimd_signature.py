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
import math

import numpy as np

from ..constants import Constants
from ..schedules import Constant, as_schedule

#: Mapping from the built-in ensemble classes to the signature's ensemble name.
#: 内置系综类到签名系综名的映射。
#: Only ensembles that have a strict schema are listed.  ``PIMDNVE`` is deliberately
#: absent: registering it here while ``SIGNATURE_SCHEMA`` has no "nve" entry meant the
#: support table said "refused" while the code said "recognised", and the two disagreed.
#: 只列出有严格 schema 的系综。``PIMDNVE`` 刻意不列：登记它而 ``SIGNATURE_SCHEMA`` 没有
#: "nve" 项，会让支持表说"拒绝"而代码说"已识别"，两者自相矛盾。
_ENSEMBLES = {"PIMDNVT": "nvt", "PIMDNPT": "npt"}

#: This implementation is RPMD only; the coupling mode is not a free parameter yet.
#: 本实现只有 RPMD，耦合模式不是可选参数。
_COUPLING = "rpmd"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _propagator_kind(ensemble):
    """The kind of the propagation operator in the ensemble's operator list."""
    from .ensembles.pimd import ModePropagationOp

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
    from ..state import RingPolymerExtension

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


def _weights_digest(node):
    """Digest of a model's weights when the object exposes them.

    A class name alone does not distinguish two models of the same architecture, so a
    provider that can report a ``state_dict`` is hashed.  Objects that cannot are
    identified structurally only, which the caller can see in the recorded signature.

    仅有类名无法区分同架构的两个模型，因此能报出 ``state_dict`` 的 provider 会被哈希。
    做不到的对象只能按结构识别，这一点在记录的签名里是可见的。

    Args:
        node: Object that may expose ``state_dict()``. / 可能暴露 ``state_dict()`` 的对象。

    Returns:
        A short hex digest, or ``""`` when the object cannot report weights.
    """
    state = getattr(node, "state_dict", None)
    if not callable(state):
        return ""
    try:
        tensors = state()
    except Exception:      # a provider may raise when uninitialised
        return ""
    if not isinstance(tensors, dict) or not tensors:
        return ""
    digest = hashlib.sha256()
    for name in sorted(tensors):
        tensor = tensors[name]
        array = getattr(tensor, "detach", None)
        if callable(array):
            tensor = tensor.detach()
        to_cpu = getattr(tensor, "cpu", None)
        if callable(to_cpu):
            tensor = tensor.cpu()
        # A leaf that cannot be encoded must not be waved through as if it had been
        # hashed: writing only the field name made two different weight arrays
        # produce the same digest, and require_weights then certified it.  Returning
        # "" here downgrades the whole chain to structural-only, which
        # require_weights rejects and the signature says out loud.
        # 无法编码的叶子不能当作已哈希放过去：只写字段名会让两组不同权重得到同一个摘要，而
        # require_weights 会据此认证它。这里返回 ""，把整条链降级为 structural-only——那会被
        # require_weights 拒绝，签名里也写明。
        try:
            # A torch tensor has ``numpy()``; a bare ndarray already is one.
            # torch 张量有 ``numpy()``；裸 ndarray 本身就是数组。
            array = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
        except Exception:
            return ""
        # An object-dtype array hashes its element pointers, which differ between
        # runs and say nothing about the weights; only numeric payloads count.
        # object dtype 数组哈希的是元素指针，跨运行不同且与权重无关；只认数值 dtype。
        if array.dtype.kind not in "biufc":
            return ""
        try:
            digest.update(name.encode("utf-8"))
            digest.update(str(array.dtype).encode("utf-8"))
            digest.update(str(array.shape).encode("utf-8"))
            digest.update(memoryview(np.ascontiguousarray(array).tobytes()))
        except Exception:
            return ""
    return "w:" + digest.hexdigest()[:16]


def _parameters_digest(node):
    """Digest of an explicitly declared parameter mapping.

    Analytic providers have no weights but do have configuration, and two instances
    with different parameters run different forces.  Rather than guessing which
    attributes are configuration, a provider may declare them::

        def parameters(self):
            return {"k": self.k}

    A class that declares nothing stays structural-only, which strict mode refuses.

    解析型 provider 没有权重但有配置，两个参数不同的实例跑的力不同。与其猜哪些属性属于配置，
    不如让 provider 自己声明；什么都不声明的类保持 structural-only，严格模式会拒绝。

    Args:
        node: Object that may expose ``parameters()``. / 可能暴露 ``parameters()`` 的对象。

    Returns:
        A short hex digest, or ``""`` when nothing is declared.
    """
    declare = getattr(node, "parameters", None)
    if not callable(declare):
        return ""
    try:
        declared = declare()
    except Exception:
        return ""
    if not isinstance(declared, dict) or not declared:
        return ""
    digest = hashlib.sha256()
    for key in sorted(declared, key=str):
        value = declared[key]
        if isinstance(value, float) and not math.isfinite(value):
            return ""
        digest.update(f"{key}={value!r};".encode("utf-8"))
    return "p:" + digest.hexdigest()[:16]


def _deep_weights(node, depth=0):
    """Weight digest of a node or of the model it wraps.

    The registry's entry is often a wrapper (``OptimizedMiaoForceModel``) whose torch
    module sits one attribute below, so hashing only the node itself loses the
    weights -- the same "mechanism present, effect absent" mistake in a new place.

    registry 的条目常常是包装层（``OptimizedMiaoForceModel``），真正的 torch 模块在下一层，
    只哈希节点本身就会丢掉权重——同一类"机制在、效果没有"的错误换了个位置。

    Args:
        node: Provider or wrapper. / provider 或其包装。
        depth: Recursion guard. / 递归深度限制。

    Returns:
        A ``w:`` digest, or ``""``.
    """
    if node is None or depth > 3:
        return ""
    digest = _weights_digest(node)
    if digest:
        return digest
    for attribute in ("model", "_model", "_evaluator", "evaluator"):
        child = getattr(node, attribute, None)
        if child is not None and id(child) != id(node):
            digest = _deep_weights(child, depth + 1)
            if digest:
                return digest
    return ""


def _node_identity(node):
    """Class name plus the strongest identity the object can offer.

    Weight digest first, then a declared parameter digest, then the class alone
    (which distinguishes classes, not instances).

    优先权重摘要，其次声明的参数摘要，最后只剩类名（区分类而非实例）。
    """
    name = type(node).__name__
    weights = _deep_weights(node)
    if weights:
        return f"{name}[{weights}]"
    parameters = _parameters_digest(node)
    if parameters:
        return f"{name}[{parameters}]"
    return name


def _routes_of(evaluator, prefix):
    """Labelled edges from one evaluator: which request reaches which provider.

    Visiting only the providers loses the *edges*.  A registry with
    ``default=A, FORCES=A, VIRIAL=B`` and one with ``default=A, FORCES=B, VIRIAL=B``
    contain the same two nodes but run different forces.

    只遍历 provider 会丢掉**边**。``default=A, FORCES=A, VIRIAL=B`` 与
    ``default=A, FORCES=B, VIRIAL=B`` 含相同两个节点，但跑的力不同。
    """
    centre = _node_identity(evaluator)
    registry = getattr(evaluator, "registry", None)
    providers = getattr(registry, "_providers", None) if registry is not None else None
    default = getattr(registry, "default_model", None) if registry is not None else None
    edges = []
    if isinstance(providers, dict):
        for prop in sorted(providers, key=str):
            edges.append(f"{prefix}:{prop}->{_node_identity(providers[prop])}")
        if default is not None:
            edges.append(f"{prefix}:<default>->{_node_identity(default)}")
    if not edges:
        edges.append(f"{prefix}:all->{centre}")
    # Follow the wrapping evaluator: ``BeadForceEvaluator`` holds the provider that
    # actually computes the force under ``_evaluator``, so stopping at the wrapper
    # certified nothing about the model behind it.
    # 跟随外层 evaluator：``BeadForceEvaluator`` 把真正算力的 provider 放在 ``_evaluator``
    # 下面，停在包装层等于没有认证它后面的模型。
    inner = getattr(evaluator, "_evaluator", None) or getattr(evaluator, "evaluator", None)
    if inner is not None and id(inner) != id(evaluator):
        edges.extend(_routes_of(inner, f"{prefix}/{type(inner).__name__}"))
    return edges


def _ensemble_evaluators(ensemble):
    """Every evaluator the trajectory actually reaches, with a path label.

    ``BeadKickOp`` carries its own ``force_evaluator``.  Reading only
    ``ensemble.force_evaluator`` missed a replaced kick evaluator entirely, because
    the ensemble attribute still pointed at the original.

    ``BeadKickOp`` 自带 ``force_evaluator``。只读 ``ensemble.force_evaluator`` 会完全漏掉被
    替换的 kick evaluator，因为系综属性仍指向原来那个。
    """
    found = []
    ensemble_evaluator = getattr(ensemble, "force_evaluator", None)
    if ensemble_evaluator is not None:
        found.append(("ensemble", ensemble_evaluator))
    seen = {id(ensemble_evaluator)} if ensemble_evaluator is not None else set()
    for index, entry in enumerate(getattr(ensemble, "op_list", ())):
        operator = entry[0] if isinstance(entry, (tuple, list)) and len(entry) == 2 else entry
        evaluator = getattr(operator, "force_evaluator", None)
        if evaluator is None or id(evaluator) in seen:
            continue
        seen.add(id(evaluator))
        found.append((f"{type(operator).__name__}#{index}", evaluator))
    return found


def provider_routes(ensemble, *, require_weights=False):
    """Canonical labelled routing graph of every evaluator the run reaches.

    Returns one sorted list of ``path:request->provider`` edges.  Nodes may repeat;
    edges are the identity.

    返回按路径标注、已排序的 ``path:request->provider`` 边列表。节点可以重复，**边才是身份**。
    """
    edges = []
    for path, evaluator in _ensemble_evaluators(ensemble):
        for edge in _routes_of(evaluator, path):
            if require_weights:
                provider = edge.split("->", 1)[1]
                if "[" not in provider or ("w:" not in provider and "p:" not in provider):
                    raise ValueError(
                        f"the provider on {edge} reports no weights, so it identifies "
                        "classes rather than a specific model"
                    )
            edges.append(edge)
    _require(edges, "the ensemble exposes no evaluator to identify")
    return sorted(edges)


def _live_model_fingerprint(ensemble):
    """Read the model fingerprint declared by all active bead-force providers.

    A declaration is a string or a zero-argument method identifying the model
    artifact and its force parameters. ``physical_id`` can describe an adapter's
    configuration alone.
    """
    from ..forces.evaluator import ForceEvaluator, ForceRegistry
    from .beadforce import BeadForceEvaluator

    identities = set()
    for operator, _ in getattr(ensemble, "op_list", ()):
        evaluator = getattr(operator, "force_evaluator", None)
        if evaluator is None:
            continue
        if type(evaluator) is not BeadForceEvaluator:
            return None
        inner = evaluator._evaluator
        if type(inner) is ForceEvaluator and type(inner.registry) is ForceRegistry:
            try:
                providers = [inner.registry.model_for(prop) for prop in evaluator.properties]
            except KeyError:
                return None
        else:
            providers = (inner,)
        for provider in providers:
            identity = getattr(provider, "model_fingerprint", None)
            if callable(identity):
                identity = identity()
            if not isinstance(identity, str) or not identity.strip():
                return None
            identities.add(identity)
    return identities.pop() if len(identities) == 1 else None


def provider_fingerprint(ensemble, *, require_weights=False):
    """Structural identity of the force provider chain, plus weights when available.

    The chain is read from the evaluator the ensemble actually uses, so it cannot be
    spoofed by a string the caller passes.

    力 provider 链的结构身份，可用时附上权重。链读取自系综实际使用的 evaluator，
    因此调用方传一个字符串无法伪造。

    Args:
        ensemble: PIMD ensemble. / PIMD 系综。
        require_weights: Refuse a chain in which no object can report weights.
            A structural identity distinguishes *classes*, not two weight sets of one
            architecture; callers who need the stronger guarantee can demand it.
            / 拒绝没有任何对象能报出权重的链。结构身份区分的是**类**，不是同架构的两组权重；
            需要更强保证的调用方可以要求它。

    Returns:
        The chain fingerprint, suffixed with ``[structural-only]`` when no node could
        report weights. / 链指纹；没有任何节点能报权重时以 ``[structural-only]`` 结尾。

    Raises:
        ValueError: If no executable evaluator can be found, or weights were required
            but none are available.
    """
    node = getattr(ensemble, "force_evaluator", None)
    _require(
        node is not None,
        "the ensemble exposes no force evaluator; the provider cannot be identified",
    )
    # Follow a small set of container attributes.  ``ForceEvaluator`` holds a
    # ``registry`` of providers rather than the model itself, so stopping at the
    # first node would report two class names and call it an identity -- two
    # different weights of the same architecture would look identical.
    # 跟随一小组容器属性。``ForceEvaluator`` 持有 provider 的 ``registry`` 而不是模型本身，
    # 只走到第一个节点会报两个类名就当身份——同架构的两组不同权重将无法区分。
    parts, seen = [], set()

    def visit(node, depth=0):
        if node is None or depth > 4 or id(node) in seen:
            return
        seen.add(id(node))
        name = type(node).__name__
        weights = _weights_digest(node)
        parts.append(f"{name}[{weights}]" if weights else name)
        for attribute in ("_evaluator", "evaluator", "model", "_model",
                          "registry", "default_model"):
            child = getattr(node, attribute, None)
            if isinstance(child, dict):
                for key in sorted(child, key=str):
                    visit(child[key], depth + 1)
            elif isinstance(child, (list, tuple)):
                for entry in child:
                    visit(entry, depth + 1)
            else:
                visit(child, depth + 1)
        # ``ForceRegistry`` keeps its routing in ``_providers`` plus a default model;
        # without following those the chain stops at the evaluator and two different
        # weights of one architecture look identical.
        # ``ForceRegistry`` 把路由存在 ``_providers`` 与一个默认模型里；不跟随它们，链会停在
        # evaluator 上，同架构的两组不同权重就会看起来一样。
        providers = getattr(node, "_providers", None)
        if isinstance(providers, dict):
            for key in sorted(providers, key=str):
                visit(providers[key], depth + 1)
        elif isinstance(providers, (list, tuple)):
            for entry in providers:
                visit(entry, depth + 1)

    visit(node)
    fingerprint = ">".join(parts)
    if "w:" in fingerprint:
        return fingerprint
    if require_weights:
        raise ValueError(
            f"the provider chain ({fingerprint}) reports no weights, so it identifies "
            "classes rather than a specific model; pass require_weights=False if a "
            "structural identity is enough for this use"
        )
    return fingerprint + "[structural-only]"


#: Module the built-in operators are defined in.  Anything else is outside the
#: supported surface: the restore protocol cannot certify an implementation it has
#: never seen, and a same-named class can behave differently.
#: 内置算子所在的模块。除此之外都在支持面之外：恢复协议无法认证没见过的实现，而同名类可以有
#: 完全不同的行为。
_OPERATOR_MODULE = "pydyn.dynamics.ensembles.pimd"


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
    """Identity of one operator: implementation, kind and coefficient.

    Class name alone is not enough: the review replaced a ``CentroidDriftOp.apply``
    with a no-op and the class-name sequence still matched.  The bytecode digest
    changes when the *class* is redefined, and an instance-level override of ``apply``
    is refused outright because it cannot be expressed in any stable identity.

    只有类名不够：审阅把 ``CentroidDriftOp.apply`` 换成 no-op，类名序列仍然匹配。实现摘要会在
    *类*被重定义时改变；而实例上覆盖 ``apply`` 会直接被拒，因为它无法用任何稳定身份表达。

    Args:
        operator: Operator instance. / 算子实例。
        coefficient: Its splittings coefficient, if any. / 其分裂系数（若有）。

    Raises:
        ValueError: If the operator is outside the supported surface or overrides
            ``apply`` per instance.
    """
    module = type(operator).__module__
    if not module.startswith(_OPERATOR_MODULE):
        raise ValueError(
            f"operator {type(operator).__name__} is defined in {module}, which is "
            f"outside the supported surface ({_OPERATOR_MODULE}); a strict restore "
            "cannot certify it"
        )
    if "apply" in getattr(operator, "__dict__", {}):
        raise ValueError(
            f"operator {type(operator).__name__} overrides apply() on the instance; "
            "that implementation cannot be identified"
        )
    label = f"{module}.{type(operator).__name__}"
    kind = getattr(operator, "kind", None)
    if kind:
        label += f":{kind}"
    digest = _callable_digest(getattr(type(operator), "apply", None))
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
        identities.append(operator_identity(operator, coefficient))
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
    if getattr(simulation, "ensemble", None) is None and not callable(
        getattr(simulation, "force_evaluators", None)
    ):
        return None, False
    seen = set()
    for root in _iter_driver_evaluators(simulation):
        evaluator = root
        while evaluator is not None and id(evaluator) not in seen:
            seen.add(id(evaluator))
            name = getattr(evaluator, "bias_component_name", None)
            if callable(name):
                # Biased PIMD checkpoints are deferred; never opt in automatically.
                return name(), False
            evaluator = getattr(evaluator, "evaluator", None)
    return None, False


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

    ensemble = simulation.ensemble
    name = _ENSEMBLES.get(type(ensemble).__name__)
    _require(
        name is not None,
        f"no strict signature for ensemble {type(ensemble).__name__}; supported: "
        f"{sorted(_ENSEMBLES.values())}",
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

    from .ensembles.pimd import PILELangevinOp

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

    # Provenance: which objects the run used.  Off by default -- the core signature is
    # what a driver can read directly, and the default restore does not recurse into
    # providers or hash operator implementations.
    # provenance：运行用了哪些对象。默认关闭——核心签名是 driver 能直接读到的部分，默认恢复
    # 不递归 provider，也不哈希算子实现。
    if provenance:
        signature["provider"] = provider_routes(
            ensemble, require_weights=require_weights
        )
        signature["operators"] = operator_identities(ensemble)

    if model_fingerprint is not None:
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
