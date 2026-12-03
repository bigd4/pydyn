"""Strict checkpoints for path-integral runs.
路径积分运行的严格检查点。

A checkpoint here means "resume and get the same trajectory", not "save the arrays".
That needs the run clock, the RNG behind every stochastic operator, the thermostat
and barostat internal state, and the frozen reference parameters -- a bead snapshot
alone silently restarts at step 0 with a fresh noise stream.

这里的检查点指"续跑得到同一条轨迹"，而不是"把数组存下来"。因此需要运行时钟、每个随机算子
背后的 RNG、恒温与恒压器的内部状态，以及冻结的参考参数——只存 bead 快照会在第 0 步静默重启并
换一条噪声流。

.. note::
   **Restart is verified to single precision.**  A GPU round-trip (continuous 10+10
   steps versus 10 steps, checkpoint, resume 10) reproduces the clock and the
   centroid exactly and the trajectory to ``1.7e-8`` in positions and ``8.9e-7`` in
   momenta -- a few float32 epsilons.  The RNG is not serialised at all: the seeded
   PILE and BZP operators draw from ``(seed, stream_id, draw_index)``. Each
   registered stream has an independent counter.

   **续跑已验证到单精度。** GPU 往返（连续 10+10 步 vs 10 步→检查点→续跑 10 步）精确复现
   时钟与质心，轨迹位置差 ``1.7e-8``、动量差 ``8.9e-7``，即若干 float32 epsilon。RNG 完全
   不序列化：带种子的 PILE 和 BZP 算子从 ``(seed, stream_id, draw_index)`` 抽样，每条已注册
   的随机流都有独立计数器。

   The guarantee is scoped: same backend, same code, same configuration.  Nothing
   here promises cross-backend bit equality.

   保证范围：同后端、同代码、同配置。不承诺跨后端的逐位一致。

Two properties are load-bearing:

- **Nothing is written until everything validates.** A half-restored state that looks
  resumable is worse than a refusal, because the run continues from a mixture of two
  trajectories.
- **Nothing is instantiated from the checkpoint.** It carries arrays and plain
  scalars only, never a class path or a device pointer.

两条关键性质：**校验全部通过之前不写入任何东西**（半恢复的状态比拒绝更糟，因为运行会从两条
轨迹的混合物继续）；**检查点不实例化任何东西**（只含数组与普通标量，不含类路径或设备指针）。
"""

import errno
import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ...checkpoint import _component_slots
from ._noise_state import checked_draws, piston_state as _prepare_barostat_state
from .ensembles import PIMDNPT, PIMDNVT
from .operators import (
    BeadKickOp,
    BZPBarostatKickOp,
    BZPBarostatOUOp,
    BZPCentroidCellOp,
    CentroidDriftOp,
    ModePropagationOp,
    PILELangevinOp,
    _checkpoint_operator_methods,
    _uses_original_checkpoint_methods,
)
from .ringpolymer import _array_module

#: Bumped whenever the layout changes incompatibly.
#: 布局发生不兼容变化时递增。
FORMAT_VERSION = 3
_LEGACY_FORMAT_VERSION = 2

#: Keys the runtime arrays must provide.
#: 运行时数组必须提供的键。
_REQUIRED_STATE = ("r", "p", "m", "box", "atomic_number", "pbc")
_REQUIRED_EXTENSION = ("bead_r", "bead_p", "P", "T_ref", "nm_factor", "coupling")

_SNAPSHOT_DIRECTORY = "checkpoint.snapshot"

# The v2 writer named two ensemble attributes and had no slot or alias metadata.
_LEGACY_SLOTS = {
    PIMDNVT: (PILELangevinOp, BeadKickOp, CentroidDriftOp, ModePropagationOp,
              CentroidDriftOp, ModePropagationOp, BeadKickOp, PILELangevinOp),
    PIMDNPT: (PILELangevinOp, BZPBarostatOUOp, BZPBarostatKickOp, BeadKickOp,
              BZPCentroidCellOp, ModePropagationOp, BZPCentroidCellOp,
              ModePropagationOp, BZPBarostatKickOp, BeadKickOp, PILELangevinOp,
              BZPBarostatOUOp),
}
_ENSEMBLE_STEPS = {PIMDNVT: PIMDNVT.step, PIMDNPT: PIMDNPT.step}


def _to_numpy(value):
    """Copy an array to host memory regardless of its array module.
    把数组拷贝到主机内存，不依赖其数组模块。

    ``np.array`` on a CuPy array raises rather than converting: CuPy refuses
    implicit device-to-host copies.  The first GPU run of this module died here,
    which no CPU test could have caught.

    对 CuPy 数组调用 ``np.array`` 会抛异常而不是转换：CuPy 拒绝隐式的设备到主机拷贝。本模块
    第一次 GPU 运行就死在这里，而任何 CPU 测试都抓不到。
    """
    getter = getattr(value, "get", None)
    if callable(getter):
        return np.array(getter(), copy=True)
    return np.array(value, copy=True)


def _jsonable(value):
    """Convert array-like leaves to lists so the state survives JSON.
    把类似数组的叶子转成列表，使其能通过 JSON。

    A CuPy generator's state holds device arrays; ``json.dumps`` would either fail
    or silently stringify them, and the restored generator would then be wrong.
    CuPy 生成器的状态含设备数组；``json.dumps`` 要么失败要么悄悄字符串化，恢复出的生成器
    就是错的。
    """
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _rng_state(rng):
    """Serialise the state of a random source, or ``None`` if unsupported.

    NumPy and CuPy expose their generator state differently: NumPy's
    ``bit_generator.state`` is a property returning a dict, CuPy's is a *method*
    returning the raw keys, and older RandomState objects use ``get_state``.  The
    accessor that worked is recorded, because restoring needs the same one.

    NumPy 与 CuPy 暴露生成器状态的方式不同：NumPy 的 ``bit_generator.state`` 是返回 dict 的
    属性，CuPy 的是返回裸密钥的**方法**，更老的 RandomState 用 ``get_state``。记录哪一种访问器
    生效，因为恢复时要用同一种。

    Args:
        rng: Random source. / 随机源。

    Returns:
        ``{"kind": ..., "state": ...}`` or ``None``.
    """
    if rng is None:
        return None

    get_state = getattr(rng, "get_state", None)
    if callable(get_state):
        try:
            return {"kind": "get_state", "state": _jsonable(get_state())}
        except Exception:
            pass

    bit_generator = getattr(rng, "bit_generator", None)
    if bit_generator is not None:
        attribute = getattr(bit_generator, "state", None)
        if isinstance(attribute, dict):
            return {"kind": "property", "state": _jsonable(attribute)}
        if callable(attribute):
            try:
                return {"kind": "method", "state": _jsonable(attribute())}
            except Exception:
                pass
    return None


def _restore_rng_state(rng, payload):
    """Restore a serialised random source, refusing an unknown kind.

    Args:
        rng: Random source to restore into. / 要恢复的随机源。
        payload: Output of :func:`_rng_state`. / :func:`_rng_state` 的输出。

    Raises:
        ValueError: If the recorded kind cannot be applied to this object.
    """
    if payload is None:
        return
    kind = payload.get("kind")
    state = payload.get("state")

    if kind == "get_state":
        setter = getattr(rng, "set_state", None)
        if not callable(setter):
            raise ValueError("checkpoint used get_state but the target has no set_state")
        setter(tuple(state))
        return

    bit_generator = getattr(rng, "bit_generator", None)
    if bit_generator is None:
        raise ValueError(f"cannot restore {kind!r} into {type(rng).__name__}")
    if kind == "property":
        restored = dict(state)
        if isinstance(restored.get("state"), dict):
            inner = dict(restored["state"])
            if isinstance(inner.get("state"), list):
                inner["state"] = np.asarray(inner["state"], dtype=np.uint64)
            restored["state"] = inner
        bit_generator.state = restored
        return
    if kind == "method":
        setter = getattr(bit_generator, "state", None)
        try:
            bit_generator.state = np.asarray(state, dtype=np.uint64)
            return
        except Exception:
            pass
        raise ValueError(
            "the checkpoint recorded a method-form generator state but the target "
            "accepts no setter for it"
        )
    raise ValueError(f"unknown random source kind in checkpoint: {kind!r}")


def _random_operator_state(operator, *, pending_seed=None):
    """Record how to reproduce an operator's noise stream.

    Seed, stream ID and draw index replay with the same backend and generator.
    Low-level captures may also carry an explicitly requested opaque RNG state.

    Args:
        operator: Object that may hold ``seed``/``draws`` or an ``rng``.
            / 可能持有 ``seed``/``draws`` 或 ``rng`` 的对象。

    Returns:
        A JSON-able dict.
    """
    seed = getattr(operator, "seed", None) if pending_seed is None else pending_seed
    if seed is not None:
        # The stream id is part of the identity: two operators may share a seed and
        # still draw from different streams, and restoring only (seed, draws) would
        # silently put the piston back on the particles' stream.
        # 流标识是身份的一部分：两个算子可以共用 seed 却来自不同流，只恢复 (seed, draws)
        # 会静默把活塞放回粒子的流上。
        return {
            "seed": int(seed),
            "stream_id": int(getattr(operator, "stream_id", 0)),
            "draws": int(getattr(operator, "draws", 0)),
        }
    return {"rng": _rng_state(getattr(operator, "rng", None))}


#: Signature fields a strict capture must freeze.  Anything that changes the
#: trajectory belongs here; the values come from the caller because the checkpoint
#: cannot see the driver's ensemble, propagator or targets.
#: 严格采集必须冻结的签名字段。任何会改变轨迹的东西都属于这里；取值由调用方提供，因为检查点
#: 看不到 driver 的系综、传播子或目标条件。
SIGNATURE_FIELDS = (
    "identity_schema",
    "noise_algorithm",
    "ensemble",
    "bead_count",
    "bead_batch",
    "temperature",
    "dt_ps",
    "propagator",
    "coupling",
    "tau",
    "pilescale",
    "pressure_gpa",
    "tau_p",
    "piston_mass",
    "model_fingerprint",
    "provider",
    "operators",
    "bias",
)

#: Optional provenance fields.  They describe *which objects* the run used (provider
#: weights, operator implementations) rather than its dynamics, so they are captured
#: and compared only when a caller asks for them.  The core signature -- the fields a
#: driver can read directly -- always applies.
#: 可选的 provenance 字段。它们描述运行用了**哪些对象**（provider 权重、算子实现）而不是它的
#: 动力学，因此只在调用方要求时采集与比较。核心签名（driver 能直接读到的字段）始终生效。
PROVENANCE_FIELDS = ("provider", "operators")

#: Fields a strict capture/restore *must* provide, per ensemble.  Comparing only
#: the fields a caller happens to supply is not a signature: omitting a field would
#: skip its comparison and still report success.
#: 严格采集/恢复**必须**提供的字段，按系综区分。只比较调用方恰好提供的字段不构成签名：
#: 少给一项就会跳过该比较却仍报成功。
SIGNATURE_SCHEMA = {
    "nvt": (
        "ensemble",
        "bead_count",
        "temperature",
        "dt_ps",
        "propagator",
        "coupling",
        "tau",
    ),
    "npt": (
        "ensemble",
        "bead_count",
        "temperature",
        "dt_ps",
        "propagator",
        "coupling",
        "tau",
        "pressure_gpa",
        "tau_p",
        "piston_mass",
    ),
}



def compare_bias_signature(expected, actual_parameters):
    """Compare a recorded bias signature with a caller-supplied bias.

    Values are compared by ``repr``, not with a tolerance: two runs whose ``kappa`` differ
    in the last bit are sampling different Hamiltonians, and a tolerance would quietly
    accept that.  The error lists every differing key rather than the first.

    用 ``repr`` 比较而非容差：``kappa`` 最后一位不同的两次运行在采样不同的哈密顿量，容差会
    静默接受。报错列出所有差异键而不是第一个。

    Args:
        expected: The recorded ``bias`` block, or ``None``.
        actual_parameters: ``parameters()`` of the bias the caller passed, or ``None``.

    Returns:
        The bias block to store (``actual_parameters`` normalized).

    Raises:
        ValueError: If one side has a bias and the other does not, or the parameters
            differ in any key.
    """
    if expected is None and actual_parameters is None:
        return None
    if expected is None:
        raise ValueError(
            "the checkpoint carries no bias but a biased ensemble was supplied to the "
            "restore; refusing to silently drop the bias"
        )
    if actual_parameters is None:
        raise ValueError(
            "the checkpoint was captured with a bias but the restore received none; "
            "refusing to resume a different Hamiltonian"
        )

    differences = []

    def walk(path, left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                walk(f"{path}.{key}" if path else key, left.get(key), right.get(key))
            return
        if repr(left) != repr(right):
            differences.append(f"{path}: recorded {left!r} vs supplied {right!r}")

    walk("", expected, actual_parameters)
    if differences:
        raise ValueError(
            "the bias parameters differ from the recorded ones, so this is a different "
            "Hamiltonian:\n  " + "\n  ".join(differences)
        )
    return actual_parameters


def require_signature(signature, ensemble=None):
    """Validate a signature against the required schema for an ensemble.

    Args:
        signature: Caller-supplied signature dict. / 调用方提供的签名字典。
        ensemble: ``"nvt"`` or ``"npt"``; taken from the signature when omitted.
            / 系综；省略时取自签名。

    Returns:
        The normalized signature. / 归一化后的签名。

    Raises:
        ValueError: If the ensemble is unsupported, a required field is missing, or
            the signature carries a field that is not declared to affect the
            trajectory.
    """
    signature = dict(signature or {})
    if ensemble is None:
        ensemble = signature.get("ensemble")
    if ensemble is None:
        raise ValueError("a strict signature must provide 'ensemble'")
    if ensemble not in SIGNATURE_SCHEMA:
        raise ValueError(
            f"no strict signature schema for ensemble {ensemble!r}; supported: "
            f"{sorted(SIGNATURE_SCHEMA)}"
        )
    required = SIGNATURE_SCHEMA[ensemble]
    missing = [field for field in required if field not in signature]
    if missing:
        raise ValueError(
            f"a strict {ensemble.upper()} signature must provide {missing}; "
            "omitting a field would skip its comparison"
        )
    if signature.get("ensemble") != ensemble:
        raise ValueError(
            f"signature says ensemble {signature.get('ensemble')!r} but the strict "
            f"check is for {ensemble!r}"
        )
    unknown = [field for field in signature if field not in SIGNATURE_FIELDS]
    if unknown:
        raise ValueError(
            f"unknown signature field(s) {unknown}; add them to SIGNATURE_FIELDS if "
            "they change the trajectory"
        )
    return dict(signature)


def _clock_snapshot(step, time):
    if not isinstance(step, (int, np.integer)) or isinstance(step, bool) or step < 0:
        raise ValueError(f"checkpoint clock step must be a non-negative int: {step!r}")
    if (not isinstance(time, (float, int, np.floating, np.integer)) or isinstance(time, bool)
            or not math.isfinite(time) or time < 0):
        raise ValueError(f"checkpoint clock time must be finite and nonnegative: {time!r}")
    return {"step": int(step), "time": float(time)}


def _validate_checkpoint_cell(box, pbc):
    """Check the saved topology, including an isolated system with no cell."""
    if box is None:
        if pbc is not None and (np.shape(pbc) != (3,) or np.any(pbc)):
            raise ValueError("checkpoint without a cell requires nonperiodic boundaries")
    elif np.shape(box) != (3, 3):
        raise ValueError("checkpoint state.box must have shape (3, 3)")


def capture(state, extension, *, step, time, thermostat=None, barostat=None,
            extra=None, signature=None):
    """Low-level snapshot: the caller lists every piece itself.

    Prefer :func:`capture_simulation` for a driver, which cannot silently omit a noise
    stream.  This form stays for array snapshots and tests.

    低层快照：由调用方自行列出每一部分。对 driver 请优先用 :func:`capture_simulation`，
    它不会静默漏掉噪声流。本形式保留给数组快照与测试。
    """
    """Collect everything needed to resume this run exactly.
    收集精确续跑所需的全部内容。

    Args:
        state: Simulation state. / 模拟状态。
        extension: Ring-polymer extension. / 环聚合物扩展。
        step: Completed step count. / 已完成步数。
        time: Elapsed time in picoseconds. / 已过时间（ps）。
        thermostat: Operator owning the stochastic source, if any.
            / 拥有随机源的算子（如有）。
        barostat: Operator owning the piston state, if any.
            / 拥有活塞状态的算子（如有）。
        extra: Additional JSON-able metadata. / 额外可 JSON 化的元数据。

    Returns:
        A payload dict of arrays and plain scalars.

    Raises:
        ValueError: If a required field is missing or a value is not finite.
    """
    payload = {
        "version": FORMAT_VERSION,
        "clock": _clock_snapshot(step, time),
        "state": {
            "r": _to_numpy(state.r),
            "p": _to_numpy(state.p),
            "m": _to_numpy(state.m),
            "box": None if state.box is None else _to_numpy(state.box),
            "atomic_number": _to_numpy(state.atomic_number),
            "pbc": None if state.pbc is None else _to_numpy(state.pbc),
        },
        "extension": {
            "bead_r": _to_numpy(extension.bead_r),
            "bead_p": _to_numpy(extension.bead_p),
            "P": int(extension.P),
            "T_ref": float(extension.T_ref),
            "nm_factor": _to_numpy(extension.nm_factor),
            "coupling": str(extension.coupling),
        },
        "signature": require_signature(signature, signature["ensemble"])
        if signature and "ensemble" in signature
        else dict(signature or {}),
        "extra": dict(extra or {}),
    }
    _validate_checkpoint_cell(payload["state"]["box"], payload["state"]["pbc"])
    if thermostat is not None:
        payload["thermostat"] = _random_operator_state(thermostat)
    if barostat is not None:
        payload["barostat"] = {
            **_random_operator_state(barostat),
            "velocity": float(getattr(barostat, "velocity", 0.0)),
            "mass": getattr(barostat, "mass", None),
            "tau_p": float(getattr(barostat, "tau_p", 0.0)),
        }
    for section in ("state", "extension"):
        for name, value in payload[section].items():
            if isinstance(value, np.ndarray) and not np.all(np.isfinite(value)):
                raise ValueError(f"non-finite value in {section}.{name}")
    return payload


def validate(payload, state, extension, *, signature=None, allow_opaque=False,
             compare_fields=None):
    """Check a payload against a target before anything is written.

    Args:
        payload: Output of :func:`capture`. / :func:`capture` 的输出。
        state: Target state. / 目标状态。
        extension: Target extension. / 目标扩展。

    Raises:
        ValueError: On a version, key, shape, dtype or parameter mismatch.
    """
    version = payload.get("version")
    if version not in (_LEGACY_FORMAT_VERSION, FORMAT_VERSION):
        raise ValueError(
            f"checkpoint format {version!r} does not match {FORMAT_VERSION}"
        )
    # The run signature is compared field by field so a mismatch names the cause
    # instead of surfacing later as a divergent trajectory.
    # 运行签名逐字段比较，使不匹配能指出原因，而不是之后表现为轨迹发散。
    recorded_signature = payload.get("signature") or {}
    if not isinstance(recorded_signature, dict):
        raise ValueError("the checkpoint signature must be a dictionary")
    unknown = set(recorded_signature) - set(SIGNATURE_FIELDS)
    if unknown:
        raise ValueError(f"unknown signature field(s) {sorted(unknown)} in PIMD checkpoint")
    if compare_fields is not None:
        compare_fields = set(compare_fields)
        if signature is not None:
            compare_fields.update(("model_fingerprint", "bead_batch"))
        recorded_signature = {
            field: value for field, value in recorded_signature.items()
            if field in compare_fields
        }
        if signature is not None:
            signature = {
                field: value for field, value in signature.items()
                if field in compare_fields
            }
    if signature is not None:
        # Symmetric: a field the checkpoint recorded but the target omits is a
        # bypass, not an omission.  Comparing only the target's keys let a caller
        # drop the model fingerprint and still pass.
        # 对称比较：检查点记录了、而目标省略的字段是绕过而非遗漏。只比较目标给出的键，
        # 会让调用方删掉模型指纹仍通过。
        missing = [field for field in recorded_signature if field not in signature]
        if missing:
            raise ValueError(
                f"the checkpoint recorded {missing} but the target signature omits "
                "them; an identity cannot be dropped by leaving it out"
            )
        for field, current in signature.items():
            if field not in recorded_signature:
                raise ValueError(
                    f"the checkpoint did not freeze {field!r}; a strict restore "
                    "requires the full signature"
                )
            saved = recorded_signature[field]
            if field == "model_fingerprint":
                same = isinstance(saved, str) and bool(saved.strip()) and saved == current
            elif isinstance(current, float) or isinstance(saved, float):
                same = math.isclose(
                    float(saved), float(current), rel_tol=1e-12, abs_tol=0.0
                )
            else:
                same = saved == current
            if not same:
                if field in (*PROVENANCE_FIELDS, "bead_batch") and isinstance(saved, list) and isinstance(current, list):
                    differing = next((i for i, (left, right) in enumerate(zip(saved, current))
                                      if left != right), min(len(saved), len(current)))
                    raise ValueError(
                        f"checkpoint {field} differs at entry {differing}: "
                        f"saved {saved[differing:differing+1]!r}, target {current[differing:differing+1]!r}"
                    )
                raise ValueError(
                    f"checkpoint {field} is {saved!r} but the target is {current!r}; "
                    "a different configuration cannot be resumed"
                )
    for section, required in (
        ("state", _REQUIRED_STATE), ("extension", _REQUIRED_EXTENSION)
    ):
        block = payload.get(section)
        if not isinstance(block, dict):
            raise ValueError(f"checkpoint has no {section!r} section")
        missing = [key for key in required if key not in block]
        if missing:
            raise ValueError(f"{section} is missing {missing}")

    for section, names in (("state", _REQUIRED_STATE),
                           ("extension", ("bead_r", "bead_p", "nm_factor"))):
        for name in names:
            value = payload[section][name]
            if section == "state" and name in ("box", "pbc") and value is None:
                continue
            array = np.asarray(value)
            if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
                raise ValueError(f"non-finite or non-numeric checkpoint {section}.{name}")
    _validate_checkpoint_cell(payload["state"]["box"], payload["state"]["pbc"])

    if int(payload["extension"]["P"]) != int(extension.P):
        raise ValueError(
            f"checkpoint has P={payload['extension']['P']} but the target has "
            f"P={extension.P}; beads cannot be re-interpreted"
        )
    if not math.isclose(
        float(payload["extension"]["T_ref"]), float(extension.T_ref),
        rel_tol=1e-12,
    ):
        raise ValueError(
            "checkpoint T_ref differs from the target; the spring constants would "
            "change under the resumed trajectory"
        )
    if str(payload["extension"]["coupling"]) != str(extension.coupling):
        raise ValueError("checkpoint coupling differs from the target")

    for name in ("r", "p"):
        if payload["state"][name].shape != tuple(getattr(state, name).shape):
            raise ValueError(
                f"state.{name} shape {payload['state'][name].shape} does not match "
                f"{tuple(getattr(state, name).shape)}"
            )
    # The full physical configuration, not just the shapes.  Two states can have
    # identical layouts and describe different systems: masses, species, boundary
    # conditions and the virtual-mass factors all change the physics, and restoring
    # coordinates into a different system produces a plausible-looking run that is
    # not the continuation.
    # 完整物理配置，而不只是形状。两个状态可以布局相同却描述不同体系：质量、物种、边界条件与
    # 虚拟质量因子都会改变物理，把坐标恢复进另一个体系会产出看似合理、却不是延续的运行。
    def _require_equal(field, saved, current, exact=True):
        # ``np.asarray`` on a CuPy array raises rather than converting, the same
        # trap as the capture path; go through ``_to_numpy`` there too.
        # 对 CuPy 数组调用 ``np.asarray`` 会抛异常而不是转换，与采集路径同一个坑；这里也走
        # ``_to_numpy``。
        saved_host = _to_numpy(saved)
        current_host = _to_numpy(current)
        if exact:
            same = np.array_equal(saved_host, current_host)
        else:
            same = np.allclose(saved_host, current_host, rtol=1e-12, atol=0.0)
        if not same:
            raise ValueError(
                f"checkpoint {field} differs from the target; refusing to restore "
                "coordinates into a different physical system"
            )

    _require_equal("mass", payload["state"]["m"], getattr(state, "m"))
    _require_equal(
        "atomic_number",
        payload["state"]["atomic_number"],
        getattr(state, "atomic_number"),
    )
    _require_equal("pbc", payload["state"]["pbc"], getattr(state, "pbc"))
    _require_equal(
        "nm_factor",
        payload["extension"]["nm_factor"],
        getattr(extension, "nm_factor"),
        exact=False,
    )
    for section, name in (("state", "r"), ("state", "p"),
                          ("extension", "bead_r"), ("extension", "bead_p")):
        saved_dtype = np.asarray(payload[section][name]).dtype
        target = getattr(state, name) if section == "state" else getattr(extension, name)
        current_dtype = np.dtype(getattr(target, "dtype", np.float64))
        if saved_dtype != current_dtype:
            raise ValueError(
                f"checkpoint {section}.{name} is {saved_dtype}, the target is "
                f"{current_dtype}; the restored run would change precision"
            )

    # The bead shape is derived from the checkpoint's own P and the target's atom
    # count, not from ``extension.bead_r``: a resume driver has never been
    # initialized, so its bead arrays are still ``None`` and cannot serve as a
    # reference.  Comparing the payload against the declared geometry is the
    # stronger check anyway.
    # bead 形状由检查点自己的 P 与目标的原子数推导，而不是拿 ``extension.bead_r`` 当参照：
    # 续跑 driver 从未初始化，其 bead 数组仍是 ``None``，不能做基准。用声明的几何去校验载荷
    # 反而是更强的检查。
    atoms = int(state.m.shape[0])
    beads = int(extension.P)
    expected = (beads, atoms, 3)
    for name in ("bead_r", "bead_p"):
        recorded = payload["extension"][name].shape
        if recorded != expected:
            raise ValueError(
                f"extension.{name} has shape {recorded}, but P={beads} and "
                f"N={atoms} imply {expected}"
            )


def _check_operator_state(operator, block, allow_opaque=False, *, pending_seed=None):
    """Verify a recorded noise stream can be applied, without applying it.

    Args:
        operator: Target operator. / 目标算子。
        block: Recorded block. / 记录的块。

    Raises:
        ValueError: If the record and the target cannot reproduce the same stream.
    """
    if block is None:
        return

    # The *mode* is part of the identity.  A seeded operator ignores ``self.rng``
    # entirely and draws from (seed, stream, draws), so restoring an opaque
    # generator state into it succeeds and then has no effect -- the next step uses
    # a different stream while the checkpoint looked accepted.
    # 模式本身是身份的一部分。带种子的算子完全忽略 ``self.rng``，改用
    # (seed, stream, draws) 抽样，因此把不透明生成器状态恢复进去会"成功"且毫无作用——
    # 下一步用的仍是另一条流，而检查点看起来被接受了。
    if "seed" not in block and not allow_opaque:
        # Restoring an opaque generator state is only portable on the same backend
        # and the same generator type, which the checkpoint cannot verify.  The
        # supported surface is the seeded one; anything else is refused before a
        # single array is written.
        # 恢复不透明生成器状态只有在同后端、同生成器类型下才可移植，而检查点无法验证这些。
        # 支持面是带种子的那一种；其余在任何数组被写入之前拒绝。
        raise ValueError(
            "this checkpoint records an opaque generator state; the supported "
            "surface is a seeded operator. Pass allow_opaque=True only if you can "
            "guarantee the same backend and generator type"
        )

    target_seed = getattr(operator, "seed", None) if pending_seed is None else pending_seed
    target_seeded = target_seed is not None
    recorded_seeded = "seed" in block
    if target_seeded != recorded_seeded:
        raise ValueError(
            "the checkpoint recorded a "
            f"{'seeded' if recorded_seeded else 'generator-state'} noise source but "
            f"the target operator is {'seeded' if target_seeded else 'unseeded'}; "
            "the random mode cannot be changed by restoring"
        )

    if "seed" in block:
        checked_draws(operator, block, pending_seed)
        return
    rng = getattr(operator, "rng", None)
    if rng is None:
        raise ValueError(
            "the checkpoint records an opaque generator state but the target "
            "operator has no random source to apply it to"
        )

    # Actually try it, then put the generator back.  Checking ``hasattr`` says
    # nothing about whether a PCG64 state can be installed on a Philox generator;
    # that failure used to surface only after the arrays had been written.
    # 真的试一次再放回去。查 ``hasattr`` 完全不能说明 PCG64 的状态能否装到 Philox 上；那个
    # 失败原本要等数组写完才暴露。
    saved = block.get("rng")
    if saved is None:
        return
    previous = _rng_state(rng)
    try:
        _restore_rng_state(rng, saved)
    except Exception as error:
        raise ValueError(
            f"the recorded generator state cannot be applied to "
            f"{type(rng).__name__}: {error}"
        ) from error
    finally:
        if previous is not None:
            try:
                _restore_rng_state(rng, previous)
            except Exception as error:
                # A failed rollback leaves the operator in an unknown state.  Saying
                # nothing would let a caller continue from it; raise a distinct
                # error so the failure cannot be mistaken for a clean refusal.
                # 回滚失败会让算子处于未知状态。静默会让调用方从它继续；抛出独立错误，使这个失败
                # 不会被误认为一次干净的拒绝。
                raise ValueError(
                    "the recorded generator state could not be applied and the "
                    "operator could not be rolled back; this driver must be "
                    "discarded, not resumed"
                ) from error


def _apply_operator_state(operator, block):
    """Restore a recorded noise stream onto ``operator``.

    Args:
        operator: Target operator. / 目标算子。
        block: Output of :func:`_random_operator_state`. / :func:`_random_operator_state`
            的输出。

    Raises:
        ValueError: If the operator was recorded with a seed but has none now, or
            if the recorded generator state cannot be applied.
    """
    if block is None:
        return
    if "seed" in block:
        operator.draws = int(block["draws"])
        return
    _restore_rng_state(getattr(operator, "rng", None), block.get("rng"))


def restore(payload, state, extension, *, thermostat=None, barostat=None,
            signature=None, allow_opaque=False, compare_fields=None):
    """Validate, then write the payload into ``state`` and ``extension``.

    Args:
        payload: Output of :func:`capture`. / :func:`capture` 的输出。
        state: Target state. / 目标状态。
        extension: Target extension. / 目标扩展。
        thermostat: Operator whose random source should be restored.
            / 需要恢复随机源的算子。
        barostat: Operator whose piston state should be restored.
            / 需要恢复活塞状态的算子。

    Returns:
        The restored clock ``{"step": int, "time": float}``.

    Raises:
        ValueError: Propagated from :func:`validate`; nothing is written then.
    """
    if "operator_state" in payload:
        raise ValueError("a driver checkpoint requires restore_simulation to bind its operator slots")
    operator_states = [
        (operator, payload[name], name == "barostat")
        for name, operator in (("thermostat", thermostat), ("barostat", barostat))
        if operator is not None and name in payload
    ]
    return _restore_snapshot(
        payload, state, extension, operator_states, signature=signature,
        allow_opaque=allow_opaque, compare_fields=compare_fields,
    )


def _restore_snapshot(payload, state, extension, operator_states, *, signature,
                      allow_opaque=False, compare_fields=None, simulation=None,
                      noise_plan=None):
    validate(
        payload, state, extension,
        signature=signature, allow_opaque=allow_opaque,
        compare_fields=compare_fields,
    )

    # Everything that can still fail is checked *before* the first write.  The
    # earlier version wrote the arrays and only then discovered a seed mismatch, so
    # a failure left a half-restored state that a caller could resume from.
    # 所有仍可能失败的检查都在第一次写入之前完成。早先的版本先写数组、之后才发现 seed 不匹配，
    # 于是失败会留下半恢复状态，调用方还能从它继续跑。
    clock = payload.get("clock")
    if not isinstance(clock, dict):
        raise ValueError("checkpoint clock must contain a step and time")
    restored_clock = _clock_snapshot(clock.get("step"), clock.get("time"))
    step, time = restored_clock["step"], restored_clock["time"]

    conditions = None
    if simulation is not None and type(getattr(simulation, "ensemble", None)) in _ENSEMBLE_STEPS:
        conditions = _checkpoint_conditions(simulation, step, time)
        saved = payload["state"]
        # An uninitialized target may still have a placeholder box. Check the geometry
        # the next integration step will actually use, after target topology validation.
        cell = saved["box"]
        volume = 0.0 if cell is None else abs(np.linalg.det(cell))
        geometry = SimpleNamespace(pbc=saved["pbc"], volume=volume)
        simulation.ensemble.check_preconditions(geometry, conditions)

    pending_seeds, bind_noise = noise_plan if noise_plan is not None else ({}, None)
    prepared_operators = []
    for operator, block, is_barostat in operator_states:
        if not isinstance(block, dict):
            raise ValueError("the checkpoint noise state must be a dictionary")
        _check_operator_state(
            operator, block, allow_opaque=allow_opaque,
            pending_seed=pending_seeds.get(id(operator)),
        )
        piston = _prepare_barostat_state(block) if is_barostat else None
        if piston is not None and simulation is not None:
            if type(operator) is BZPBarostatOUOp and piston["tau_p"] != operator.tau_p:
                raise ValueError("the recorded BZP tau_p differs from the target")
            if signature is not None and piston["mass"] is not None and "piston_mass" in signature:
                if not math.isclose(piston["mass"], signature["piston_mass"], rel_tol=1e-12):
                    raise ValueError("the recorded BZP mass differs from the target")
        prepared_operators.append((operator, block, piston))

    # Only past this point is anything mutated.  The payload is stored as plain
    # numpy for portability, so it has to be moved back onto whatever array module
    # the target uses -- writing numpy into a CuPy state would produce a state that
    # looks restored and fails at the first kernel.
    # 只有越过这里才会改动任何东西。载荷为可移植性以纯 numpy 保存，必须搬回目标所用的数组
    # 模块——把 numpy 写进 CuPy 状态会得到一个"看起来恢复了"却在第一次 kernel 就失败的状态。
    xp = _array_module(state.r, state.p)
    # Copies, not views.  ``asarray`` on a NumPy payload returns the payload's own
    # buffer, so two targets restored from one checkpoint shared memory with each
    # other and with the payload: writing to one silently changed the others.
    # 复制而非视图。NumPy 载荷上的 ``asarray`` 返回载荷自己的缓冲区，于是从同一检查点恢复的
    # 两个目标彼此、以及与载荷共享内存：改一个会静默改掉其它。
    def _owned(values):
        return xp.array(xp.asarray(values), copy=True)

    r, p = (_owned(payload["state"][name]) for name in ("r", "p"))
    cell = payload["state"]["box"]
    box = None if cell is None else _owned(cell)
    bead_r, bead_p = (_owned(payload["extension"][name]) for name in ("bead_r", "bead_p"))
    if simulation is not None and type(getattr(simulation, "ensemble", None)) in _ENSEMBLE_STEPS:
        from copy import copy
        # Validate in the target array backend using the same centroid reductions as
        # step(). The staging extension references only the newly owned bead buffers.
        staged = copy(extension)
        staged.bead_r, staged.bead_p = bead_r, bead_p
        frame = SimpleNamespace(r=r, p=p, get_extension=lambda *args, **kwargs: staged)
        simulation.ensemble._require_consistent_entry(frame)
    try:
        if bind_noise is not None:
            bind_noise()
        state.r, state.p, state.box = r, p, box
        extension.bead_r, extension.bead_p = bead_r, bead_p
        extension.sync_from_beads(state)
        for operator, block, piston in prepared_operators:
            if simulation is not None and type(operator) in (PILELangevinOp, BZPBarostatOUOp):
                operator.load_state_dict(block, state, conditions)
            else:
                _apply_operator_state(operator, block)
                if piston is not None:
                    operator.velocity = piston["velocity"]
                    if piston["mass"] is not None:
                        operator.mass = piston["mass"]
        if simulation is not None:
            simulation.step_count, simulation.time = step, float(time)
            invalidate = getattr(simulation, "invalidate_caches", None)
            if callable(invalidate):
                invalidate()
    except BaseException:
        if simulation is not None:
            simulation._failed = True
        raise
    return restored_clock


def save(payload, directory):
    """Publish the NPZ and JSON together in ``checkpoint.snapshot``.

    Each save stages its own pair. Renaming the filled directory publishes both
    files at once and leaves a failed attempt safe to retry.

    Args:
        payload: Output of :func:`capture`. / :func:`capture` 的输出。
        directory: Target directory. / 目标目录。

    Raises:
        FileExistsError: If the directory already holds a checkpoint.
    """
    arrays, meta = {}, {
        "version": payload.get("version", FORMAT_VERSION),
        "clock": payload["clock"],
        # The signature is the run's identity; dropping it on the way to disk made
        # a strict restore fail with "the checkpoint did not freeze ..." even though
        # capture had recorded it.
        # 签名是运行身份；写盘时丢掉它，会让严格恢复报"检查点未冻结…"，尽管采集时确实记了。
        "signature": payload.get("signature", {}),
    }
    for section in ("state", "extension"):
        meta[section] = {}
        for name, value in payload[section].items():
            if isinstance(value, np.ndarray):
                arrays[f"{section}__{name}"] = value
            else:
                meta[section][name] = value
    # The operator blocks carry either a counter (``seed``/``draws``) or an opaque
    # generator state.  Only the latter needs the array workaround, and treating the
    # whole block uniformly used to drop the counter on the floor -- the checkpoint
    # then restored no noise state at all, and the resumed run silently diverged.
    # 算子块要么带计数器（``seed``/``draws``），要么带不透明生成器状态。只有后者需要数组
    # 变通；早先统一处理整块会把计数器丢掉——检查点因此完全没有恢复噪声状态，续跑静默发散。
    for section in ("thermostat", "barostat"):
        if section not in payload:
            continue
        block = dict(payload[section])
        rng = block.pop("rng", None)
        meta[section] = block
        if rng is None:
            continue
        if rng["kind"] == "property":
            meta[f"{section}_rng"] = rng
        else:
            meta[f"{section}_rng_kind"] = rng["kind"]
            arrays[f"{section}_rng"] = np.asarray(rng["state"], dtype=object)
    meta["extra"] = payload.get("extra", {})
    if "operator_state" in payload:
        meta["operator_state"] = payload["operator_state"]

    _publish_checkpoint(Path(directory).absolute(), arrays, meta)


def _sync_directory_if_supported(path):
    """Persist directory entries where the platform and filesystem allow it."""
    flag = getattr(os, "O_DIRECTORY", None)
    if flag is None:
        return
    try:
        descriptor = os.open(path, os.O_RDONLY | flag)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EBADF, errno.EINVAL, errno.ENOSYS,
                               errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM):
            raise


def _publish_checkpoint(directory, arrays, meta):
    snapshot = directory / _SNAPSHOT_DIRECTORY
    reserved = (snapshot, directory / "checkpoint.npz", directory / "checkpoint.json")
    collision = FileExistsError(
        f"{directory} already holds a checkpoint entry; use a fresh directory"
    )
    if any(os.path.lexists(path) for path in reserved):
        raise collision

    missing_directories = []
    for path in (directory, *directory.parents):
        if path.is_dir():
            break
        missing_directories.append(path)
    directory.mkdir(parents=True, exist_ok=True)
    for path in reversed(missing_directories):
        _sync_directory_if_supported(path.parent)

    with tempfile.TemporaryDirectory(prefix=".pimd-checkpoint-", dir=directory) as temporary:
        stage = Path(temporary)
        stage_npz = stage / "checkpoint.npz"
        with stage_npz.open("wb") as output:
            np.savez_compressed(output, **arrays)
            output.flush()
            os.fsync(output.fileno())
        meta["npz_sha256"] = hashlib.sha256(stage_npz.read_bytes()).hexdigest()
        with (stage / "checkpoint.json").open("w", encoding="utf-8") as output:
            output.write(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n")
            output.flush()
            os.fsync(output.fileno())
        _sync_directory_if_supported(stage)
        if any(os.path.lexists(path) for path in reserved):
            raise collision
        try:
            # A racing writer can only publish a nonempty directory, which another
            # directory rename cannot replace.
            os.rename(stage, snapshot)
        except OSError as error:
            if os.path.lexists(snapshot):
                raise collision from error
            raise
        _sync_directory_if_supported(directory)


def load(directory):
    """Read a published snapshot or a legacy top-level file pair.

    Args:
        directory: Directory holding the checkpoint. / 含检查点的目录。

    Returns:
        The payload dict, in the same shape :func:`capture` produced.

    Raises:
        FileNotFoundError: If the directory holds no checkpoint.
    """
    directory = Path(directory)
    snapshot = directory / _SNAPSHOT_DIRECTORY
    if (directory / "checkpoint.json").is_file():
        snapshot = directory
    npz_path = snapshot / "checkpoint.npz"
    meta_path = snapshot / "checkpoint.json"
    if not npz_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"{directory} holds no checkpoint")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_digest = meta.get("npz_sha256")
    npz_bytes = npz_path.read_bytes()
    actual_digest = hashlib.sha256(npz_bytes).hexdigest()
    if not expected_digest or expected_digest != actual_digest:
        raise ValueError(
            "checkpoint.json and checkpoint.npz do not belong to the same snapshot"
        )
    payload = {
        "version": meta["version"],
        "clock": meta["clock"],
        "state": dict(meta["state"]),
        "extension": dict(meta["extension"]),
        "signature": meta.get("signature", {}),
        "extra": meta.get("extra", {}),
    }
    if "operator_state" in meta:
        payload["operator_state"] = meta["operator_state"]
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as arrays:
        for key in arrays.files:
            if key.endswith("_rng"):
                continue
            section, name = key.split("__", 1)
            payload[section][name] = arrays[key]
    for section in ("thermostat", "barostat"):
        if section in meta:
            payload[section] = dict(meta[section])
        if f"{section}_rng" in meta:
            payload.setdefault(section, {})["rng"] = meta[f"{section}_rng"]
    return payload


# Public aliases: the module's verbs read better at a call site than as bare noun
# functions, and the driver-level entry points get a stable name to import.
# 公开别名：调用点读起来更顺，也给 driver 层一个稳定的导入名。
capture_checkpoint = capture
restore_checkpoint = restore
save_checkpoint = save
load_checkpoint = load


def _registered_noise(ensemble, pending_seeds=()):
    """Describe the actual built-in slots and collect each noise owner once."""
    kind = type(ensemble)
    if kind not in _ENSEMBLE_STEPS:
        raise ValueError("checkpointing supports only bare PIMDNVT and BZP PIMDNPT")
    if getattr(ensemble.step, "__func__", None) is not _ENSEMBLE_STEPS[kind]:
        raise ValueError("the ensemble overrides step(); its operator topology is unknown")

    layout, noise_slots = [], []
    piston = getattr(ensemble, "barostat", None) if kind is PIMDNPT else None
    for index, entry in enumerate(ensemble.op_list):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"invalid PIMD operator slot {index}")
        op, coefficient = entry
        operator_type = type(op)
        methods = _checkpoint_operator_methods(op)
        if not methods or not _uses_original_checkpoint_methods(op, methods):
            raise ValueError(f"unsupported PIMD operator at slot {index}: {operator_type.__name__}")
        coefficient = float(coefficient)
        if not math.isfinite(coefficient):
            raise ValueError(f"non-finite time coefficient in PIMD operator slot {index}")

        configuration = {}
        if operator_type is PILELangevinOp:
            configuration = {"tau": float(op.tau), "pilescale": float(op.pilescale)}
        elif operator_type is ModePropagationOp:
            configuration = {"kind": op.kind}
        elif operator_type is BZPBarostatOUOp:
            if op is not piston:
                raise ValueError("BZP checkpointing requires a single shared, registered piston")
            configuration = {"tau_p": float(op.tau_p)}
        elif operator_type in (BZPBarostatKickOp, BZPCentroidCellOp):
            if piston is None or op.barostat is not piston:
                raise ValueError(f"BZP operator slot {index} does not use the registered piston")
            if operator_type is BZPBarostatKickOp:
                configuration = {"pressure": float(op.pressure)}
        layout.append([operator_type.__name__, coefficient, configuration])

        if operator_type in (PILELangevinOp, BZPBarostatOUOp):
            if op.seed is None and id(op) not in pending_seeds:
                raise ValueError(
                    f"{operator_type.__name__} at slot {index} uses an opaque random source; "
                    "construct the operator with seed=<int>"
                )
            noise_slots.append((index, op))

    streams = _component_slots(noise_slots)
    if not any(type(op) is PILELangevinOp for _, op in streams):
        raise ValueError("the driver has no registered PILE thermostat")
    if kind is PIMDNPT and not any(op is piston for _, op in streams):
        raise ValueError("the BZP piston is absent from the registered operator slots")
    return layout, streams


def _capture_noise(layout, streams, pending_seeds, state, conditions):
    records = [
        {"slots": slots, "state": operator.state_dict(
            state, conditions, pending_seed=pending_seeds.get(id(operator)))}
        for slots, operator in streams
    ]
    return {"layout": layout, "streams": records}


def _check_explicit_operator(name, operator, active):
    if operator is not None and not any(operator is candidate for candidate in active):
        raise ValueError(f"the supplied {name} is not the operator this driver runs")


def _legacy_noise_states(payload, ensemble, layout, streams, thermostat, barostat):
    """Bind old named blocks only when the driver has the canonical alias layout."""
    actual = {name: getattr(ensemble, name, None) for name in ("thermostat", "barostat")}
    if layout is not None:
        canonical = _LEGACY_SLOTS[type(ensemble)]
        operators = [op for op, _ in ensemble.op_list]
        if (tuple(map(type, operators)) != canonical
                or any(coefficient != 0.5 for _, coefficient in ensemble.op_list)
                or len({op.kind for op in operators if type(op) is ModePropagationOp}) != 1
                or any(op.pressure != ensemble.pressure
                       for op in operators if type(op) is BZPBarostatKickOp)):
            raise ValueError("legacy checkpoint requires the canonical PIMD operator slots and aliases")
        for _, op in streams:
            name = "barostat" if type(op) is BZPBarostatOUOp else "thermostat"
            if op is not actual[name]:
                raise ValueError("legacy checkpoint requires the canonical PIMD noise aliases")
        if type(ensemble) is PIMDNVT:
            actual["barostat"] = None

    states = []
    for name, given in (("thermostat", thermostat), ("barostat", barostat)):
        operator = actual[name]
        _check_explicit_operator(name, given, (operator,))
        if operator is not None:
            if name not in payload:
                raise ValueError(f"the driver has a {name} but the checkpoint recorded no state for it")
            block = payload[name]
            if layout is not None and payload.get("version") == _LEGACY_FORMAT_VERSION:
                # Canonical legacy dynamics invokes each named stream twice per step.
                # A smaller counter cannot describe an uninterrupted shared stream.
                steps = (payload.get("clock") or {}).get("step")
                draws = block.get("draws") if isinstance(block, dict) else None
                if type(steps) is int and type(draws) is int and draws < 2 * steps:
                    raise ValueError(f"the legacy {name} counter does not cover both operator slots")
            states.append((operator, block, name == "barostat"))
        elif name in payload:
            raise ValueError(f"the checkpoint recorded a {name} but the driver has none")
    return states


def _match_noise(payload, ensemble, layout, streams, thermostat, barostat):
    if "operator_state" not in payload:
        return _legacy_noise_states(payload, ensemble, layout, streams, thermostat, barostat)
    if layout is None or payload.get("version") != FORMAT_VERSION:
        raise ValueError("the checkpoint operator state requires a supported driver and format")

    saved = payload["operator_state"]
    if not isinstance(saved, dict) or saved.get("layout") != layout:
        raise ValueError("PIMD checkpoint operator layout differs from the target")
    records = saved.get("streams")
    if not isinstance(records, list) or len(records) != len(streams):
        raise ValueError("PIMD checkpoint noise stream count differs from the target aliases")

    _check_explicit_operator("thermostat", thermostat,
                             (op for _, op in streams if type(op) is PILELangevinOp))
    _check_explicit_operator("barostat", barostat,
                             (op for _, op in streams if type(op) is BZPBarostatOUOp))
    states = []
    for record, (slots, operator) in zip(records, streams):
        if not isinstance(record, dict) or record.get("slots") != slots:
            raise ValueError("PIMD checkpoint noise slots or aliases differ from the target")
        block = record.get("state")
        is_barostat = type(operator) is BZPBarostatOUOp
        fields = {"seed", "stream_id", "draws"}
        if is_barostat:
            fields.update(("velocity", "mass", "tau_p"))
        if not isinstance(block, dict) or block.keys() != fields:
            raise ValueError(f"incomplete PIMD checkpoint noise state for slots {slots}")
        states.append((operator, block, is_barostat))
    return states


def _model_argument(model_fingerprint, signature):
    legacy = (signature or {}).get("model_fingerprint")
    if model_fingerprint is None:
        model_fingerprint = legacy
    elif legacy is not None and str(model_fingerprint) != str(legacy):
        raise ValueError("model_fingerprint disagrees with the explicit signature")
    if model_fingerprint is None:
        return None
    model_fingerprint = str(model_fingerprint)
    if not model_fingerprint.strip():
        raise ValueError("model_fingerprint must be a nonempty model identity")
    return model_fingerprint


def _checkpoint_conditions(simulation, step, time):
    context = simulation.context
    resolver = getattr(context, "resolve", None)
    return resolver(step=step, time=time) if callable(resolver) else context


def _require_checkpoint_boundary(simulation):
    if getattr(simulation, "_failed", False):
        raise ValueError("the driver has failed and may hold a half step")
    if getattr(simulation, "_state_update_depth", 0):
        raise ValueError("PIMD checkpointing requires a completed initialization or step boundary")


def capture_simulation(simulation, *, signature=None, model_fingerprint=None,
                       require_weights=False, provenance=False):
    """Capture a checkpoint from a driver, without hand-listing its parts.

    The low-level :func:`capture` asks the caller to pass the state, the extension,
    the clock and each random operator.  Forgetting one produced a payload that only
    failed at restore time -- the checkpoint looked complete.  This mirrors
    :func:`restore_simulation`: it reads those pieces from the driver itself, so a
    payload built here always carries the noise streams the driver actually runs.

    低层 :func:`capture` 要求调用方逐个传入 state、extension、时钟与每个随机算子。漏一个就会
    产出只在恢复时才失败的载荷——而检查点看起来是完整的。本函数与 :func:`restore_simulation`
    对称：从 driver 自身读取这些部件，因此这里产出的载荷必然带有 driver 实际运行的噪声流。

    Args:
        simulation: Driver that has finished the steps being checkpointed.
            / 已完成待存步数的 driver。
        signature: Optional run signature; derived from the driver when omitted.
            / 可选运行签名；省略时从 driver 派生。
        model_fingerprint: Optional caller-supplied artifact identity.
            / 可选的外部 artifact 身份。
        require_weights: Demand a weight or declared-parameter identity from the
            provider. / 要求 provider 提供权重或声明参数身份。

    Returns:
        The checkpoint payload. / 检查点载荷。

    Raises:
        ValueError: If the driver has no ring-polymer extension, or the signature
            cannot be built.
    """
    from ...state import RingPolymerExtension
    from .signature import build_signature, require_supported_components

    _require_checkpoint_boundary(simulation)

    state = simulation.state
    getter = getattr(state, "get_extension", None)
    extension = (
        getter(RingPolymerExtension.descriptor, required=False)
        if callable(getter) else None
    )
    if extension is None:
        raise ValueError(
            "the driver state has no ring-polymer extension; there is nothing to "
            "checkpoint"
        )

    require_supported_components(simulation)
    planner = getattr(simulation, "_plan_trajectory_noise", None)
    pending_seeds, _ = planner() if planner is not None else ({}, None)
    layout, streams = _registered_noise(getattr(simulation, "ensemble", None), pending_seeds)
    conditions = _checkpoint_conditions(simulation, simulation.step_count, simulation.time)
    simulation.ensemble.check_preconditions(state, conditions)
    simulation.ensemble._require_consistent_entry(state)
    operator_state = _capture_noise(layout, streams, pending_seeds, state, conditions)
    model_fingerprint = _model_argument(model_fingerprint, signature)
    if signature is not None:
        unknown = set(signature) - set(SIGNATURE_FIELDS)
        if unknown:
            raise ValueError(f"unknown explicit signature field(s) {sorted(unknown)}")
        provenance = provenance or any(field in signature for field in PROVENANCE_FIELDS)
    derived = build_signature(
        simulation, model_fingerprint=model_fingerprint,
        require_weights=require_weights, provenance=provenance,
    )
    if signature is not None:
        for key in signature:
            if key == "model_fingerprint":
                continue
            value = derived.get(key)
            if key not in derived or signature[key] != value:
                raise ValueError(
                    f"explicit signature field {key!r}={signature[key]!r} disagrees "
                    f"with driver value {value!r}"
                )
    payload = capture(
        state, extension,
        step=simulation.step_count, time=simulation.time,
        signature=derived,
    )
    payload["operator_state"] = operator_state
    return payload


def restore_simulation(payload, simulation, *, thermostat=None, barostat=None,
                       signature=None, allow_opaque=False, strict=True,
                       provenance=False, model_fingerprint=None):
    """Restore a checkpoint into a ``Simulation``, clock included.

    Restoring the arrays and *returning* the clock is not the same as resuming: a
    driver that keeps ``step_count`` at zero looks correct in bead space and
    silently breaks every time-dependent feature -- temperature ramps, observer
    cadence, output cadence.

    恢复数组并**返回**时钟并不等于续跑：driver 的 ``step_count`` 停在零时，bead 空间看起来
    正确，而所有依赖时间的功能（温度 ramp、observer 节奏、输出节奏）都会静默出错。

    Args:
        payload: Output of :func:`capture`. / :func:`capture` 的输出。
        simulation: ``Simulation``-like object with ``state``, ``step_count``,
            ``time`` and optionally ``invalidate_caches``.
            / 具有 ``state``、``step_count``、``time`` 及可选 ``invalidate_caches``
            的对象。
        thermostat: Operator whose noise stream should be restored.
            / 需要恢复噪声流的算子。
        barostat: Operator whose piston state should be restored.
            / 需要恢复活塞状态的算子。
        model_fingerprint: Identity of the live target model. A stamped strict
            checkpoint needs this value or a matching provider ``model_fingerprint``.

    Returns:
        The restored clock dict.

    Raises:
        ValueError: If the simulation's state has no ring-polymer extension, or
            propagated from :func:`restore`.
    """
    from ...state import RingPolymerExtension
    from .signature import (
        _IDENTITY_SCHEMA,
        _build_signature,
        _checkpoint_temperature,
        _find_bias,
        _live_model_fingerprint,
        require_supported_components,
    )

    _require_checkpoint_boundary(simulation)
    require_supported_components(simulation)

    state = simulation.state
    getter = getattr(state, "get_extension", None)
    extension = getter(RingPolymerExtension.descriptor, required=False) \
        if callable(getter) else None
    if extension is None:
        raise ValueError(
            "the simulation state has no ring-polymer extension; this checkpoint "
            "cannot be applied to it"
        )

    # The bias is part of the Hamiltonian.  Route B restores it by having the caller
    # rebuild the object and passing it in; the engine only compares parameters, so it
    # never instantiates a class chosen by a checkpoint.
    # 偏置是哈密顿量的一部分。方案乙让调用方重建对象并传入；引擎只比较参数，因此绝不会去
    # 实例化一个由检查点指定的类。
    payload_signature = payload.get("signature") or {}
    if not isinstance(payload_signature, dict):
        raise ValueError("the checkpoint signature must be a dictionary")
    recorded_bias = payload_signature.get("bias")
    ensemble = getattr(simulation, "ensemble", None)
    supplied_bias = _find_bias(getattr(ensemble, "force_evaluator", None))
    supplied_parameters = None
    if supplied_bias is not None:
        parameters = getattr(supplied_bias, "parameters", None)
        if callable(parameters):
            supplied_parameters = parameters()
    compare_bias_signature(recorded_bias, supplied_parameters)

    # A fresh driver that still carries initializers will run them on the next
    # step, because ``_initialized`` is False -- re-drawing the beads and silently
    # overwriting everything just restored.  Refuse rather than flip the flag: the
    # initializer is not the only component with a lifecycle.
    # 仍带初始化器的 fresh driver 会在下一步重跑它们（``_initialized`` 为 False）——重抽 bead
    # 并静默覆盖刚恢复的一切。拒绝而不是去翻那个标志位：初始化器不是唯一有生命周期的组件。
    if not getattr(simulation, "_initialized", True):
        initializer = getattr(simulation, "initializer", None)
        if initializer:
            raise ValueError(
                "this Simulation is not initialized and still carries "
                f"{len(initializer)} initializer(s); the next step would re-draw the "
                "beads and overwrite the restored state. Construct the resume driver "
                "with initializer=[] and restore into it."
            )

    if allow_opaque:
        raise ValueError(
            "the supported surface is a seeded noise source; an opaque generator "
            "state is refused"
        )
    layout, streams = None, ()
    noise_plan = None
    if any(hasattr(ensemble, name) for name in ("op_list", "step", "barostat_op")):
        planner = getattr(simulation, "_plan_trajectory_noise", None)
        noise_plan = planner() if planner is not None else ({}, None)
        layout, streams = _registered_noise(ensemble, noise_plan[0])
        if not strict:
            _checkpoint_temperature(simulation.context, extension)
    operator_states = _match_noise(payload, ensemble, layout, streams, thermostat, barostat)
    compare_fields = None
    if strict:
        artifact = _model_argument(model_fingerprint, signature)
        if artifact is None and "model_fingerprint" in payload_signature:
            artifact = _live_model_fingerprint(ensemble)
            if artifact is None:
                raise ValueError(
                    "the checkpoint recorded a model_fingerprint; provide the live target "
                    "model_fingerprint or use providers that report a matching fingerprint"
                )
        schema = payload_signature.get("identity_schema")
        if schema is not None and schema != _IDENTITY_SCHEMA:
            raise ValueError(f"unknown PIMD checkpoint identity schema {schema!r}")
        legacy = schema is None
        if legacy and "noise_algorithm" in payload_signature:
            raise ValueError("checkpoint noise_algorithm is missing its identity schema")
        verify_provenance = provenance or any(key in payload_signature for key in PROVENANCE_FIELDS)
        # Older batched snapshots could record these limits in the provider digest.
        batch_in_provider_identity = (schema == _IDENTITY_SCHEMA and "provider" in payload_signature
                                      and "bead_batch" not in payload_signature)
        signature = require_signature(_build_signature(
            simulation, model_fingerprint=artifact, provenance=verify_provenance,
            require_weights=False, legacy=legacy, batch_in_provider_identity=batch_in_provider_identity,
        ))
        compare_fields = set(signature)
    else:
        signature = None

    return _restore_snapshot(
        payload, state, extension, operator_states, signature=signature,
        compare_fields=compare_fields, simulation=simulation, noise_plan=noise_plan,
    )


restore_simulation_checkpoint = restore_simulation
capture_simulation_checkpoint = capture_simulation
