"""Paired full-step restart for the supported PyDyn ensembles, outside its core.

Never loads arbitrary Python objects. A generation is visible only after its
checksum manifest is published. Old generations are intentionally retained.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import uuid
from collections.abc import Mapping

import cupy as cp
import numpy as np
import torch

from pydyn.state import State, NHThermostatExtension, MTTKBarostatExtension
from pydyn._checkpoint_callbacks import callbacks
from pydyn._driver_checkpoint import stage_core
from pydyn.checkpoint import restore_component_state
from pydyn.dynamics.checkpoint import collect_md_state, restore_md_state, stage_md_state
from pydyn.observers import initialize_observers


_EXTENSIONS = {"nh_thermostat": NHThermostatExtension, "mttk_barostat": MTTKBarostatExtension}
_STATE_FIELDS = ("r", "p", "m", "box", "atomic_number", "pbc")


def _cpu(value):
    if isinstance(value, cp.ndarray):
        return torch.from_numpy(cp.asnumpy(value).copy())
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def _arrays(value, convert):
    if isinstance(value, torch.Tensor):
        return convert(value.numpy())
    if isinstance(value, dict):
        return {key: _arrays(item, convert) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_arrays(item, convert) for item in value)
    return value


def _describe(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (cp.ndarray, np.ndarray)):
        return _cpu(value).tolist()
    if isinstance(value, Mapping):
        return {str(key): _describe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_describe(item) for item in value]
    module = type(value).__module__
    if not module.startswith("pydyn.") or not hasattr(value, "__dict__"):
        raise TypeError(f"Unsupported restart configuration: {type(value).__name__}")
    return {"type": module + "." + type(value).__qualname__,
            "parameters": {key: _describe(item) for key, item in vars(value).items()
                           if key not in ("force_evaluator", "op_list", "_force_plan", "_force_plan_signature")}}


def _force_routes(sim):
    from pydyn.forces.composite import LinearCombinationForceModel
    from .pydyn import PyGASForceModel, _RoutedForceModel
    def provider(model):
        descriptor = {"type": type(model).__module__ + "." + type(model).__qualname__}
        if isinstance(model, LinearCombinationForceModel):
            descriptor["components"] = [[name, provider(item), model.weights[name]]
                                        for name, item in model.components.items()]
        elif isinstance(model, PyGASForceModel):
            descriptor["fingerprint"] = model.runtime.fingerprint
        elif isinstance(model, _RoutedForceModel):
            descriptor["routes"] = [[prop, provider(model.evaluator.registry.model_for(prop))]
                                    for prop in model.implemented_properties]
        return descriptor
    routes = []
    for op, _ in sim.ensemble.op_list:
        evaluator = getattr(op, "force_evaluator", None)
        routes.append([[prop, provider(evaluator.registry.model_for(prop))]
                       for prop in getattr(op, "required_properties", ())]
                      if evaluator is not None else [])
    return routes


def _signature(sim, physical_id, *, include_routing=True):
    if not isinstance(physical_id, str) or not physical_id:
        raise ValueError("physical_id must identify the physical potential and its parameters/hash")
    result = {"physical_id": physical_id, "dt": sim.dt,
              "ensemble": _describe(sim.ensemble), "context": _describe(sim.context),
              "operators": [[_describe(op), fraction] for op, fraction in sim.ensemble.op_list]}
    if include_routing:
        result["force_routes"] = _force_routes(sim)
    return result


def _digest(path):
    with path.open("rb") as handle:
        result = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def save_checkpoint(sim, bias, path, *, physical_id):
    """Save a pair at a complete step; path names the published JSON manifest."""
    if bias._sim is not sim or not sim._initialized or sim._failed or bias._failed or bias._active or bias._pending is not None:
        raise RuntimeError("Checkpoint requires an initialized, successful complete MD step")
    target = Path(path).resolve()
    sim._save_or_defer(_save_pair, sim, bias, target, physical_id)
    return target


def _stage_pair(sim, bias, md, sampling):
    """Read both files before publishing a manifest or changing a trajectory."""
    core = stage_core(sim.state, _arrays(md["state"], np.asarray))
    progress = _arrays(md["progress"], np.asarray)
    staged = stage_md_state(sim, md["step"], core, progress)
    bias._check_geometry(State(**core))
    bias.runtime._stage_checkpoint(sampling)
    return core, progress, staged


def _check_paired_callbacks(sim):
    """Neither paired MD version records observer-owned callback history."""
    layout, _ = callbacks(sim)
    if layout:
        first = layout[0]
        raise ValueError(
            "Paired checkpoints cannot save or restore stateful callback "
            f"{first['type']} at observer slot {first['slots'][0][0]}. "
            "Use a complete NPZ from sim.save_checkpoint() and sim.restore_checkpoint()."
        )


def _save_pair(sim, bias, target, physical_id):
    _check_paired_callbacks(sim)
    if sim.step_count != bias.runtime.last_step:
        raise ValueError("Cannot checkpoint mismatched MD/sampling clocks")
    bias._assert_geometry(sim.state)
    signature = _signature(sim, physical_id)
    for name, extension in sim.state.iter_extensions():
        if name not in _EXTENSIONS or type(extension) is not _EXTENSIONS[name]:
            raise TypeError(f"Exact restart does not support extension {name}")
    # Extension state has one owner in the MD component payload.
    md = {"schema": "pydyn-pygas-md-v2", "signature": signature,
          "step": sim.step_count, "progress": _cpu(collect_md_state(sim)),
          "state": {key: _cpu(getattr(sim.state, key)) for key in _STATE_FIELDS}}
    target.parent.mkdir(parents=True, exist_ok=True)
    generation = target.parent / (target.stem + "." + uuid.uuid4().hex)
    generation.mkdir()
    md_path, bias_path = generation / "md.pt", generation / "sampling.pt"
    for data, file in ((md, md_path), (bias.runtime.state_dict(), bias_path)):
        with file.open("wb") as handle:
            torch.save(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
    # Exercise the same reader before the manifest can name this generation.
    saved = torch.load(md_path, map_location="cpu", weights_only=True)
    sampling = torch.load(bias_path, map_location="cpu", weights_only=True)
    if saved["step"] != sim.step_count or sampling["last_step"] != sim.step_count:
        raise ValueError("Paired checkpoint steps differ")
    _stage_pair(sim, bias, saved, sampling)
    manifest = {"schema": "pydyn-pygas-pair-v1", "step": sim.step_count,
                "files": {name: {"path": str(file.relative_to(target.parent)), "sha256": _digest(file)}
                          for name, file in (("md", md_path), ("sampling", bias_path))}}
    temporary = generation / "publish.json"
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return target


def load_checkpoint(sim, bias, path, *, physical_id):
    """Restore into a fresh configured Simulation with initializer=[]; no force update."""
    if sim._checkpoint_started or sim._initialized or sim._failed or sim.initializer or bias.runtime.last_step != -1:
        raise ValueError("Restore requires a fresh simulation/runtime and initializer=[]")
    _check_paired_callbacks(sim)
    sim._check_commit_callbacks()
    bias.validate(sim)
    target = Path(path).resolve()
    manifest = json.loads(target.read_text(encoding="utf-8"))
    if manifest.get("schema") != "pydyn-pygas-pair-v1":
        raise ValueError("Unknown paired checkpoint schema")
    payloads = {}
    for name in ("md", "sampling"):
        entry = manifest["files"][name]
        file = (target.parent / entry["path"]).resolve()
        if not file.is_relative_to(target.parent) or _digest(file) != entry["sha256"]:
            raise ValueError("Checkpoint path/hash mismatch")
        payloads[name] = torch.load(file, map_location="cpu", weights_only=True)
    md, sampling = payloads["md"], payloads["sampling"]
    legacy = md.get("schema") == "pydyn-pygas-md-v1"
    if not legacy and md.get("schema") != "pydyn-pygas-md-v2":
        raise ValueError("Unknown paired MD schema")
    legacy_routes = legacy and "force_routes" not in md["signature"]
    if legacy_routes:
        from .pydyn import PyGASForceModel
        from pydyn.forces.composite import LinearCombinationForceModel
        if sum(isinstance(hook, PyGASForceModel) for hook in sim.hooks) != 1:
            raise ValueError("Legacy checkpoint requires one bias with unit composition weights")
        for op, _ in sim.ensemble.op_list:
            evaluator = getattr(op, "force_evaluator", None)
            if evaluator is not None:
                model = evaluator.registry.default_model
                if (not isinstance(model, LinearCombinationForceModel)
                        or any(weight != 1.0 for weight in model.weights.values())):
                    raise ValueError("Legacy checkpoint requires unit composition weights")
    if md["signature"] != _signature(sim, physical_id, include_routing=not legacy_routes):
        raise ValueError("MD integrator, potential, timestep or context mismatch")
    if md["step"] != manifest["step"] or md["step"] != sampling["last_step"]:
        raise ValueError("Paired checkpoint steps differ")
    if legacy:
        return _load_legacy_pair(sim, bias, md, sampling)

    core, progress, staged = _stage_pair(sim, bias, md, sampling)
    sim._checkpoint_started = True
    try:
        restore_md_state(sim, md["step"], core, progress, staged)
        # Paired callers choose their own output directories for each segment.
        initialize_observers(sim.observers)
        sim._checkpoint_ready = True
    except BaseException as error:
        sim._mark_failed(error)
        raise
    return sim


def _load_legacy_pair(sim, bias, md, sampling):
    """Version 1 stored raw extension fields and no resolved conditions."""
    restored = State(**_arrays(md["state"], cp.asarray))
    for name, values in md["extensions"].items():
        if name not in _EXTENSIONS:
            raise ValueError(f"Unknown restart extension: {name}")
        restored.register_extension(_EXTENSIONS[name](**_arrays(values, cp.asarray)), name=name)
    bias._check_geometry(restored)
    sim._checkpoint_started = True
    try:
        sim.state, sim.step_count, sim.time = restored, md["step"], md["time"]
        if "components" in md:
            sim._resolve_conditions()
            restore_component_state(sim, _arrays(md["components"], cp.asarray))
            # The component payload is authoritative and loads each bias once.
            if bias.runtime.last_step != md["step"]:
                raise ValueError("Component bias and MD checkpoint steps differ")
        else:
            bias.runtime.load_state_dict(sampling)
            bias._restore_p = restored.p.copy()
    except BaseException as error:
        sim._mark_failed(error)
        raise
    return sim


class PairedCheckpointWriter:
    """Optional observer. Does not alter PyDyn's existing CheckpointWriter."""
    def __init__(self, bias, path, *, physical_id, interval=100):
        if type(interval) is not int or interval <= 0:
            raise ValueError("checkpoint interval must be positive")
        self.bias, self.path = bias, path
        self.physical_id, self.interval = physical_id, interval

    def __call__(self, sim):
        if sim.step_count % self.interval == 0:
            save_checkpoint(sim, self.bias, self.path, physical_id=self.physical_id)
