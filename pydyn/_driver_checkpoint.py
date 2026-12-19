"""Portable single-file checkpoints for configured PyDyn drivers."""
from __future__ import annotations

from collections.abc import Mapping
import json
import os
from numbers import Integral
from pathlib import Path
import tempfile

import numpy as np

from ._execution_scope import SINGLE_GPU, bind_scope, check_components, check_registrations
from ._state_fields import PERSISTENT_FIELDS, extension_owners
from .checkpoint import (
    _CORE_FIELDS, _DRIVER_SCHEMA, _DRIVER_UNITS, _MODEL_STATE_SCHEMA,
    _decode, _encode, _read_driver_metadata, copy_payload,
)


def typename(obj):
    return type(obj).__module__ + "." + type(obj).__qualname__


def config_value(value):
    """Describe built-in thermodynamic settings, including nested schedules."""
    if isinstance(value, Mapping):
        return {name: config_value(item) for name, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [config_value(item) for item in value]
    if hasattr(value, "checkpoint_config"):
        if getattr(value, "checkpoint_stateless", False) is not True:
            raise TypeError(f"Custom context/constraint/schedule {typename(value)} must declare "
                            "checkpoint_stateless to use configuration-only restart")
        return {"type": typename(value), "parameters": copy_payload(value.checkpoint_config())}
    if type(value).__module__ in ("pydyn.context", "pydyn.constraints", "pydyn.schedules"):
        return {"type": typename(value), "parameters": config_value(vars(value))}
    try:
        return copy_payload(value)
    except TypeError as exc:
        raise TypeError(f"Unsupported checkpoint configuration for {typename(value)}") from exc


def require_configuration_match(saved, live):
    """Compare physical real-valued inputs by value while keeping typed slots exact."""
    real_fields = set()
    context = live.get("context")
    if isinstance(context, dict) and context.get("type") == "pydyn.context.SimulationContext":
        real_fields.add("configuration.context.parameters.target_temp")
    if live.get("optimizer") == "pydyn.minimize.fire.FIRE":
        real_fields.update(f"configuration.parameters.{key}" for key in (
            "dt_start", "dt_max", "f_inc", "f_dec", "alpha_start", "f_alpha",
        ))
    require_match(saved, live, real_fields=real_fields)


def require_match(saved, live, field="configuration", *, real_fields=()):
    """Report the first differing setting, including its route/slot."""
    # NPZ metadata stores NumPy scalars as their portable Python equivalents.
    if isinstance(live, np.generic):
        live = live.item()
    if isinstance(saved, dict) and isinstance(live, dict):
        if saved.keys() == live.keys():
            for key in saved:
                require_match(saved[key], live[key], f"{field}.{key}", real_fields=real_fields)
            return
    elif isinstance(saved, (list, tuple)) and type(saved) is type(live):
        if len(saved) == len(live):
            for idx, (a, b) in enumerate(zip(saved, live)):
                require_match(a, b, f"{field}[{idx}]", real_fields=real_fields)
            return
    elif isinstance(saved, np.ndarray) and isinstance(live, np.ndarray):
        if saved.dtype == live.dtype and np.array_equal(saved, live):
            return
    elif field in real_fields and type(saved) in (int, float) and type(live) in (int, float):
        if saved == live:
            return
    elif type(saved) is type(live) and saved == live:
        return
    raise ValueError(f"Checkpoint mismatch at {field}: saved {str(saved)[:160]}, configured {str(live)[:160]}")


def extension_slots(state):
    slots = extension_owners(state)
    for component, names in slots:
        if not (callable(getattr(component, "state_dict", None))
                and callable(getattr(component, "load_state_dict", None))):
            raise TypeError(f"Missing checkpoint state export for extension {names[0]} ({typename(component)})")
    return slots


def core_payload(state):
    fields = {}
    for field in PERSISTENT_FIELDS:
        value = copy_payload(field.read(state))
        if field.host_metadata and value is not None:
            value = np.asarray(value)
        fields[field.name] = value
    return fields


def validate_core(state, saved):
    """Validate the entire layout before staging and return target devices."""
    import cupy as cp

    if set(saved) != set(_CORE_FIELDS):
        raise ValueError("Checkpoint core State fields differ")
    devices = {}
    for field in PERSISTENT_FIELDS:
        name = field.name
        data = saved[name]
        if data is None and field.read(state) is None:
            continue
        expected = field.restore_layout(state)
        if isinstance(expected, cp.ndarray):
            devices[name] = expected.device
        elif field.host_metadata and expected is not None:
            expected = np.asarray(expected)
        if (not isinstance(data, np.ndarray) or expected is None
                or expected.shape != data.shape or expected.dtype != data.dtype):
            raise ValueError(f"Checkpoint State.{field.path} layout differs")
        if field.match_on_restore:
            require_match(data, copy_payload(expected), f"State.{field.path}")
        if not np.isfinite(data).all():
            raise ValueError(f"Nonfinite checkpoint State.{field.path}")
    return devices


def stage_core(state, saved):
    import cupy as cp

    devices = validate_core(state, saved)
    result = dict(saved)
    for name, device in devices.items():
        with device:
            result[name] = cp.asarray(saved[name])
    return result


def _write(path, payload, validate):
    target = Path(path)
    arrays = {}
    schema = _MODEL_STATE_SCHEMA if "force_models" in payload else _DRIVER_SCHEMA
    meta = {"schema": schema, "units": _DRIVER_UNITS,
            "driver": payload.pop("driver"), "step": payload.pop("step"),
            "execution_scope": payload.pop("execution_scope"),
            "data": _encode(copy_payload(payload), arrays)}
    arrays["metadata"] = np.frombuffer(json.dumps(meta, allow_nan=False).encode("utf8"), np.uint8)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        # Read the complete candidate, including array members, through the
        # same schema and layout checks as restore. Never load live owners.
        validate(temporary)
        os.replace(temporary, target)
    except BaseException:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass  # Keep the original write, validation or publication error.
        raise
    return target


class CheckpointDriver:
    """Common boundary and file protocol. Each driver owns its integration state."""

    _checkpoint_started = False
    _checkpoint_busy = False
    _checkpoint_ready = False

    _failed = False
    _pending_checkpoints = None
    _checkpoint_interval = None
    _output_segments = None

    def __init__(self, *, execution_scope=SINGLE_GPU):
        self._execution_scope = bind_scope(execution_scope)
        self._checked_observers = ()

    @property
    def execution_scope(self) -> str:
        """The execution scope bound at construction, also used on restore."""
        return self._execution_scope

    def _scope_components(self):
        yield self.context
        yield from getattr(self.context, "constraints", ())
        extensions = getattr(self.state, "iter_extensions", None)
        if extensions is not None:
            for _, owner in extensions():
                yield owner
        yield from self.observers

    def _check_scope(self):
        check_components(self.execution_scope, self._scope_components())
        self._checked_observers = self._observer_bindings()

    def _observer_bindings(self):
        if not self.observers:
            return ()
        from .observers import CallbackObserver
        # Track both the registration and the callable a wrapper will invoke.
        return (*self.observers, *(o.callback for o in self.observers if isinstance(o, CallbackObserver)))

    def _check_observer_scope(self):
        self._checked_observers = check_registrations(
            self.execution_scope, self._checked_observers, self._observer_bindings(),
        )

    def _mark_failed(self, error):
        """Lock first, then give each registered hook one error notification."""
        if self._failed:
            return
        self._failed = True
        self._checkpoint_ready = False
        self._pending_checkpoints = None
        notified = set()
        for hook in tuple(getattr(self, "hooks", ())):
            if id(hook) in notified:
                continue
            notified.add(id(hook))
            try:
                callback = getattr(hook, "on_error", None)
                if callback is not None:
                    callback(self, error)
            except BaseException:
                pass  # An error handler must never hide the original failure.

    def _require_active(self):
        if self._failed:
            raise RuntimeError("Failed trajectory requires a fresh checkpoint restore")

    def checkpoint_every(self, interval, path):
        """Replace path after every interval completed global steps or sweeps."""
        self._require_active()
        if isinstance(interval, bool) or not isinstance(interval, Integral) or interval <= 0:
            raise ValueError("Checkpoint interval must be a positive integer")
        self._checkpoint_interval = int(interval)
        self._checkpoint_path = Path(path)

    def _save_or_defer(self, save, *args, **kwargs):
        """Observer-based restart writers publish only after required output."""
        self._require_active()
        if self._checkpoint_busy:
            if not getattr(self, "_observing", False):
                raise RuntimeError("Checkpoint requires a successful complete driver boundary")
            if self._pending_checkpoints is None:
                self._pending_checkpoints = []
            self._pending_checkpoints.append((save, args, kwargs))
            return
        try:
            return save(*args, **kwargs)
        except BaseException as error:
            self._mark_failed(error)
            raise

    def _flush_pending_checkpoints(self):
        pending, self._pending_checkpoints = self._pending_checkpoints, None
        if pending:
            for save, args, kwargs in pending:
                self._save_or_defer(save, *args, **kwargs)

    def _checkpoint_after_step(self):
        self._flush_pending_checkpoints()
        if self._checkpoint_interval and self.step_count % self._checkpoint_interval == 0:
            self.save_checkpoint(self._checkpoint_path)

    def _resume_output(self):
        from .observers import _RestoredOutputSegments, initialize_observers
        self._output_segments = _RestoredOutputSegments()
        for observer in self.observers:
            self._output_segments.start(observer)
        for hook in getattr(self, "hooks", ()):
            segment = getattr(hook, "start_output_segment", None)
            if segment is not None:
                segment()
        initialize_observers(self.observers, self._output_segments)

    def save_checkpoint(self, path):
        """Atomically save this completed trajectory boundary to one NPZ."""
        if self._checkpoint_busy or not self._checkpoint_ready or getattr(self, "_failed", False):
            raise RuntimeError("Checkpoint requires a successful complete driver boundary")
        self._checkpoint_busy = True
        try:
            return self._save_checkpoint(path)
        except BaseException as error:
            self._mark_failed(error)
            raise
        finally:
            self._checkpoint_busy = False

    def _save_checkpoint(self, path):
        from ._checkpoint_callbacks import callbacks
        adapter = self._checkpoint_adapter()
        layout, components = callbacks(self)
        conditions = getattr(self, "conditions", self.context)
        callback_state = [obj.state_dict(self.state, conditions) for obj in components]
        if any(not isinstance(item, dict) for item in callback_state):
            raise TypeError("Callback state_dict must return a dictionary")
        from .forces.checkpoint import capture_models, collect_model_state
        with capture_models() as models:
            configuration = adapter.configuration(self)
        payload = {"driver": typename(self), "step": self.step_count,
                   "execution_scope": self.execution_scope, "configuration": configuration,
                   "state": core_payload(self.state), "progress": adapter.collect(self),
                   "callbacks": layout, "callback_state": callback_state}
        model_records = collect_model_state(
            models, self._other_model_owners(components), self.state, conditions,
        )
        if model_records:
            payload["force_models"] = model_records
        return _write(path, payload, self._validate_candidate)

    def _validate_candidate(self, path):
        step, core, progress, _, _, _ = self._stage_checkpoint(path)
        if step != self.step_count:
            raise ValueError("Checkpoint progress differs from the current boundary")
        self._checkpoint_adapter().validate_progress(self, step, core, progress)

    def _other_model_owners(self, callbacks):
        # Registered hooks, updaters, callbacks and extensions already export their state.
        return (*callbacks, *getattr(self, "hooks", ()), *getattr(self, "updaters", ()),
                *(ext for _, ext in self.state.iter_extensions()))

    def _stage_checkpoint(self, path):
        """Check reader requirements without applying data to the trajectory."""
        with np.load(path, allow_pickle=False) as arrays:
            meta = _read_driver_metadata(arrays)
            require_match(meta["driver"], typename(self), "driver")
            # Earlier driver files described complete systems on one GPU.
            require_match(meta.get("execution_scope", SINGLE_GPU), self.execution_scope,
                          "execution_scope")
            step = meta["step"]
            payload = _decode(meta["data"], arrays)
        adapter = self._checkpoint_adapter()
        from .forces.checkpoint import capture_models, stage_model_state
        with capture_models() as models:
            live_config = adapter.configuration(self)
        require_configuration_match(payload["configuration"], live_config)
        from ._checkpoint_callbacks import callbacks, relative_callback_layout
        layout, components = callbacks(self)
        require_match(relative_callback_layout(payload["callbacks"]),
                      relative_callback_layout(layout), "callbacks")
        states = payload["callback_state"]
        if (not isinstance(states, list) or len(states) != len(components)
                or any(not isinstance(item, dict) for item in states)):
            raise ValueError("Invalid checkpoint callback payloads")
        core = stage_core(self.state, payload["state"])
        model_states = stage_model_state(
            models, self._other_model_owners(components), payload.get("force_models", []),
        )
        return step, core, payload["progress"], model_states, components, states

    def restore_checkpoint(self, path):
        """Continue a matching, freshly constructed driver from a disk checkpoint."""
        if self._checkpoint_started or getattr(self, "_initialized", False) or self._failed:
            raise RuntimeError("Restore must precede initialize, prepare, step and run")
        self._check_scope()
        step, core, progress, model_states, components, states = self._stage_checkpoint(path)
        self._checkpoint_adapter().restore(self, step, core, progress, model_states)
        try:
            self._resume_output()
            conditions = getattr(self, "conditions", self.context)
            for obj, saved in zip(components, states):
                obj.load_state_dict(saved, self.state, conditions)
        except BaseException as error:
            self._mark_failed(error)
            raise
        self._checkpoint_started = self._checkpoint_ready = True
        return self
