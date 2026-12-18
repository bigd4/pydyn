"""Pinned, opt-in Flash calibration. Only load trusted local model files.

The CLI and offline analysis also import this module without HotPP or a GPU.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

FLASH_REVISION = "6533fdb20cc7699089812534ac921fc218e9d7f2"
# All Python sources below hotpp/ at the pinned Git revision. Also works for
# a regular installation without .git or an editable install with local edits.
_PACKAGE_SHA256 = "af1e77b244dedcac136fefe007fc8c67ba1d9839561f385a0d0360ee3c0c04a7"


def _verify_sources():
    import hotpp

    root = Path(hotpp.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != _PACKAGE_SHA256:
        raise ValueError(f"Expected HotPP {FLASH_REVISION}, check sources at {root}")


def verify_flash_weights(model_file, reference_model):
    """Match parameters, buffers and cutoff before preparing any GPU trajectory."""
    import torch

    _verify_sources()
    source = Path(model_file).read_bytes()
    frozen = Path(reference_model).read_bytes()
    model = torch.load(BytesIO(source), map_location="cpu", weights_only=False)
    if not isinstance(model, torch.nn.Module) or isinstance(model, torch.jit.ScriptModule):
        raise TypeError("Flash requires a trusted eager MiaoNet model")
    reference = torch.jit.load(BytesIO(frozen), map_location="cpu")
    a, b = model.state_dict(), reference.state_dict()
    if (not a or a.keys() != b.keys() or float(model.cutoff) != float(reference.cutoff)
            or any(a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]) for k in a)):
        raise ValueError("Eager model and ASE TorchScript reference must have identical weights and cutoff")
    return model, hashlib.sha256(source).hexdigest(), hashlib.sha256(frozen).hexdigest()


def build_flash(model_file, reference_model, radial_table):
    """Build a short-range, single-structure provider for both MD checks."""
    import torch
    from pydyn.forces.hotpp_force import OptimizedMiaoForceModel
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL

    if radial_table not in ("off", "inline"):
        raise ValueError("Expected off or inline for the Flash radial table")
    model, weights, reference = verify_flash_weights(model_file, reference_model)
    main = model.models["main"] if hasattr(model, "models") else model
    if getattr(main, "lr_model", None) is not None:
        raise ValueError("The Flash calibration only supports short-range models")
    torch.set_float32_matmul_precision("highest")

    class FlashCalibrationModel(OptimizedMiaoForceModel):
        @staticmethod
        def _prepare_inference(model, **options):
            from hotpp.inference import PreparedInference

            return PreparedInference(
                model, backend="flash", radial_table=False if radial_table == "off" else "inline",
                compensated=False, **options,
            )

        def checkpoint_identity(self):
            # Captures and capacity depend on the live trajectory, not its physics.
            return {**super().checkpoint_identity(), **flash_info(self)}

    provider = FlashCalibrationModel(
        None, model=model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL),
    )
    provider._checkpoint_model_sha256 = weights
    provider.reference_sha256 = reference
    provider.radial_table = radial_table
    provider.physical_id += f":flash={FLASH_REVISION}:table={radial_table}"
    flash_info(provider)
    return provider


def flash_info(provider):
    """Describe the actual dispatch separately from its changing graph state."""
    runtime = provider.runtime
    table = False if provider.radial_table == "off" else "inline"
    if (runtime.backend != "flash" or not runtime.fused_layers or runtime.compensated
            or runtime.radial_table != table):
        raise RuntimeError("Expected Flash fusion with the requested radial table and no compensation")
    return {
        "hotpp_revision": FLASH_REVISION, "hotpp_source_sha256": _PACKAGE_SHA256,
        "backend": runtime.backend, "radial_table": provider.radial_table,
        "compensated": runtime.compensated, "fused_layers": list(runtime.fused_layers),
        "model_sha256": provider._checkpoint_model_sha256,
        "reference_sha256": provider.reference_sha256,
    }


def flash_counters(provider):
    return {"captures": provider.runtime.captures, "capacity": provider.runtime.capacity}
