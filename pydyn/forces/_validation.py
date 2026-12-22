"""Internal validation shared by force routing and composition."""
import math
from typing import Iterable, Optional

from .._state_fields import model_atoms
from ..protocols import ForceProviderLike
from .base import ForceModel
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


def refresh_force_properties(provider):
    """Resolve derived declarations at configuration boundaries, without evaluation."""
    refresh = getattr(provider, "_refresh_force_properties", None)
    if refresh is not None:
        refresh()


def validate_result_read(provider, sim, properties):
    """Check history owners before evaluating any part of a public read."""
    from .evaluator import ForceEvaluator

    check = getattr(provider, "validate_result_read", None)
    if callable(check):
        check(sim, properties)
    elif (getattr(provider, "state_dict", None) is not None
          or getattr(provider, "load_state_dict", None) is not None
          or any(provider is hook for hook in sim.hooks)):
        raise TypeError(f"{type(provider).__name__} needs validate_result_read() "
                        "to read results without changing model history")

    # Check the providers selected by the operator's evaluator or by the
    # dedicated bias adapter's physical evaluator before computing any result.
    if isinstance(provider, ForceEvaluator):
        for model, requested in provider.registry.group_by_model(properties).items():
            validate_result_read(model, sim, requested)


def validate_provider_neighbors(provider, properties, *, state):
    """Preflight the selected route without evaluating it or importing a backend."""
    validate = getattr(provider, "validate_neighbor_binding", None)
    if callable(validate):
        validate(properties, state=state)


def validate_neighbor_coverage(neighbor_list, cutoff, *, consumer, list_type="full",
                               require_cutoff=True, explicit_images=True, state=None):
    """Check the bound view, never its master radius or rebuild skin.

    Some legacy spin providers supply just a pair iterator. For those providers
    check any declared limits and leave packet checks to the consumer.
    """
    if neighbor_list is None:
        raise ValueError(f"{consumer} requires a bound neighbor list")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError(f"{consumer} requires a finite positive cutoff")
    direction = getattr(neighbor_list, "list_type", "full")
    if list_type is not None and direction != list_type:
        raise ValueError(f"{consumer} requires a {list_type} neighbor list, got {direction!r}")
    if explicit_images and getattr(neighbor_list, "image_mode", "explicit") != "explicit":
        raise ValueError(f"{consumer} requires explicit periodic images")
    supplied = getattr(neighbor_list, "cutoff", getattr(neighbor_list, "rc", None))
    if supplied is None and not require_cutoff:
        return None
    try:
        radius = float(supplied)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{consumer} neighbor list must declare a finite cutoff") from exc
    if not math.isfinite(radius) or radius < cutoff:
        raise ValueError(
            f"{consumer} neighbor cutoff {radius!r} does not cover required cutoff {cutoff}"
        )
    if state is not None:
        # Some lists only support one image per pair. Validate the present
        # cell before integration and still check the actual cell at search.
        check_images = getattr(neighbor_list, "validate_image_coverage", None)
        if callable(check_images):
            check_images(state)
    return radius


def declared_properties(model: ForceProviderLike) -> Optional[set]:
    """Read instance/MRO declarations, ignoring ForceModel's placeholder."""
    if "implemented_properties" not in getattr(model, "__dict__", {}):
        for cls in type(model).__mro__:
            if "implemented_properties" in cls.__dict__:
                if cls is ForceModel:
                    return None
                break
        else:
            return None
    implemented = getattr(model, "implemented_properties", None)
    if implemented is None:
        return None
    return set(implemented)


def evaluate_provider(model, state, context, properties, *, fresh):
    """Evaluate one provider using the shared ordinary/fresh policy."""
    if not fresh:
        model.compute(state, context, properties=properties)
        return
    method = getattr(model, "compute_fresh", None)
    if callable(method):
        method(state, context, properties=properties)
        return
    invalidate = getattr(model, "invalidate_results", None)
    if not callable(invalidate):
        raise TypeError("Fresh evaluation requires compute_fresh or invalidate_results")
    invalidate()
    model.compute(state, context, properties=properties)


def validate_results(model: ForceProviderLike, properties: Iterable[str]) -> None:
    """Validate that a provider returned all explicitly requested results."""
    results = getattr(model, "results", None)
    if not isinstance(results, dict):
        raise TypeError(f"{model.__class__.__name__}.results must be a dictionary")
    missing = [prop for prop in properties if prop not in results]
    if missing:
        available = sorted(results)
        raise ValueError(
            f"{model.__class__.__name__} missing requested results: {missing}. "
            f"Available results: {available}"
        )


def validate_physical_result(value, property_name, state, *, provider_name,
                             check_finite=True, require_fp64=True):
    """Check canonical shape and placement. Generic Python snapshots retain precision."""
    import cupy as cp

    atoms, n = model_atoms(state)
    shapes = {
        POTENTIAL_ENERGY: (),
        FORCES: (n, 3),
        VIRIAL: (3, 3),
    }
    expected_shape = shapes[property_name]
    positions = getattr(atoms, "r", None)
    if not isinstance(positions, cp.ndarray) or positions.shape != (n, 3):
        raise ValueError("Positions must be a CuPy array with shape (N, 3)")
    if (not isinstance(value, cp.ndarray)
            or (value.dtype != cp.float64 if require_fp64 else value.dtype.kind not in "fiu")
            or value.shape != expected_shape
            or value.device.id != positions.device.id
            or (check_finite and not bool(cp.isfinite(value).all()))):
        raise ValueError(
            f"{provider_name} result {property_name!r} must be a finite "
            f"{'FP64' if require_fp64 else 'real'} CuPy "
            f"array with shape {expected_shape} on the state device"
        )
    return value


def validate_physical_packet(results, properties, state, *, provider_name):
    """Check a complete packet with one current-stream finite-status readback."""
    import cupy as cp

    packet = {
        prop: validate_physical_result(results[prop], prop, state,
                                       provider_name=provider_name,
                                       check_finite=False)
        for prop in properties
    }
    if len(properties) == 1:
        valid = (bool(cp.isfinite(packet[properties[0]]).all()),)
    else:
        valid = cp.asnumpy(cp.stack([cp.isfinite(packet[prop]).all()
                                      for prop in properties]))
    for prop, good in zip(properties, valid):
        if not good:
            raise ValueError(
                f"{provider_name} result {prop!r} must be a finite FP64 CuPy "
                f"array with shape {packet[prop].shape} on the state device"
            )
    return packet


def validate_neighbor_packet(packet, state, *, consumer, checked_internal=False,
                             allow_fp32_offsets=False):
    """Validate the common ``(i, j, Cartesian offsets)`` neighbor packet."""
    import cupy as cp

    if not isinstance(packet, (tuple, list)) or len(packet) != 3:
        raise ValueError(f"{consumer} neighbor list must return (idx_i, idx_j, offsets)")
    idx_i, idx_j, offsets = packet
    atoms, n = model_atoms(state)
    positions = getattr(atoms, "r", None)
    if not isinstance(positions, cp.ndarray) or positions.shape != (n, 3):
        raise ValueError("Positions must be a CuPy array with shape (N, 3)")
    device = positions.device.id
    for indices, name in ((idx_i, "idx_i"), (idx_j, "idx_j")):
        if (not isinstance(indices, cp.ndarray) or indices.ndim != 1
                or indices.dtype.kind not in "iu" or indices.device.id != device):
            raise ValueError(
                f"{consumer} neighbor {name} must be a one-dimensional integer "
                "CuPy array on the state device"
            )
    if idx_i.shape != idx_j.shape:
        raise ValueError(f"{consumer} neighbor index arrays must have identical shapes")
    offset_types = (cp.float64, cp.float32) if allow_fp32_offsets else (cp.float64,)
    if (not isinstance(offsets, cp.ndarray) or offsets.shape != (idx_i.size, 3)
            or offsets.dtype not in offset_types or offsets.device.id != device):
        expected = "FP32 or FP64" if allow_fp32_offsets else "FP64"
        raise ValueError(
            f"{consumer} neighbor offsets must be an {expected} CuPy array with shape "
            "(edges, 3) on the state device"
        )
    if not checked_internal and idx_i.size and bool(cp.any(
            (idx_i < 0) | (idx_i >= n) | (idx_j < 0) | (idx_j >= n))):
        raise ValueError(f"{consumer} neighbor indices are outside the state atom range")
    if not checked_internal and offsets.size and not bool(cp.isfinite(offsets).all()):
        raise ValueError(f"{consumer} neighbor offsets must be finite")
    return idx_i, idx_j, offsets


def validate_external_half_images(idx_i, idx_j, offsets, state, *, consumer):
    """Check images and physical edge uniqueness from an unknown half provider."""
    import cupy as cp

    if not idx_i.size:
        return
    box = state.box
    pbc = cp.asarray(state.pbc, dtype=cp.bool_)
    images = cp.rint(offsets @ cp.linalg.pinv(box))
    reconstructed = images @ box
    tolerance = (128 * cp.finfo(cp.float64).eps *
                 max(1.0, float(cp.max(cp.abs(box))),
                     float(cp.max(cp.abs(offsets)))))
    if bool(cp.any(cp.abs(offsets - reconstructed) > tolerance)) or bool(
            cp.any(images[:, ~pbc] != 0)):
        raise ValueError(f"{consumer} neighbor offsets are not periodic cell images")

    # Use integer image identities for topology. Two valid providers can
    # reconstruct the same cell image with slightly different FP64 offsets.
    if bool(cp.any(cp.abs(images) >= 2**62)):
        raise ValueError(f"{consumer} neighbor images exceed signed integer range")
    images = images.astype(cp.int64)
    left = cp.minimum(idx_i, idx_j)
    right = cp.maximum(idx_i, idx_j)
    canonical = cp.where((idx_i > idx_j)[:, None], -images, images)
    first_sign = cp.where(canonical[:, 0] != 0, cp.sign(canonical[:, 0]),
                          cp.where(canonical[:, 1] != 0, cp.sign(canonical[:, 1]),
                                   cp.sign(canonical[:, 2])))
    canonical = cp.where(((idx_i == idx_j) & (first_sign < 0))[:, None],
                         -canonical, canonical)
    if bool(cp.any((idx_i == idx_j) & cp.all(canonical == 0, axis=1))):
        raise ValueError(f"{consumer} neighbor list contains a zero-image self edge")
    keys = cp.stack((canonical[:, 2], canonical[:, 1], canonical[:, 0],
                     right, left))
    order = cp.lexsort(keys)
    sorted_left, sorted_right, sorted_images = left[order], right[order], canonical[order]
    duplicates = ((sorted_left[1:] == sorted_left[:-1]) &
                  (sorted_right[1:] == sorted_right[:-1]) &
                  cp.all(sorted_images[1:] == sorted_images[:-1], axis=1))
    if bool(cp.any(duplicates)):
        raise ValueError(f"{consumer} half neighbor list contains duplicate image edges")
