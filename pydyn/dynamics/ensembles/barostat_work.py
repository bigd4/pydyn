"""Static external-work helpers for MTTK barostats."""

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import cupy as cp

from .barostat import (
    COMPONENT_INDICES, NORMAL_COMPONENTS, active_stress_is_static, validate_target_components,
)


_PRESSURE_TOLERANCE_ULPS = 2


def _same_pressure(bound, requested):
    """Allow at most two binary64 rounding steps in the internal pressure unit."""
    if not (math.isfinite(bound) and math.isfinite(requested)):
        return False
    if bound == requested:
        return True
    for _ in range(_PRESSURE_TOLERANCE_ULPS):
        bound = math.nextafter(bound, requested)
    return bound == requested


@dataclass
class StaticExternalWork:
    """Reference-cell data for static target-stress work."""

    reference_box: cp.ndarray
    reference_volume: cp.ndarray
    target_stress: cp.ndarray
    hydrostatic_pressure: float
    deviatoric_sigma: cp.ndarray


def static_pressure_target(context, components):
    """Identify a constant loading stage by its controlled components in internal units."""
    if not active_stress_is_static(context, components):
        return None
    validate_target_components(context.target_stress, components)
    return tuple(context.target_stress[name] for name in components)


def matches_pressure_binding(piston, target, components):
    """Compare the controlled pressures against the original external-work target."""
    reference = piston.reference_target_stress
    if target is None or reference is None:
        return target is reference
    bound = cp.asnumpy(reference)
    return all(_same_pressure(bound[COMPONENT_INDICES[name]], value)
               for name, value in zip(components, target))


def validate_pressure_binding(piston, context, components):
    """A previously evolved piston must agree with the stage it is continuing."""
    target = static_pressure_target(context, components)
    reference = piston.reference_target_stress
    if (target is None) != (reference is None):
        raise ValueError("MTK target schedule differs from the bound external work")
    if not matches_pressure_binding(piston, target, components):
        raise ValueError("Incompatible static target stress: pressure differs from the bound reference target")


def build_target_stress_tensor(
    target_stress: Mapping[str, float],
    components: Sequence[str],
) -> cp.ndarray:
    """Build a symmetric target-stress tensor for active components."""
    tensor = cp.zeros((3, 3), dtype=float)
    for component in components:
        i, j = COMPONENT_INDICES[component]
        value = float(target_stress[component])
        tensor[i, j] = value
        tensor[j, i] = value
    return tensor


def build_static_external_work(
    reference_box: cp.ndarray,
    target_stress: Mapping[str, float],
    components: Sequence[str],
) -> StaticExternalWork:
    """Create reference-cell external-work data for a static stress target."""
    reference_box = cp.asarray(reference_box, dtype=float).copy()
    target_tensor = build_target_stress_tensor(target_stress, components)
    active_normals = tuple(name for name in components if name in NORMAL_COMPONENTS)
    if active_normals:
        hydrostatic = sum(
            target_tensor[COMPONENT_INDICES[name]] for name in active_normals
        ) / len(active_normals)
    else:
        hydrostatic = 0.0

    deviatoric = cp.zeros((3, 3), dtype=float)
    for component in components:
        i, j = COMPONENT_INDICES[component]
        if i == j:
            deviatoric[i, i] = target_tensor[i, i] - hydrostatic
        else:
            deviatoric[i, j] = target_tensor[i, j]
            deviatoric[j, i] = target_tensor[j, i]

    volume = cp.linalg.det(reference_box)
    h_inv = cp.linalg.inv(reference_box)
    sigma = volume * h_inv.T @ deviatoric @ h_inv
    return StaticExternalWork(
        reference_box=reference_box,
        reference_volume=volume,
        target_stress=target_tensor,
        hydrostatic_pressure=float(hydrostatic),
        deviatoric_sigma=sigma,
    )


def external_work_energy(work: StaticExternalWork, box: cp.ndarray) -> cp.ndarray:
    """Return static external work relative to the reference cell."""
    box = cp.asarray(box, dtype=float)
    hydrostatic = work.hydrostatic_pressure * (
        cp.linalg.det(box) - work.reference_volume
    )
    current_metric = box @ box.T
    reference_metric = work.reference_box @ work.reference_box.T
    deviatoric = 0.5 * cp.trace(
        work.deviatoric_sigma @ (current_metric - reference_metric)
    )
    return hydrostatic + deviatoric


def external_work_gradient_tensor(
    work: StaticExternalWork,
    box: cp.ndarray,
) -> cp.ndarray:
    """Return dE_ext/dq as a tensor in PyDyn's strain-coordinate basis."""
    box = cp.asarray(box, dtype=float)
    from ._work_kernels import gradient
    result = gradient(work, box)
    if result is not None:
        return result
    return (
        work.hydrostatic_pressure * cp.linalg.det(box) * cp.eye(3)
        + box.T @ work.deviatoric_sigma @ box
    )
