"""Configuration for LAMMPS-style directional stress control."""

import math
from numbers import Real
from typing import Mapping

import cupy as cp
import numpy as np


CELL_COMPONENTS = ("x", "y", "z", "xy", "xz", "yz")
NORMAL_COMPONENTS = ("x", "y", "z")
COUPLING_COMPONENTS = {
    "none": (),
    "xy": ("x", "y"),
    "xz": ("x", "z"),
    "yz": ("y", "z"),
    "xyz": ("x", "y", "z"),
}
COMPONENT_AXES = {
    "x": (0,),
    "y": (1,),
    "z": (2,),
    "xy": (0, 1),
    "xz": (0, 2),
    "yz": (1, 2),
}
COMPONENT_INDICES = {
    "x": (0, 0),
    "y": (1, 1),
    "z": (2, 2),
    "xy": (0, 1),
    "xz": (0, 2),
    "yz": (1, 2),
}


def active_stress_is_static(context, components):
    """Use the piston's schedules when the resolved context supplies them."""
    if context.target_stress_is_static:
        return True
    static_components = getattr(context, "static_stress_components", None)
    return static_components is not None and static_components.issuperset(components)


def validate_target_components(targets, components):
    for name in components:
        if name not in targets:
            raise ValueError(f"Missing target stress for active component {name!r}")


def validate_mtk_cell(box):
    """Classical MTK external work is defined for a right-handed cell."""
    determinant = float(cp.linalg.det(cp.asarray(box, dtype=float)))
    if not math.isfinite(determinant) or determinant <= 0:
        raise ValueError(
            "Classical MTK pressure control requires a finite, right-handed cell "
            "with det(box) > 0"
        )


def _periodic_cartesian_axes(state):
    """Identify lab axes contained in the span of the periodic lattice rows."""
    pbc = False if state.pbc is None else cp.asnumpy(state.pbc)
    rows = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,))
    if rows.all() or not rows.any():
        return rows

    vectors = np.asarray(cp.asnumpy(state.box), dtype=float)[rows]
    scales = np.max(np.abs(vectors), axis=1, keepdims=True)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Periodic cell vectors must be finite and nonzero")
    # Normalize row scales so a change of length units does not affect the test.
    vectors = vectors / scales
    tolerance = 64 * np.finfo(float).eps
    if len(vectors) == 1:
        # An admissible lab axis is parallel to the periodic line.
        perpendicular = np.cross(np.eye(3), vectors[0])
        return np.linalg.norm(perpendicular, axis=1) <= tolerance * np.linalg.norm(vectors[0])

    # An admissible lab axis has zero projection on the slab normal.
    normal = np.cross(vectors[0], vectors[1])
    length = math.hypot(*normal)
    if length == 0:
        raise ValueError("Periodic cell vectors must span a plane")
    return np.abs(normal) <= tolerance * length


class BarostatConfig:
    """Active cell components, diagonal coupling, and damping times."""

    def __init__(self, components, couple="none", p_tau=1.0):
        components = tuple(components)
        if not components:
            raise ValueError("At least one barostat component is required")
        unknown = tuple(name for name in components if name not in CELL_COMPONENTS)
        if unknown:
            raise ValueError(f"Unsupported barostat components: {unknown}")
        if len(set(components)) != len(components):
            raise ValueError("Barostat components must be unique")
        self.components = tuple(
            name for name in CELL_COMPONENTS if name in components
        )

        if couple not in COUPLING_COMPONENTS:
            raise ValueError(f"Unsupported barostat coupling: {couple}")
        coupled = COUPLING_COMPONENTS[couple]
        missing = tuple(name for name in coupled if name not in self.components)
        if missing:
            raise ValueError(
                f"couple={couple!r} requires active components: {missing}"
            )
        self.couple = couple

        if isinstance(p_tau, Real):
            taus = {name: float(p_tau) for name in self.components}
        elif isinstance(p_tau, Mapping):
            missing_tau = tuple(
                name for name in self.components if name not in p_tau
            )
            extra_tau = tuple(name for name in p_tau if name not in self.components)
            if missing_tau or extra_tau:
                raise ValueError(
                    "p_tau mapping keys must exactly match active components"
                )
            taus = {name: float(p_tau[name]) for name in self.components}
        else:
            raise TypeError("p_tau must be a real number or component mapping")
        if any(not math.isfinite(value) or value <= 0.0 for value in taus.values()):
            raise ValueError("p_tau values must be finite and positive")
        if coupled:
            coupled_taus = {taus[name] for name in coupled}
            if len(coupled_taus) != 1:
                raise ValueError("Coupled components must use the same p_tau")
        self.component_taus = tuple(taus[name] for name in self.components)

    def __eq__(self, other):
        if not isinstance(other, BarostatConfig):
            return NotImplemented
        return (
            self.components == other.components
            and self.couple == other.couple
            and self.component_taus == other.component_taus
        )

    @classmethod
    def iso(cls, p_tau):
        return cls(("x", "y", "z"), "xyz", p_tau)

    @classmethod
    def aniso(cls, p_tau):
        return cls(("x", "y", "z"), "none", p_tau)

    @classmethod
    def tri(cls, p_tau):
        return cls(CELL_COMPONENTS, "none", p_tau)

    @property
    def pressure_dof(self):
        """Count independent strain rates thermostatted by the piston chain."""
        coupled = COUPLING_COMPONENTS[self.couple]
        return len(self.components) - max(0, len(coupled) - 1)

    @property
    def active_normal_components(self):
        return tuple(
            name for name in self.components if name in NORMAL_COMPONENTS
        )

    def rate_tensor(self, rates):
        """Build a symmetric Cartesian strain-rate tensor."""
        tensor = cp.zeros((3, 3), dtype=cp.asarray(rates).dtype)
        for component, rate in zip(self.components, rates):
            i, j = COMPONENT_INDICES[component]
            if i == j:
                tensor[i, i] = rate
            else:
                tensor[i, j] = 0.5 * rate
                tensor[j, i] = 0.5 * rate
        return tensor

    def component_values(self, tensor):
        """Extract named symmetric tensor components."""
        values = {}
        for component in self.components:
            i, j = COMPONENT_INDICES[component]
            if i == j:
                values[component] = tensor[i, i]
            else:
                values[component] = 0.5 * (tensor[i, j] + tensor[j, i])
        return values

    def coupled_values(self, values):
        """Average diagonal values selected by the coupling mode."""
        values = dict(values)
        coupled = COUPLING_COMPONENTS[self.couple]
        if coupled:
            average = sum(values[name] for name in coupled) / len(coupled)
            for name in coupled:
                values[name] = average
        return values

    def validate_specification(self, context, *, defer_custom=False):
        """Check declarations, deferring opaque curves to a caller with per-step validation."""
        target = getattr(context, "target_stress_spec", None) or context.target_stress
        if target is None:
            raise ValueError("Barostat components require target stress schedules")
        coupled = COUPLING_COMPONENTS[self.couple]
        if coupled:
            same_schedule = getattr(target, "same_schedule", None)
            compatible = getattr(target, "_compatible_coupled_schedules", None)
            if defer_custom and callable(compatible):
                valid = compatible(coupled)
            elif callable(same_schedule):
                valid = all(same_schedule(coupled[0], name) for name in coupled[1:])
            else:
                # Without declarations, dynamic curves need per-step checks.
                valid = (defer_custom or getattr(context, "target_stress_is_static", True)) and all(
                    name in target and target[name] == target.get(coupled[0])
                    for name in coupled
                )
            if not valid:
                raise ValueError("Coupled components require identical target schedules")

    def validate_coupled_targets(self, targets):
        """Compare resolved pressures in internal units without evaluating schedules."""
        coupled = COUPLING_COMPONENTS[self.couple]
        for name in coupled:
            if name not in targets:
                raise ValueError(f"Missing target stress for coupled component {name!r}")
            if targets[name] != targets[coupled[0]]:
                raise ValueError(
                    f"Coupled pressure targets must agree: {coupled[0]}={targets[coupled[0]]!r}, "
                    f"{name}={targets[name]!r} eV/Å³"
                )

    def validate(self, state, context):
        """Validate targets and periodicity against a runtime state."""
        validate_target_components(context.target_stress, self.components)
        periodic = _periodic_cartesian_axes(state)
        for component in self.components:
            for axis in COMPONENT_AXES[component]:
                if not periodic[axis]:
                    raise ValueError(
                        f"Barostat component {component!r} requires the periodic "
                        f"cell vectors to span Cartesian axis {'xyz'[axis]!r}"
                    )


__all__ = [
    "BarostatConfig",
    "CELL_COMPONENTS",
    "NORMAL_COMPONENTS",
]


_COMPILER_METHODS = {name: getattr(BarostatConfig, name)
                     for name in ('rate_tensor', 'component_values', 'coupled_values')}
