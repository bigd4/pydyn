"""Configuration for LAMMPS-style directional stress control."""

import math
from numbers import Real
from typing import Mapping

import cupy as cp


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


def _independent_pressure_dof(config):
    """Count one piston for a group of coupled normal components."""
    coupled = COUPLING_COMPONENTS[config.couple]
    return len(config.components) - max(0, len(coupled) - 1)


def _projected_momentum_rate_tensor(config, rates, n_atoms):
    """Add the MTK correction on precisely the normals used by the piston drive."""
    rate_tensor = config.rate_tensor
    tensor = rate_tensor(rates)
    active = config.active_normal_components
    if active:
        # Only the original builder guarantees a freshly allocated matrix.
        if getattr(rate_tensor, "__func__", None) is not _COMPILER_METHODS["rate_tensor"]:
            tensor = tensor.copy()
        correction = sum(rates[config.components.index(name)] for name in active) / (
            len(active) * n_atoms
        )
        for name in active:
            axis = COMPONENT_INDICES[name][0]
            tensor[axis, axis] += correction
    return tensor


def _check_old_coupling(config, pressure_dof):
    """Only adopt an untagged piston when historical metadata identifies its coupling."""
    candidates = []
    damping = dict(zip(config.components, config.component_taus))
    for name, axes in COUPLING_COMPONENTS.items():
        if any(axis not in damping for axis in axes) or len({damping[axis] for axis in axes}) > 1:
            continue
        # Before NPH tracked independent pistons, only full xyz coupling of
        # exactly the three normal components received a distinct degree count.
        old_dof = 1 if name == "xyz" and config.components == ("x", "y", "z") else len(damping)
        if old_dof == pressure_dof:
            candidates.append(name)
    if candidates != [config.couple]:
        raise ValueError("The legacy barostat extension does not establish the configured coupling")


def _check_bound_target(config, piston, conditions):
    """Match static work to its pressure before using the piston."""
    reference = piston.reference_target_stress
    if conditions.target_stress_is_static != (reference is not None):
        raise ValueError("MTK target schedule differs from the bound external work; start with a fresh piston")
    targets = conditions.target_stress
    if any(name not in targets for name in config.components):
        raise ValueError("Missing target stress for active barostat components")
    if reference is not None:
        host = reference.get() if hasattr(reference, "get") else reference
        if any(host[COMPONENT_INDICES[name]] != targets[name] for name in config.components):
            raise ValueError("static target stress differs from the bound reference target; start with a fresh piston")


def _validate_classical_piston(config, barostat):
    """Require a classical piston when adopting an existing barostat."""
    if hasattr(barostat, "_pimd_couple"):
        raise ValueError("Classical MTK cannot reuse a PIMD barostat extension")
    couple = getattr(barostat, "_nph_couple", getattr(barostat, "_npt_couple", None))
    if couple is None:
        _check_old_coupling(config, barostat.pressure_dof)
    elif couple != config.couple:
        raise ValueError("Existing barostat extension has a different classical coupling")


def _is_pimd_piston_config(config):
    if getattr(config, "_piston_coupling_field", None) != "_pimd_couple":
        return False
    from ..pimd.mtk import _PIMDBarostatConfig
    return type(config) is _PIMDBarostatConfig


def _classical_barostat_config(config):
    if _is_pimd_piston_config(config):
        return BarostatConfig(config.components, config.couple,
                              dict(zip(config.components, config.component_taus)))
    return config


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
        if self.components == ("x", "y", "z") and self.couple == "xyz":
            return 1
        return len(self.components)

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

    validate_extension = _validate_classical_piston

    def validate_specification(self, context):
        """Validate schedule-level requirements unavailable after resolution."""
        target = getattr(context, "target_stress_spec", None) or context.target_stress
        if target is None:
            raise ValueError("Barostat components require target stress schedules")
        coupled = COUPLING_COMPONENTS[self.couple]
        if coupled:
            same_schedule = getattr(target, "same_schedule", None)
            if callable(same_schedule):
                valid = all(same_schedule(coupled[0], name) for name in coupled[1:])
            else:
                # A manually constructed resolved context can establish a
                # static coupling from its values. Dynamic coupling needs the
                # declaration because distinct ramps may cross at this clock.
                valid = getattr(context, "target_stress_is_static", True) and all(
                    name in target and target[name] == target.get(coupled[0])
                    for name in coupled
                )
            if not valid:
                raise ValueError("Coupled components require identical target schedules")

    def validate(self, state, context):
        """Validate targets and periodicity against a runtime state."""
        missing = tuple(
            name for name in self.components
            if name not in context.target_stress
        )
        if missing:
            raise ValueError(
                f"Missing target stress for active components: {missing}"
            )
        for component in self.components:
            for axis in COMPONENT_AXES[component]:
                if state.pbc is None or not bool(state.pbc[axis]):
                    raise ValueError(
                        f"Barostat component {component!r} requires periodic "
                        f"axis {'xyz'[axis]!r}"
                    )


__all__ = [
    "BarostatConfig",
    "CELL_COMPONENTS",
    "NORMAL_COMPONENTS",
]


_COMPILER_METHODS = {name: getattr(BarostatConfig, name)
                     for name in ('rate_tensor', 'component_values', 'coupled_values', 'validate_extension')}
