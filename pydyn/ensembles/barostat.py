"""Configuration for LAMMPS-style directional stress control."""

from numbers import Real
from typing import Mapping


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
        if any(value <= 0.0 for value in taus.values()):
            raise ValueError("p_tau values must be positive")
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

    def validate_specification(self, context):
        """Validate schedule-level requirements unavailable after resolution."""
        target = context.target_stress
        if target is None:
            raise ValueError("Barostat components require target stress schedules")
        coupled = COUPLING_COMPONENTS[self.couple]
        if coupled and not all(
            target.same_schedule(coupled[0], name)
            for name in coupled[1:]
        ):
            raise ValueError(
                "Coupled components require identical target schedules"
            )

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
