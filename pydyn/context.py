"""Simulation context, target-stress schedules, and resolved conditions."""

from copy import copy
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import List, Mapping, Optional, Sequence

from .constants import Constants
from .protocols import ConstraintLike, StateLike
from .schedules import (
    Constant, LinearRamp, PiecewiseConstant, Schedule,
    _BUILTIN_SCHEDULE_VALUES, _is_constant_schedule, as_schedule,
)


STRESS_COMPONENTS = ("x", "y", "z", "xy", "xz", "yz")


def _canonical_pressure_unit(unit: str) -> str:
    aliases = {
        "bar": "bar",
        "gpa": "GPa",
        "GPa": "GPa",
        "ev/a^3": "eV/A^3",
        "eV/A^3": "eV/A^3",
        "ev/ang^3": "eV/A^3",
        "eV/Ang^3": "eV/A^3",
        "ev/angstrom^3": "eV/A^3",
        "eV/Angstrom^3": "eV/A^3",
    }
    try:
        return aliases[unit]
    except KeyError as exc:
        raise ValueError(f"Unsupported pressure unit: {unit}") from exc


def pressure_to_eVA3(pressure: Optional[float], unit: str = "bar") -> Optional[float]:
    """Convert pressure to the internal unit eV/Angstrom^3."""
    if pressure is None:
        return None
    unit = _canonical_pressure_unit(unit)
    if unit == "eV/A^3":
        return pressure
    if unit == "bar":
        return pressure * Constants.pV_to_e
    if unit == "GPa":
        return pressure * 10000 * Constants.pV_to_e
    raise AssertionError("unreachable pressure unit")


def pressure_from_eVA3(pressure: Optional[float], unit: str = "bar") -> Optional[float]:
    """Convert pressure from eV/Angstrom^3 to a requested unit."""
    if pressure is None:
        return None
    unit = _canonical_pressure_unit(unit)
    if unit == "eV/A^3":
        return pressure
    if unit == "bar":
        return pressure * Constants.e_to_pV
    if unit == "GPa":
        return pressure * Constants.e_to_pV / 10000
    raise AssertionError("unreachable pressure unit")


@dataclass(frozen=True)
class _ConvertedPressureSchedule:
    source: Schedule
    factor: float

    def value_at(self, *, step: int, time: float) -> float:
        value = float(self.source.value_at(step=step, time=time)) * self.factor
        if not math.isfinite(value):
            raise ValueError("Target stress schedule values must be finite")
        return value

    def in_units_of(self, factor: float) -> "_ConvertedPressureSchedule":
        """Express a built-in curve in the target's unit before comparing coupled axes."""
        source = self.source
        original = _BUILTIN_SCHEDULE_VALUES.get(type(source))
        if (factor == self.factor or original is None
                or getattr(source.value_at, "__func__", None) is not original):
            return self

        def convert(value):
            if self.factor < factor:
                return value / (factor / self.factor)
            return value * (self.factor / factor)

        if type(source) is Constant:
            source = Constant(convert(source.value))
        elif type(source) is LinearRamp:
            source = LinearRamp(convert(source.start), convert(source.stop),
                                source.start_time, source.end_time)
        else:
            source = PiecewiseConstant(tuple((time, convert(value)) for time, value in source.points))
        return _ConvertedPressureSchedule(source, factor)


class TargetStress:
    """Named stress-component schedules stored in internal pressure units."""

    def __init__(self, components: Mapping[str, object], unit: str = "bar") -> None:
        factor = pressure_to_eVA3(1.0, unit)
        self._factor = factor
        schedules = {}
        for component, value in components.items():
            if component not in STRESS_COMPONENTS:
                raise ValueError(f"Unsupported stress component: {component}")
            schedules[component] = _ConvertedPressureSchedule(
                as_schedule(value),
                factor,
            )
        self._schedules = MappingProxyType(schedules)

    @classmethod
    def constant(
        cls,
        components: Mapping[str, float],
        unit: str = "bar",
    ) -> "TargetStress":
        """Construct constant targets for named stress components."""
        return cls(
            {component: Constant(value) for component, value in components.items()},
            unit=unit,
        )

    @property
    def is_static(self) -> bool:
        return all(
            _is_constant_schedule(schedule.source)
            for schedule in self._schedules.values()
        )

    @property
    def components(self):
        return tuple(self._schedules)

    def _scope_components(self):
        return (schedule.source for schedule in self._schedules.values())

    def same_schedule(self, left: str, right: str) -> bool:
        """Return whether two components share an equivalent schedule."""
        try:
            left_schedule = self._schedules[left]
            right_schedule = self._schedules[right]
        except KeyError:
            return False
        return left_schedule == right_schedule

    def _compatible_coupled_schedules(self, components: Sequence[str]) -> bool:
        """Reject incompatible declarations among the known built-in curves."""
        known = []
        for name in components:
            if name not in self._schedules:
                return False
            source = self._schedules[name].source
            original = _BUILTIN_SCHEDULE_VALUES.get(type(source))
            if original is not None and getattr(source.value_at, "__func__", None) is original:
                known.append(self._schedules[name])
        return all(source == known[0] for source in known[1:])

    def resolve(self, *, step: int, time: float) -> Mapping[str, float]:
        return MappingProxyType(
            {
                component: schedule.value_at(step=step, time=time)
                for component, schedule in self._schedules.items()
            }
        )


def particle_dof(state: StateLike, constraints: Sequence[ConstraintLike]) -> int:
    """Return particle thermal degrees of freedom after constraints."""
    return 3 * state.n_global - sum(item.removed_dof for item in constraints)


def _temperature(state: StateLike, constraints: Sequence[ConstraintLike]) -> float:
    dof = particle_dof(state, constraints)
    if dof <= 0:
        return 0.0
    return float(2 * state.kinetic_energy / (dof * Constants.kB))


@dataclass(frozen=True)
class ResolvedSimulationContext:
    """Numeric thermodynamic conditions held fixed during one MD step.

    For a scheduled stress, `static_stress_components` identifies components
    known to be constant. Without that information the global flag applies.
    """

    target_temp: Optional[float]
    target_stress: Mapping[str, float]
    target_stress_is_static: bool
    constraints: Sequence[ConstraintLike]
    reference_target_temp: Optional[float] = None
    target_temp_is_static: bool = field(default=True, kw_only=True)
    target_stress_spec: Optional[TargetStress] = field(default=None, kw_only=True,
                                                       repr=False, compare=False)
    static_stress_components: Optional[frozenset[str]] = field(default=None, kw_only=True, repr=False)

    def get_target_stress(self, component: str, unit: str = "bar") -> float:
        """Return one resolved stress component in the requested unit."""
        return pressure_from_eVA3(self.target_stress[component], unit)

    def get_temperature(self, state: StateLike) -> float:
        """Compute instantaneous temperature using active particle DOF."""
        return _temperature(state, self.constraints)

    def particle_dof(self, state: StateLike) -> int:
        """Return particle thermal degrees of freedom after constraints."""
        return particle_dof(state, self.constraints)


class SimulationContext:
    """Simulation settings with optional temperature and stress schedules."""

    def __init__(
        self,
        target_temp: Optional[float] = None,
        target_stress: Optional[TargetStress] = None,
        constraints: Optional[List[ConstraintLike]] = None,
    ) -> None:
        """Initialize simulation specifications."""
        if target_stress is not None and not isinstance(target_stress, TargetStress):
            raise TypeError("target_stress must be a TargetStress or None")
        self.target_temp: Optional[float] = target_temp
        self.target_stress = target_stress
        self.constraints: List[ConstraintLike] = (
            constraints if constraints is not None else []
        )

    def _scope_components(self):
        return (self.target_temp, self.target_stress)

    def update_target_stress(self, components: Mapping[str, object], unit: str = "bar") -> None:
        """Set the named pressure curves and keep the others on their original clock."""
        if not components:
            return
        changes = TargetStress(components, unit=unit)
        current = self.target_stress
        if current is None:
            self.target_stress = changes
            return
        # A new specification marks a loading-stage change for prepared drivers.
        merged = dict(current._schedules)
        for name, schedule in changes._schedules.items():
            merged[name] = schedule.in_units_of(current._factor)
        updated = copy(current)
        updated._schedules = MappingProxyType(merged)
        self.target_stress = updated

    def resolve(self, *, step: int, time: float) -> ResolvedSimulationContext:
        """Resolve scheduled targets into numeric values for one MD step."""
        static_stress_components = None
        if self.target_stress is None:
            target_stress = MappingProxyType({})
            target_stress_is_static = True
        else:
            target_stress = self.target_stress.resolve(step=step, time=time)
            target_stress_is_static = self.target_stress.is_static
            # Only the declarative resolvers certify individual components of a
            # scheduled target. Custom resolvers can supply their own metadata.
            if (not target_stress_is_static
                    and getattr(self.resolve, "__func__", None) is _RESIDENT_RESOLVERS[0]
                    and getattr(self.target_stress.resolve, "__func__", None) is _RESIDENT_RESOLVERS[1]
                    and type(self.target_stress).is_static is _DECLARED_STRESS_STATIC):
                static_stress_components = frozenset(
                    name for name, schedule in self.target_stress._schedules.items()
                    if _is_constant_schedule(schedule.source)
                )

        temperature = self.target_temp
        value_at = getattr(temperature, "value_at", None)
        if callable(value_at):
            target_temp = value_at(step=step, time=time)
            reference_target_temp = value_at(step=0, time=0.0)
            target_temp_is_static = _is_constant_schedule(temperature)
        else:
            target_temp = reference_target_temp = temperature
            target_temp_is_static = True

        return ResolvedSimulationContext(
            target_temp=target_temp,
            target_stress=target_stress,
            target_stress_is_static=target_stress_is_static,
            target_stress_spec=self.target_stress,
            static_stress_components=static_stress_components,
            constraints=tuple(self.constraints),
            reference_target_temp=reference_target_temp,
            target_temp_is_static=target_temp_is_static,
        )

    def get_temperature(self, state: StateLike) -> float:
        """Compute instantaneous temperature using active particle DOF."""
        return _temperature(state, self.constraints)

    def particle_dof(self, state: StateLike) -> int:
        """Return particle thermal degrees of freedom after constraints."""
        return particle_dof(state, self.constraints)


# Original declarative resolvers also eligible for native execution.
_RESIDENT_RESOLVERS = (SimulationContext.resolve, TargetStress.resolve)
_DECLARED_STRESS_STATIC = TargetStress.is_static

# Original thermal methods eligible for native execution.
_RESIDENT_THERMAL_METHODS = {
    cls: (cls.get_temperature, cls.particle_dof)
    for cls in (SimulationContext, ResolvedSimulationContext)
}
