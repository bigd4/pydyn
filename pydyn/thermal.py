"""Thermodynamic property calculations for simulations.
模拟的热力学性质计算。

This module provides the Thermal class for computing and monitoring
thermodynamic properties during molecular dynamics simulations.
"""

from typing import Any, Callable


class Thermal:
    """Compute thermodynamic properties during a simulation.
    在模拟期间计算热力学性质。

    Provides convenient access to thermodynamic quantities such as
    kinetic energy and temperature by querying the simulation state
    and context.
    / 通过查询模拟状态和环境，提供对动能和温度等热力学量的便捷访问。

    Attributes:
        sim: Simulation object to monitor. / 要监视的模拟对象。
    """

    def __init__(self, sim: Any) -> None:
        """Initialize the thermal property calculator.
        初始化热力学性质计算器。

        Args:
            sim: Simulation object with state and context.
                / 具有状态和环境的模拟对象。
        """
        self.sim: Any = sim

    def _ensemble_method(self, name: str) -> Callable[..., Any] | None:
        method = getattr(getattr(self.sim, "ensemble", None), name, None)
        return method if callable(method) else None

    def _resolved_conditions(self) -> Any:
        context = self.sim.context
        resolve = getattr(context, "resolve", None)
        if callable(resolve):
            # After a step, sim.conditions still describes the start of that step.
            return resolve(
                step=getattr(self.sim, "step_count", 0),
                time=getattr(self.sim, "time", 0.0),
            )
        return context

    @property
    def kinetic_energy(self) -> float:
        """Get the physical kinetic energy in eV.
        获取物理动能（eV）。

        Use the ensemble's kinetic estimator when provided. For ring polymers
        this is the centroid-virial estimator, ``K_cv``.
        """
        estimate = self._ensemble_method("get_kinetic_energy")
        if estimate is not None:
            return estimate(self.sim.state, self._resolved_conditions())
        return self.centroid_kinetic_energy

    @property
    def centroid_kinetic_energy(self) -> float:
        """Get the kinetic energy of the momenta in ``state.local.p`` in eV."""
        return self.sim.state.kinetic_energy

    @property
    def temperature(self) -> float:
        """Get the instantaneous momentum-based temperature in kelvin."""
        return self.centroid_temperature

    @property
    def centroid_temperature(self) -> float:
        """Get the current instantaneous temperature.
        获取当前的瞬时温度。

        Computed from the momenta in ``state.local.p`` and degrees of freedom,
        taking into account any active constraints.
        / 从动能和自由度计算，考虑任何活跃的约束。

        Returns:
            Instantaneous temperature in Kelvin.
            / 瞬时温度（开尔文）。
        """
        return self.sim.context.get_temperature(self.sim.state)

    @property
    def target_temperature(self) -> float | None:
        """Get the target temperature in kelvin at the current simulation clock."""
        return getattr(self._resolved_conditions(), "target_temp", None)

    def get_pressure(self, unit: str | None = None) -> float | None:
        """Get scalar pressure, or ``None`` when the diagnostic is unavailable.

        The default preserves the ensemble's native unit. With an explicit
        unit, take one third of the trace of the stress in that unit.
        """
        if unit is not None:
            stress = self.get_stress(unit)
            return None if stress is None else float(stress.trace() / 3)
        measure = self._ensemble_method("get_pressure")
        if measure is None:
            return None
        return measure(self.sim.state, self._resolved_conditions())

    def get_stress(self, unit: str = "GPa") -> Any:
        """Get the ensemble stress tensor in the requested unit, if available.

        The built-in ensembles report compression as positive and support
        ``GPa``, ``bar`` and ``eV/A^3``.
        """
        measure = self._ensemble_method("get_stress")
        if measure is None:
            return None
        return measure(self.sim.state, self._resolved_conditions(), unit=unit)
