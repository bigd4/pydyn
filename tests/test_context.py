"""SimulationContext unit conversion tests."""

from dataclasses import replace

import pytest

from pydyn.constants import Constants
from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import (
    ResolvedSimulationContext,
    SimulationContext,
    TargetStress,
    pressure_from_eVA3,
    pressure_to_eVA3,
)
from pydyn.schedules import LinearRamp, PiecewiseConstant


def test_target_stress_is_stored_in_internal_units():
    context = SimulationContext(
        target_stress=TargetStress.constant({"x": 1.0}, unit="bar")
    )
    resolved = context.resolve(step=0, time=0.0)

    assert resolved.target_stress["x"] == pytest.approx(Constants.pV_to_e)
    assert resolved.get_target_stress("x", "bar") == pytest.approx(1.0)


def test_target_stress_accepts_gpa_boundary_unit():
    context = SimulationContext(
        target_stress=TargetStress.constant({"x": 1.0}, unit="GPa")
    )
    resolved = context.resolve(step=0, time=0.0)

    assert resolved.target_stress["x"] == pytest.approx(10000 * Constants.pV_to_e)
    assert resolved.get_target_stress("x", "GPa") == pytest.approx(1.0)
    assert resolved.get_target_stress("x", "bar") == pytest.approx(10000.0)


def test_target_stress_accepts_internal_unit_alias():
    context = SimulationContext(
        target_stress=TargetStress.constant({"xy": 0.25}, unit="eV/Ang^3")
    )
    resolved = context.resolve(step=0, time=0.0)

    assert resolved.target_stress["xy"] == pytest.approx(0.25)
    assert resolved.get_target_stress("xy", "eV/A^3") == pytest.approx(0.25)


def test_target_stress_converts_scheduled_gpa_values():
    target = TargetStress(
        {"x": LinearRamp(0.0, 2.0, 0.0, 10.0), "y": 1.0},
        unit="GPa",
    )

    resolved = target.resolve(step=5, time=5.0)

    assert pressure_from_eVA3(resolved["x"], "GPa") == pytest.approx(1.0)
    assert pressure_from_eVA3(resolved["y"], "GPa") == pytest.approx(1.0)


def test_context_resolves_numeric_conditions_without_mutating_specification():
    target = TargetStress(
        {"x": LinearRamp(0.0, 4.0, 0.0, 2.0)},
        unit="bar",
    )
    context = SimulationContext(target_temp=300.0, target_stress=target)

    first = context.resolve(step=0, time=0.0)
    last = context.resolve(step=2, time=2.0)

    assert isinstance(first, ResolvedSimulationContext)
    assert first.target_stress["x"] == pytest.approx(0.0)
    assert last.get_target_stress("x", "bar") == pytest.approx(4.0)
    assert context.target_stress is target
    assert not first.target_stress_is_static


def test_partial_pressure_update_keeps_unspecified_curve_on_original_clock():
    class SampledPressure:
        def __init__(self):
            self.calls = []

        def value_at(self, *, step, time):
            self.calls.append((step, time))
            return 100. + time

    observed = SampledPressure()
    initial = TargetStress({"x": 40., "y": observed}, unit="bar")
    context = SimulationContext(target_stress=initial)
    context.update_target_stress({"x": LinearRamp(0., 2., 0., 10.)}, unit="GPa")
    assert observed.calls == []
    resolved = context.resolve(step=7, time=5.)
    assert observed.calls == [(7, 5.)]
    assert resolved.get_target_stress("y", "bar") == pytest.approx(105.)
    assert resolved.get_target_stress("x", "GPa") == pytest.approx(1.)
    assert initial.resolve(step=7, time=5.)["x"] == pressure_to_eVA3(40., "bar")


def test_partial_pressure_update_installs_only_complete_valid_patch():
    context = SimulationContext()
    context.update_target_stress({"x": 1.0})
    initial = context.target_stress
    with pytest.raises(ValueError, match="Unsupported stress component"):
        context.update_target_stress({"x": 2., "bad": 3.})
    assert context.target_stress is initial
    context.update_target_stress({}, unit="GPa")
    assert context.target_stress is initial
    context.update_target_stress({"y": 3.}, unit="GPa")
    resolved = context.resolve(step=0, time=0.)
    assert resolved.get_target_stress("x", "bar") == pytest.approx(1.)
    assert resolved.get_target_stress("y", "GPa") == pytest.approx(3.)


def test_partial_pressure_update_preserves_target_resolver():
    class ShiftedTarget(TargetStress):
        def resolve(self, *, step, time):
            values = dict(super().resolve(step=step, time=time))
            values["x"] += self.shift
            return values

    initial = ShiftedTarget({"x": 1., "y": 2.}, unit="eV/A^3")
    initial.shift = 0.5
    context = SimulationContext(target_stress=initial)
    context.update_target_stress({"x": 3.}, unit="eV/A^3")
    assert context.resolve(step=0, time=0.).target_stress == {"x": 3.5, "y": 2.}
    assert initial.resolve(step=0, time=0.) == {"x": 1.5, "y": 2.}


@pytest.mark.parametrize(("gpa", "bar"), [
    (0.3, 3000.),
    (LinearRamp(0.3, 0.7, 1., 6.), LinearRamp(3000., 7000., 1., 6.)),
    (PiecewiseConstant(((0., 0.3), (2., 0.7))),
     PiecewiseConstant(((0., 3000.), (2., 7000.)))),
])
def test_partial_pressure_update_compares_coupled_curves_in_the_same_units(gpa, bar):
    context = SimulationContext(target_stress=TargetStress({"x": gpa, "y": gpa}, unit="GPa"))
    context.update_target_stress({"x": bar}, unit="bar")
    assert context.target_stress.same_schedule("x", "y")
    assert context.target_stress._compatible_coupled_schedules(("x", "y"))
    resolved = context.resolve(step=5, time=4.7)
    assert resolved.target_stress["x"] == resolved.target_stress["y"]
    context.update_target_stress({"x": gpa}, unit="bar")
    assert not context.target_stress.same_schedule("x", "y")
    assert not context.target_stress._compatible_coupled_schedules(("x", "y"))


def test_custom_context_preserves_dynamic_active_pressure():
    from pydyn.dynamics.ensembles.barostat import active_stress_is_static

    class DrivenContext(SimulationContext):
        def resolve(self, *, step, time):
            base = super().resolve(step=step, time=time)
            return replace(base, target_stress={**base.target_stress, "x": float(step)},
                           target_stress_is_static=False)

    # The inactive ramp makes the declaration dynamic, and the custom resolver
    # additionally drives x even though its declared schedule is constant.
    target = TargetStress({"x": 0., "z": LinearRamp(0., 1., 0., 1.)})
    ordinary = SimulationContext(target_stress=target).resolve(step=1, time=1.)
    driven = DrivenContext(target_stress=target).resolve(step=1, time=1.)
    assert active_stress_is_static(ordinary, ("x",))
    assert not active_stress_is_static(driven, ("x",))
    assert driven.target_stress["x"] == 1.


def test_context_reports_particle_dof_after_constraints(mock_state):
    context = SimulationContext(
        target_temp=300.0,
        constraints=[RemoveCOMMomentum()],
    )
    expected_dof = 3 * mock_state.n_global - 3

    assert context.particle_dof(mock_state) == expected_dof

    resolved = context.resolve(step=0, time=0.0)
    assert resolved.particle_dof(mock_state) == expected_dof


def test_target_stress_rejects_unknown_components():
    with pytest.raises(ValueError, match="Unsupported stress component"):
        TargetStress.constant({"xx": 1.0})


def test_target_stress_rejects_nonfinite_custom_schedule_result():
    class NonFiniteSchedule:
        def value_at(self, *, step, time):
            return float("inf")

    target = TargetStress({"x": NonFiniteSchedule()})

    with pytest.raises(ValueError, match="finite"):
        target.resolve(step=0, time=0.0)


def test_resolved_context_without_target_stress_uses_empty_mapping():
    resolved = SimulationContext(target_temp=300.0).resolve(step=0, time=0.0)

    assert resolved.target_stress == {}
    assert resolved.target_stress_is_static


def test_pressure_conversion_rejects_unknown_unit():
    with pytest.raises(ValueError, match="Unsupported pressure unit"):
        pressure_to_eVA3(1.0, "atm")

    with pytest.raises(ValueError, match="Unsupported pressure unit"):
        pressure_from_eVA3(1.0, "atm")
