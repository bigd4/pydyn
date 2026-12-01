"""SimulationContext unit conversion tests."""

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
from pydyn.schedules import Constant, LinearRamp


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


@pytest.mark.parametrize(
    "target,current,reference,is_static",
    [
        (None, None, None, True),
        (300.0, 300.0, 300.0, True),
        (Constant(300.0), 300.0, 300.0, True),
        (LinearRamp(300.0, 600.0, 0.0, 2.0), 450.0, 300.0, False),
    ],
)
def test_context_resolves_temperature_and_schedule_type(
    target, current, reference, is_static
):
    resolved = SimulationContext(target).resolve(step=5, time=1.0)

    assert resolved.target_temp == current
    assert resolved.reference_target_temp == reference
    assert resolved.target_temp_is_static is is_static


def test_resolved_context_preserves_positional_reference_temperature():
    resolved = ResolvedSimulationContext(300.0, {}, True, (), 275.0)

    assert resolved.reference_target_temp == 275.0
    assert resolved.target_temp_is_static


def test_context_reports_particle_dof_after_constraints(mock_state):
    context = SimulationContext(
        target_temp=300.0,
        constraints=[RemoveCOMMomentum()],
    )
    expected_dof = 3 * mock_state.N - 3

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
