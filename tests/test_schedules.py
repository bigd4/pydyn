"""Tests for simulation-time schedules."""

import pytest

from pydyn.schedules import Constant, LinearRamp, PiecewiseConstant, as_schedule


def test_constant_returns_same_value_for_any_clock():
    schedule = Constant(3.5)

    assert schedule.value_at(step=0, time=0.0) == pytest.approx(3.5)
    assert schedule.value_at(step=99, time=12.0) == pytest.approx(3.5)


def test_linear_ramp_uses_absolute_time_and_clamps():
    ramp = LinearRamp(start=1.0, stop=5.0, start_time=2.0, end_time=6.0)

    assert ramp.value_at(step=0, time=0.0) == pytest.approx(1.0)
    assert ramp.value_at(step=10, time=4.0) == pytest.approx(3.0)
    assert ramp.value_at(step=20, time=8.0) == pytest.approx(5.0)


def test_piecewise_constant_selects_latest_point():
    schedule = PiecewiseConstant(((0.0, 1.0), (2.0, 3.0), (5.0, -1.0)))

    assert schedule.value_at(step=0, time=1.0) == pytest.approx(1.0)
    assert schedule.value_at(step=0, time=2.0) == pytest.approx(3.0)
    assert schedule.value_at(step=0, time=9.0) == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "factory,match",
    [
        (
            lambda: LinearRamp(0.0, 1.0, start_time=2.0, end_time=2.0),
            "end_time",
        ),
        (lambda: PiecewiseConstant(()), "at least one"),
        (
            lambda: PiecewiseConstant(((1.0, 0.0), (1.0, 2.0))),
            "strictly increasing",
        ),
        (lambda: Constant(float("nan")), "finite"),
    ],
)
def test_invalid_schedule_inputs_are_rejected(factory, match):
    with pytest.raises(ValueError, match=match):
        factory()


def test_as_schedule_wraps_scalars_and_preserves_schedules():
    custom = LinearRamp(0.0, 1.0, 0.0, 1.0)

    assert as_schedule(2.0) == Constant(2.0)
    assert as_schedule(custom) is custom


def test_as_schedule_rejects_objects_without_schedule_protocol():
    with pytest.raises(TypeError, match="real number or Schedule"):
        as_schedule(object())
