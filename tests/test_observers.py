"""Tests for standard observer implementations."""

import io
import math

import cupy as cp
import pytest
from ase.io import read

from pydyn.context import ResolvedSimulationContext
from pydyn.observers import (
    CheckpointWriter,
    ConsoleLogger,
    HistoryRecorder,
    StateValidator,
    TableLogger,
    TrajectoryWriter,
)
from pydyn.state import State


class DummyDriver:
    def __init__(self, state=None):
        self.step_count = 0
        self.time = 0.0
        self.state = state if state is not None else State(
            r=cp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            p=cp.zeros((2, 3)),
            m=cp.ones(2),
            box=cp.eye(3) * 5.0,
            atomic_number=cp.asarray([6, 6]),
            pbc=cp.asarray([False, False, False]),
        )
        self.conditions = ResolvedSimulationContext(
            target_temp=300.0,
            target_stress={},
            target_stress_is_static=True,
            constraints=(),
        )


def test_table_logger_writes_scalar_columns(tmp_path):
    driver = DummyDriver()
    driver.step_count = 2
    logger = TableLogger(
        tmp_path / "thermo.tsv",
        {
            "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
            "Answer": lambda sim: cp.asarray(42.0),
        },
        interval=2,
    )

    logger.initialize()
    logger(driver)
    logger.finalize()

    lines = (tmp_path / "thermo.tsv").read_text().splitlines()
    assert lines[0] == "Time\tStep\tTemp\tAnswer"
    assert lines[1].split()[1:] == ["2", "0.000000e+00", "4.200000e+01"]


def test_console_logger_prints_header_and_rows():
    stream = io.StringIO()
    logger = ConsoleLogger(
        {"StepValue": lambda sim: sim.step_count},
        interval=1,
        stream=stream,
    )
    driver = DummyDriver()

    logger(driver)
    driver.step_count = 1
    logger(driver)

    lines = stream.getvalue().splitlines()
    assert lines[0] == "Step\tStepValue"
    assert lines[1] == "0\t0.000000e+00"
    assert lines[2] == "1\t1.000000e+00"


def test_history_recorder_keeps_rows_in_memory():
    recorder = HistoryRecorder(
        {
            "Temp": lambda sim: 300.0,
            "MaybeEnergy": lambda sim: None,
        },
        interval=2,
    )
    driver = DummyDriver()

    for step in range(1, 5):
        driver.step_count = step
        recorder(driver)

    assert recorder.records[0]["Step"] == 2
    assert recorder.records[0]["Temp"] == 300.0
    assert math.isnan(recorder.records[0]["MaybeEnergy"])
    assert recorder.records[1]["Step"] == 4
    assert recorder.records[1]["Temp"] == 300.0
    assert math.isnan(recorder.records[1]["MaybeEnergy"])


def test_default_state_validator_follows_live_atom_fields():
    driver = DummyDriver()
    validator = StateValidator()
    validator(driver)
    driver.state.local.p = driver.state.local.p.copy()
    driver.step_count += 1
    validator(driver)
    assert validator.fields == ("local.r", "local.p", "box")


def test_state_validator_raises_on_nonfinite_state_value():
    driver = DummyDriver()
    driver.state.local.r[0, 0] = cp.nan
    validator = StateValidator(fields=("local.r",))

    with pytest.raises(FloatingPointError, match=r"state\.local\.r"):
        validator(driver)


def test_trajectory_writer_writes_frames(tmp_path):
    driver = DummyDriver()
    writer = TrajectoryWriter(tmp_path / "trajectory.xyz", interval=1)

    writer(driver)
    driver.step_count = 1
    driver.state.local.r[0, 0] = 0.25
    writer(driver)

    frames = read(tmp_path / "trajectory.xyz", ":")
    assert len(frames) == 2
    assert frames[1].positions[0, 0] == pytest.approx(0.25)


def test_checkpoint_writer_overwrites_single_frame(tmp_path):
    driver = DummyDriver()
    writer = CheckpointWriter(tmp_path / "checkpoint.xyz", interval=1)

    writer(driver)
    driver.step_count = 1
    driver.state.local.r[0, 0] = 0.5
    writer(driver)

    frames = read(tmp_path / "checkpoint.xyz", ":")
    assert len(frames) == 1
    assert frames[0].positions[0, 0] == pytest.approx(0.5)
