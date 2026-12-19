"""Save after a scheduled momentum adjustment and resume on the same GPU layout."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import cupy as cp
import numpy as np
from ase.build import bulk

from pydyn import ForceEvaluator, SimulationContext, State
from pydyn.dynamics import MaxwellBoltzmannDistribution, Simulation, VelocityVerlet
from pydyn.forces import EMTForceModel
from .boundaries import MomentumAdjustment
from .stage1 import SEED, assert_same, snapshot


def run(leg, checkpoint):
    resuming = leg == "resume"
    cp.random.seed(SEED + int(resuming))
    state = State().from_atoms(bulk("Cu", "fcc", a=3.70, cubic=True))
    sim = Simulation(
        state, SimulationContext(target_temp=300), 0.0005,
        [MaxwellBoltzmannDistribution()], VelocityVerlet(ForceEvaluator.from_model(EMTForceModel())),
        execution_scope="single_gpu",
    )
    control = MomentumAdjustment()
    observed, history = [], []

    def record(driver):
        assert driver.state is state and driver.execution_scope == "single_gpu"
        assert control.calls == driver.step_count // 2
        history.append(snapshot("nve", driver))

    sim.attach(control, interval=2)
    sim.attach(lambda driver: observed.append((driver.step_count, control.calls)), interval=3)
    sim.attach(record)
    if leg == "save":
        sim.checkpoint_every(4, checkpoint)
    with patch.object(cp.random, "standard_normal", wraps=cp.random.standard_normal) as draw:
        if resuming:
            sim.restore_checkpoint(checkpoint)
            assert sim.execution_scope == "single_gpu" and sim.state is state
            assert sim.step_count == 4 and control.loads == 1 and control.calls == 2
            assert not observed and not history
            history.append(snapshot("nve", sim))
        report = sim.prepare()
        assert report["execution_scope"] == "single_gpu" and report["execution_type"] == "fallback"
        if resuming:
            sim.step()
            sim.run(2)
        else:
            sim.run(4 if leg == "save" else 7)
        assert draw.call_count == int(not resuming)

    first, last = (4 if resuming else 1), (4 if leg == "save" else 7)
    assert observed == [(step, step // 2) for step in (3, 6) if first <= step <= last]
    assert [int(row["step"]) for row in history] == list(range(first, last + 1))
    sim.finalize()
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("leg", choices=("save", "resume"))
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if args.leg == "save":
        run("save", args.checkpoint)
        with np.load(args.checkpoint, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].tobytes())
        assert metadata["execution_scope"] == "single_gpu" and metadata["step"] == 4
    else:
        resumed = run("resume", args.checkpoint)
        continuous = run("continuous", args.checkpoint)
        # Saved boundary, first continued step, next control and observation, endpoint.
        for actual, expected in zip(resumed, continuous[3:], strict=True):
            assert_same(actual, expected)
