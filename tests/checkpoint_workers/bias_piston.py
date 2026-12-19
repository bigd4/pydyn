"""Restart MetaD after keeping the particle thermostat and starting a new piston."""

import argparse
from pathlib import Path

import cupy as cp
import numpy as np
import pytest
from ase.io import read

from pydyn.bias import PyGASForceModel
from pydyn.bias.base.artifact import manifest_path_for
from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT, Simulation
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.forces.properties import FORCES
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.state import State
from tests.gpu_checks.sampling.engine import HarmonicPair, make_sim
from tests.gpu_checks.sampling.models import STRUCTURE, fixture_config, make_bundle
from .bias_pressure import check_boundary, snapshot


def production(artifact, source, *, reverse_alias=False):
    if source == "direct":
        state = State().from_atoms(read(STRUCTURE))
        state.local.p = cp.asarray([[0.3, 0.2, 0.1], [-0.3, -0.2, -0.1]], dtype=cp.float64)
    else:
        warm, _, _ = make_sim(artifact, fixture_config("metad"), "nvt" if source == "alias" else source)
        warm.run(4)
        state = warm.state.copy()
        warm.finalize()
        if source == "npt":
            state.remove_extension("mttk_barostat")
    if source == "alias":
        thermostat = state.nh_thermostat
        if reverse_alias:
            state.remove_extension("nh_thermostat")
        state.register_extension(thermostat, name="particle_bath")
        if reverse_alias:
            state.register_extension(thermostat, name="nh_thermostat")
    assert state.has_extension("nh_thermostat") == (source != "direct")
    assert not state.has_extension("mttk_barostat")
    bias = PyGASForceModel(artifact, fixture_config("metad"), CudaNeighborList(2, 8, 3.0))
    forces = ForceEvaluator.from_model(LinearCombinationForceModel(
        {"physical": HarmonicPair(), "bias": bias}))
    context = SimulationContext(
        target_temp=300.0, constraints=[RemoveCOMMomentum()],
        target_stress=TargetStress.constant(dict.fromkeys("xyz", 1.0), unit="GPa"))
    ensemble = MTTKNPT(0.1, BarostatConfig.iso(1.0), forces)
    return Simulation(state, context, 0.0001, [], ensemble, hooks=[bias]), bias


def frames(sim, bias, *, resumed):
    for step in (4, 5, 6):
        if step > 4:
            sim.step()
        # A force query at deposition must reuse the committed pre-hill packet.
        bias.compute(sim.state, sim.conditions, [FORCES])
        check_boundary(sim, bias, step, step - 4 if resumed else step + 1)
        yield step, dict(snapshot(sim, bias), bias_force=cp.asnumpy(bias.results[FORCES]))


def save_and_continue(root, artifact, source):
    sim, bias = production(artifact, source)
    sim.run(4)
    sim.save_checkpoint(root / f"{source}.npz")
    for step, frame in frames(sim, bias, resumed=False):
        np.savez(root / f"{source}-{step}.npz", **frame)
    sim.finalize()


def resume(root, artifact, source, target):
    path = root / f"{source}.npz"
    if source == "alias":
        missing, unused = production(artifact, "nvt")
        initial = missing.state.local.r.copy()
        with pytest.raises(ValueError, match="component layout"):
            missing.restore_checkpoint(path)
        cp.testing.assert_array_equal(missing.state.local.r, initial)
        assert missing.step_count == 0 and not missing.state.has_extension("mttk_barostat")
        assert unused.runtime.last_step == -1
        missing.finalize()

    sim, bias = production(artifact, target, reverse_alias=target == "alias")
    state = sim.state
    sim.restore_checkpoint(path)
    assert sim.state is state
    if source == "alias":
        assert state.particle_bath is state.nh_thermostat
    for step, frame in frames(sim, bias, resumed=True):
        with np.load(root / f"{source}-{step}.npz", allow_pickle=False) as reference:
            np.testing.assert_equal(frame, dict(reference),
                                    err_msg=f"{path.name} -> {target} step {step}")
    sim.finalize()


def main(root, restarting):
    if not restarting:
        make_bundle(root, "metad", device="cuda")
    artifact = manifest_path_for(root / "metad")
    for source in ("direct", "nvt", "npt", "alias"):
        if restarting:
            resume(root, artifact, source, "alias" if source == "alias" else "direct")
        else:
            save_and_continue(root, artifact, source)
    if restarting:
        # Also load a direct NPT save into an independently equilibrated NVT copy.
        resume(root, artifact, "direct", "nvt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    main(args.root, args.resume)
