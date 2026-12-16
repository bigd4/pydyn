"""Restart MetaD after keeping the particle thermostat and starting a new piston."""

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from ase.io import read

from pydyn.bias import PyGASForceModel, load_checkpoint, save_checkpoint
from pydyn.bias.base.artifact import manifest_path_for
from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT, Simulation
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.forces.properties import FORCES
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.state import State
from tests.gpu_checks.sampling.engine import PHYSICAL_ID, HarmonicPair, make_sim
from tests.gpu_checks.sampling.models import STRUCTURE, fixture_config, make_bundle
from .bias_pressure import check_boundary, snapshot


class CheckpointPair(HarmonicPair):
    def checkpoint_identity(self):
        return {"potential": PHYSICAL_ID}


def production(artifact, source):
    if source == "direct":
        state = State().from_atoms(read(STRUCTURE))
        state.p = cp.asarray([[0.3, 0.2, 0.1], [-0.3, -0.2, -0.1]], dtype=cp.float64)
    else:
        warm, _, _ = make_sim(artifact, fixture_config("metad"), source)
        warm.run(4)
        state = warm.state.copy()
        warm.finalize()
        if source == "npt":
            state.remove_extension("mttk_barostat")
    assert state.has_extension("nh_thermostat") == (source != "direct")
    assert not state.has_extension("mttk_barostat")
    bias = PyGASForceModel(artifact, fixture_config("metad"), CudaNeighborList(2, 8, 3.0))
    forces = ForceEvaluator.from_model(LinearCombinationForceModel(
        {"physical": CheckpointPair(), "bias": bias}))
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
        check_boundary(sim, bias, step, step - 4 if resumed else step + 1, pressure_step=0)
        yield step, dict(snapshot(sim, bias), bias_force=cp.asnumpy(bias.results[FORCES]))


def save_and_continue(root, artifact, source):
    sim, bias = production(artifact, source)
    sim.run(4)
    pair = save_checkpoint(sim, bias, root / f"{source}.json", physical_id=PHYSICAL_ID)
    sim.save_checkpoint(root / f"{source}.npz")
    md = root / json.loads(pair.read_text())["files"]["md"]["path"]
    payload = torch.load(md, map_location="cpu", weights_only=True)
    assert (payload["schema"], payload["step"]) == ("pydyn-pygas-md-v2", 4)
    for step, frame in frames(sim, bias, resumed=False):
        np.savez(root / f"{source}-{step}.npz", **frame)
    sim.finalize()


def resume(root, artifact, source, target):
    for suffix in ("json", "npz"):
        path = root / f"{source}.{suffix}"
        sim, bias = production(artifact, target)
        state = sim.state
        if suffix == "json":
            load_checkpoint(sim, bias, path, physical_id=PHYSICAL_ID)
        else:
            sim.restore_checkpoint(path)
        assert sim.state is state
        for step, frame in frames(sim, bias, resumed=True):
            with np.load(root / f"{source}-{step}.npz", allow_pickle=False) as reference:
                np.testing.assert_equal(frame, dict(reference),
                                        err_msg=f"{path.name} -> {target} step {step}")
        sim.finalize()


def main(root, restarting):
    if not restarting:
        make_bundle(root, "metad", device="cuda")
    artifact = manifest_path_for(root / "metad")
    for source in ("direct", "nvt", "npt"):
        if restarting:
            resume(root, artifact, source, "direct")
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
