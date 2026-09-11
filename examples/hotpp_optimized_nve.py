"""Run the opt-in PyDyn + HotPP final-efficiency NVE path."""

from __future__ import annotations

import argparse
from pathlib import Path


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--structure", type=Path, required=True)
parser.add_argument(
    "--model",
    type=Path,
    required=True,
    help="trusted eager HotPP model produced with torch.save(model)",
)
parser.add_argument("--steps", type=int, default=10000)
parser.add_argument("--temperature", type=float, default=300.0)
parser.add_argument("--dt-fs", type=float, default=1.0)
parser.add_argument("--skin", type=float, default=1.0)
parser.add_argument("--max-neighbors", type=int, default=64,
                    help="initial neighbor capacity statistic; the FP64 builder never truncates to this value")
parser.add_argument("--capacity-factor", type=float, default=1.2)
parser.add_argument("--fuse-radial", action="store_true", help="fold supported frozen radial linear maps")
parser.add_argument("--outdir", type=Path, default=Path("outputs/hotpp-optimized-nve"))
args = parser.parse_args()

import torch
from ase.io import read

from pydyn.context import SimulationContext
from pydyn.ensembles.optimized_verlet import OptimizedVelocityVerlet
from pydyn.forces import ForceEvaluator
from pydyn.forces.hotpp_force import OptimizedMiaoForceModel
from pydyn.forces.properties import POTENTIAL_ENERGY
from pydyn.initializer import MaxwellBoltzmannDistribution
from pydyn.neighbors.verlet_cuda_neighbor import VerletCudaNeighborList
from pydyn.observers import TableLogger, TrajectoryWriter
from pydyn.simulation import Simulation
from pydyn.state import State


if args.steps < 1 or args.dt_fs <= 0:
    parser.error("--steps and --dt-fs must be positive")

atoms = read(args.structure)
state = State().from_atoms(atoms)
model = torch.load(args.model, map_location="cuda", weights_only=False)
raw_cutoff = model.cutoff
cutoff = float(
    raw_cutoff.detach().cpu().item()
    if hasattr(raw_cutoff, "detach")
    else raw_cutoff
)
neighbor = VerletCudaNeighborList(
    state.N,
    args.max_neighbors,
    cutoff,
    skin=args.skin,
)
force_model = OptimizedMiaoForceModel(
    neighbor, model, capacity_factor=args.capacity_factor, fuse_radial=args.fuse_radial,
)
force_evaluator = ForceEvaluator.from_model(force_model)
ensemble = OptimizedVelocityVerlet(force_evaluator)
context = SimulationContext(target_temp=args.temperature, constraints=[])

args.outdir.mkdir(parents=True, exist_ok=True)
interval = max(1, args.steps // 100)
logger = TableLogger(
    args.outdir / "log.txt",
    {
        "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
        "Epot": lambda sim: float(
            # Observers run immediately after the final force evaluation.
            force_model.results[POTENTIAL_ENERGY]
        ),
    },
    interval=interval,
)
trajectory = TrajectoryWriter(
    args.outdir / "trajectory.xyz",
    interval=interval,
)
simulation = Simulation(
    state=state,
    context=context,
    dt=args.dt_fs * 0.001,
    initializer=[MaxwellBoltzmannDistribution(target_temp=args.temperature)],
    ensemble=ensemble,
    observers=[logger, trajectory],
)
simulation.run(args.steps)
simulation.finalize()
