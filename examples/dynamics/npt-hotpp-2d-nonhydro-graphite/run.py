"""HOTPP 2D sp2-carbon NPT verification example."""

import argparse
from pathlib import Path

import cupy as cp
import numpy as np
from ase import Atoms
from ase.build import graphene
from ase.build.supercells import make_supercell

from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.ensembles.barostat import BarostatConfig
from pydyn.ensembles.npt import MTTKNPT
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.initializer import MaxwellBoltzmannDistribution
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.observers import TableLogger
from pydyn.state import State


EXAMPLE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXAMPLE_DIR.parents[1] / "assets" / "hotpp-carbon"
DT = 0.0005
DEFAULT_P_TAU = 1000.0 * DT


def build_orthorhombic_sp2_carbon(
    nx,
    ny,
    layers,
    vacuum,
    interlayer,
):
    """Build an orthorhombic graphene or few-layer graphite slab."""
    layer = graphene(formula="C2", a=2.46, vacuum=None)
    layer = make_supercell(layer, [[1, 0, 0], [1, 2, 0], [0, 0, 1]])
    layer = layer.repeat((nx, ny, 1))
    cell = layer.cell.array.copy()
    cell[2] = [0.0, 0.0, vacuum]

    symbols = []
    positions = []
    shift = 0.5 * cell[0] / nx
    for index in range(layers):
        offset = np.asarray([0.0, 0.0, index * interlayer])
        if index % 2 == 1:
            offset = offset + shift
        symbols.extend(layer.get_chemical_symbols())
        positions.extend(layer.positions + offset)

    atoms = Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.center(axis=2)
    atoms.pbc = (True, True, False)
    return atoms


def stress_component(sim, i, j):
    return float(sim.ensemble.get_stress(sim.state, sim.conditions, "GPa")[i, j])


def conserved_energy(sim):
    value = sim.ensemble.get_conserved_energy(sim.state, sim.conditions)
    if value is None:
        return float("nan")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--nx", type=int, default=6)
    parser.add_argument("--ny", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--vacuum", type=float, default=25.0)
    parser.add_argument("--interlayer", type=float, default=3.35)
    parser.add_argument("--px", type=float, default=1.0)
    parser.add_argument("--py", type=float, default=-1.0)
    parser.add_argument("--p-tau", type=float, default=DEFAULT_P_TAU)
    parser.add_argument("--t-tau", type=float, default=0.1)
    parser.add_argument("--cutoff", type=float, default=3.0)
    parser.add_argument("--max-neighbors", type=int, default=30)
    parser.add_argument(
        "--model",
        type=Path,
        default=ASSETS_DIR / "model.pt",
    )
    parser.add_argument("--outdir", type=Path, default=EXAMPLE_DIR / "outputs")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    atoms = build_orthorhombic_sp2_carbon(
        args.nx,
        args.ny,
        args.layers,
        args.vacuum,
        args.interlayer,
    )
    state = State().from_atoms(atoms)
    context = SimulationContext(
        target_temp=args.temperature,
        target_stress=TargetStress.constant(
            {"x": args.px, "y": args.py},
            unit="GPa",
        ),
        constraints=[RemoveCOMMomentum()],
    )

    neighbor_list = CudaNeighborList(
        state.N,
        args.max_neighbors,
        args.cutoff,
    )
    force_model = MiaoForceModel(neighbor_list, str(args.model))
    force_evaluator = ForceEvaluator.from_model(force_model)
    ensemble = MTTKNPT(
        t_tau=args.t_tau,
        barostat=BarostatConfig(("x", "y"), "none", p_tau=args.p_tau),
        force_evaluator=force_evaluator,
    )

    quantities = {
        "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
        "conserveE": conserved_energy,
        "Lx": lambda sim: float(sim.state.box[0, 0]),
        "Ly": lambda sim: float(sim.state.box[1, 1]),
        "Lz": lambda sim: float(sim.state.box[2, 2]),
        "Pxx": lambda sim: stress_component(sim, 0, 0),
        "Pyy": lambda sim: stress_component(sim, 1, 1),
        "Pxy": lambda sim: stress_component(sim, 0, 1),
        "targetPxx": lambda sim: sim.conditions.get_target_stress("x", "GPa"),
        "targetPyy": lambda sim: sim.conditions.get_target_stress("y", "GPa"),
    }

    from pydyn.simulation import Simulation

    interval = max(1, args.steps // 20)
    sim = Simulation(
        state=state,
        context=context,
        dt=DT,
        initializer=[MaxwellBoltzmannDistribution(args.temperature)],
        ensemble=ensemble,
        observers=[
            TableLogger(args.outdir / "log.txt", quantities, interval=interval),
        ],
    )

    initial_box = cp.asnumpy(state.box)
    sim.run(args.steps)
    sim.finalize()
    final_box = cp.asnumpy(state.box)

    print(f"atoms={state.N}, layers={args.layers}, steps={args.steps}")
    print("initial box:")
    print(initial_box)
    print("final box:")
    print(final_box)


if __name__ == "__main__":
    main()
