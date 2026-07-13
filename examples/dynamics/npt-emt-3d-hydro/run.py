"""Directional NPT examples using the lightweight ASE EMT potential."""

import argparse
from pathlib import Path


DT = 0.0005
EXAMPLE_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode",
    choices=("iso", "slab", "aniso", "shear", "ramp"),
    default="iso",
)
parser.add_argument("--steps", type=int, default=200)
parser.add_argument("--temperature", type=float, default=300.0)
parser.add_argument("--outdir", type=Path, default=EXAMPLE_DIR / "outputs")
args = parser.parse_args()

import cupy as cp
from ase.build import bulk

from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext, TargetStress
from pydyn.ensembles.barostat import BarostatConfig
from pydyn.ensembles.npt import MTTKNPT
from pydyn.forces.emt_force import EMTForceModel
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.initializer import MaxwellBoltzmannDistribution
from pydyn.observers import TableLogger, TrajectoryWriter
from pydyn.schedules import LinearRamp
from pydyn.simulation import Simulation
from pydyn.state import State


def setup_mode(mode, duration):
    if mode == "iso":
        return (
            TargetStress.constant(
                {"x": 10.0, "y": 10.0, "z": 10.0},
                unit="GPa",
            ),
            BarostatConfig.iso(p_tau=0.05),
            False,
        )
    if mode == "slab":
        return (
            TargetStress.constant({"x": 0.0, "y": 0.0}, unit="GPa"),
            BarostatConfig(("x", "y"), "xy", p_tau=0.05),
            True,
        )
    if mode == "aniso":
        return (
            TargetStress.constant({"x": 10.0, "y": -2.0}, unit="GPa"),
            BarostatConfig(("x", "y"), "none", p_tau=0.05),
            False,
        )
    if mode == "shear":
        return (
            TargetStress.constant({"xy": 5.0}, unit="GPa"),
            BarostatConfig(("xy",), "none", p_tau=0.05),
            True,
        )
    ramp = LinearRamp(0.0, 10.0, 0.0, duration)
    return (
        TargetStress({"x": ramp, "y": ramp}, unit="GPa"),
        BarostatConfig(("x", "y"), "xy", p_tau=0.05),
        True,
    )


args.outdir.mkdir(parents=True, exist_ok=True)
target_stress, barostat, use_slab = setup_mode(
    args.mode,
    max(args.steps * DT, DT),
)

atoms = bulk("Cu", "fcc", a=3.70, cubic=True)
if use_slab:
    cell = atoms.cell.array.copy()
    cell[2] *= 3.0
    atoms.set_cell(cell, scale_atoms=False)

state = State().from_atoms(atoms)
context = SimulationContext(
    target_temp=args.temperature,
    target_stress=target_stress,
    constraints=[RemoveCOMMomentum()],
)
force_evaluator = ForceEvaluator.from_model(EMTForceModel())
ensemble = MTTKNPT(
    t_tau=0.05,
    barostat=barostat,
    force_evaluator=force_evaluator,
)

component_indices = {
    "x": (0, 0),
    "y": (1, 1),
    "z": (2, 2),
    "xy": (0, 1),
    "xz": (0, 2),
    "yz": (1, 2),
}


def stress_component(sim, component):
    i, j = component_indices[component]
    return float(sim.ensemble.get_stress(sim.state, sim.conditions, "GPa")[i, j])


quantities = {
    "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
    "conserveE": lambda sim: sim.ensemble.get_conserved_energy(
        sim.state,
        sim.conditions,
    ),
    "Lx": lambda sim: float(sim.state.box[0, 0]),
    "Ly": lambda sim: float(sim.state.box[1, 1]),
    "Lz": lambda sim: float(sim.state.box[2, 2]),
}
for name in barostat.components:
    quantities[f"P{name}"] = (
        lambda sim, component=name: stress_component(sim, component)
    )
    quantities[f"targetP{name}"] = (
        lambda sim, component=name: sim.conditions.get_target_stress(
            component,
            "GPa",
        )
    )

interval = max(1, args.steps // 20)
sim = Simulation(
    state=state,
    context=context,
    dt=DT,
    initializer=[MaxwellBoltzmannDistribution(args.temperature)],
    ensemble=ensemble,
    observers=[
        TableLogger(args.outdir / "log.txt", quantities, interval=interval),
        TrajectoryWriter(args.outdir / "trajectory.xyz", interval=interval),
    ],
)

initial_box = cp.asnumpy(state.box)
sim.run(args.steps)
sim.finalize()
print(f"mode={args.mode}, steps={args.steps}")
print("initial box:")
print(initial_box)
print("final box:")
print(cp.asnumpy(state.box))
