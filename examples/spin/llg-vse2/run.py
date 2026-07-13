import argparse
from pathlib import Path


dt = 0.001
EXAMPLE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXAMPLE_DIR.parents[1] / "assets" / "vse2"
parser = argparse.ArgumentParser()
parser.add_argument("temperature", nargs="?", type=float, default=300.0)
parser.add_argument("--steps", type=int, default=50000)
parser.add_argument("--outdir", type=Path, default=EXAMPLE_DIR / "outputs")
args = parser.parse_args()

import cupy as cp
from ase.io import read

from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext
from pydyn.ensembles.spin import SpinLLG
from pydyn.forces import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.initializer import MaxwellBoltzmannDistribution
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.observers import TableLogger, TrajectoryWriter
from pydyn.simulation import Simulation
from pydyn.state import SpinExtension, State


args.outdir.mkdir(parents=True, exist_ok=True)

atoms = read(ASSETS_DIR / "VSe2.traj")
print(atoms)
state = State(extensions=[SpinExtension()]).from_atoms(atoms)

context = SimulationContext(
    target_temp=args.temperature,
    constraints=[RemoveCOMMomentum()],
)

nb = CudaNeighborList(len(atoms), 60, 6.0)
force_model = MiaoForceModel(nb, str(ASSETS_DIR / "model.pt"), spin=True)
force_evaluator = ForceEvaluator.from_model(force_model)

ensemble = SpinLLG(force_evaluator=force_evaluator)


def mu_B(state):
    n = cp.linalg.norm(state.spin.magnetic_moment)
    return float(n)


log_observer = TableLogger(
    args.outdir / "log.txt",
    {
        "targetTemp": lambda sim: sim.conditions.target_temp,
        "SpinTemp": lambda sim: sim.state.spin.get_spin_temperature(
            sim.state, sim.conditions, sim.ensemble.force_evaluator
        ),
        "mu_B": lambda sim: mu_B(sim.state),
    },
    interval=100,
)
atoms_dump = TrajectoryWriter(args.outdir / "trajectory.xyz", interval=100)

sim = Simulation(
    state=state,
    ensemble=ensemble,
    context=context,
    initializer=[MaxwellBoltzmannDistribution(target_temp=args.temperature)],
    observers=[log_observer, atoms_dump],
    dt=dt,
)

sim.run(args.steps)
sim.finalize()
