import argparse
from pathlib import Path


EXAMPLE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXAMPLE_DIR.parents[1] / "assets" / "hotpp-carbon"
DEFAULT_TEMPERATURE = 300
DT = 0.001

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=10000)
parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
parser.add_argument("--outdir", type=Path, default=EXAMPLE_DIR / "outputs")
args = parser.parse_args()

from ase.io import read

from pydyn.constraints import RemoveCOMMomentum
from pydyn.context import SimulationContext
from pydyn.ensembles.nvt import NVTNoseHoover
from pydyn.forces import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.initializer import MaxwellBoltzmannDistribution
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from pydyn.observers import TableLogger, TrajectoryWriter
from pydyn.simulation import Simulation
from pydyn.state import State


args.outdir.mkdir(parents=True, exist_ok=True)

atoms = read(EXAMPLE_DIR / "carbon.xyz")
print(atoms)
state = State().from_atoms(atoms)

context = SimulationContext(
    target_temp=args.temperature,
    constraints=[RemoveCOMMomentum()],
)

nb = CudaNeighborList(len(atoms), 30, 3.0)
force_model = MiaoForceModel(nb, str(ASSETS_DIR / "model.pt"))
force_evaluator = ForceEvaluator.from_model(force_model)

ensemble = NVTNoseHoover(t_tau=100 * DT, force_evaluator=force_evaluator)

log_observer = TableLogger(
    args.outdir / "log.txt",
    {
        "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
        "conserveE": lambda sim: sim.ensemble.get_conserved_energy(
            sim.state, sim.conditions
        ),
    },
    interval=100,
)
atoms_dump = TrajectoryWriter(args.outdir / "trajectory.xyz", interval=1000)

sim = Simulation(
    state=state,
    ensemble=ensemble,
    context=context,
    initializer=[MaxwellBoltzmannDistribution(target_temp=args.temperature)],
    observers=[log_observer, atoms_dump],
    dt=DT,
)

sim.run(args.steps)
sim.finalize()
