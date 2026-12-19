"""Run one fixed-cell PIMD molecular-count umbrella with ASE EMT."""

import argparse
from functools import partial

from ase import Atoms
from ase.io import read

from pydyn import (
    EMTForceModel, FORCES, ForceEvaluator, POTENTIAL_ENERGY,
    RingPolymerExtension, SimulationContext, State, VIRIAL,
)
from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.centroid import CentroidBiasBeadEvaluator
from pydyn.bias.colvar_log import ColvarLogger
from pydyn.bias.colvars import CoordinationRestraint, MolecularCount, centroid_pairs
from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, RingPolymerInitializer, Simulation
from pydyn.observers import TrajectoryWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", help="ASE-readable structure (default: periodic H2 demo)")
    parser.add_argument("--target", type=float, required=True, help="window center in count units")
    width = parser.add_mutually_exclusive_group(required=True)
    width.add_argument("--kappa", type=float, help="spring constant in eV/count²")
    width.add_argument("--sigma", type=float, help="width in count units, with kappa = kB*T/sigma²")
    parser.add_argument("--beads", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=300.0, help="K")
    parser.add_argument("--dt-fs", type=float, default=0.2)
    parser.add_argument("--tau", type=float, default=0.1, help="PILE centroid damping time in ps")
    parser.add_argument("--d0", type=float, default=0.8, help="lower switching distance in Å")
    parser.add_argument("--dmax", type=float, default=1.1, help="upper switching distance in Å")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10, help="COLVAR and frame interval in steps")
    parser.add_argument("--colvar", default="workspace/pimd-umbrella/COLVAR")
    parser.add_argument("--trajectory", help="optional centroid extxyz output")
    parser.add_argument("--seed", type=int, default=2026, help="trajectory root seed")
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.d0 < args.dmax:
        parser.error("require steps >= 1 and 0 < d0 < dmax")

    # Place the default dimer across a periodic face. Its initial separation is
    # 0.91 Å, inside the switching interval.
    atoms = read(args.structure) if args.structure else Atoms(
        "H2", positions=[[0.35, 4.0, 4.0], [7.44, 4.0, 4.0]], cell=[8.0] * 3, pbc=True,
    )
    state = State().from_atoms(atoms)
    state.register_extension(RingPolymerExtension(P=args.beads))
    physical = BeadForceEvaluator(
        ForceEvaluator.from_model(EMTForceModel()), (FORCES, POTENTIAL_ENERGY, VIRIAL),
    )
    cv = MolecularCount(state.local.r.shape[0], LessThanCubic(args.d0, args.dmax))
    if args.kappa is None:
        restraint = CoordinationRestraint.from_sigma(cv, args.target, args.sigma, args.temperature)
    else:
        restraint = CoordinationRestraint(cv, args.target, args.kappa)
    forces = CentroidBiasBeadEvaluator(
        physical, restraint, pairs_provider=partial(centroid_pairs, cutoff=args.dmax),
    )
    sim = Simulation(
        state, SimulationContext(target_temp=args.temperature), dt=args.dt_fs * 0.001,
        initializer=[RingPolymerInitializer()],
        ensemble=PIMDNVT(forces, tau=args.tau, kind="cayley"), trajectory_seed=args.seed,
    )
    sim.attach(ColvarLogger(args.colvar, forces), interval=args.log_every)
    if args.trajectory:
        sim.observers.append(TrajectoryWriter(args.trajectory, interval=args.log_every))
    sim.run(args.steps)
    sim.finalize()

    result = forces.last_evaluation(state)
    print(f"step={sim.step_count} t={sim.time:.6g} ps target={restraint.target:.6g} "
          f"kappa={restraint.kappa:.6g} eV/count²")
    print(f"CV={result['CV']:.9g}  PE={result['PE']:.9g} eV  U_bias={result['U_bias']:.9g} eV")


if __name__ == "__main__":
    main()
