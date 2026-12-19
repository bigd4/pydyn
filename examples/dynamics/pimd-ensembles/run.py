"""Run NVE, NVT, isotropic MTK NPT or isotropic MTK NPH PIMD on Cu with EMT."""

import argparse
import math

from ase.build import bulk

from pydyn import (
    EMTForceModel,
    FORCES,
    ForceEvaluator,
    POTENTIAL_ENERGY,
    RingPolymerExtension,
    SimulationContext,
    State,
    TargetStress,
    VIRIAL,
)
from pydyn.dynamics import (
    BarostatConfig,
    BeadForceEvaluator,
    PIMDMTKNPH,
    PIMDMTKNPT,
    PIMDNVE,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
)


def print_sample(sim, mode):
    state, conditions = sim.state, sim.conditions
    estimators = sim.ensemble.get_estimators(state, conditions)
    values = {
        "time_ps": sim.time,
        "PE_eV": estimators["PE"],
        "K_cv_eV": estimators["K_cv"],
    }
    if mode in ("npt", "nph"):
        values["volume_A3"] = float(state.volume)
        values["pressure_GPa"] = estimators["p_cv"]
    if mode == "nve":
        values["H_RP_eV"] = sim.ensemble.get_ring_polymer_hamiltonian(state, conditions)
    elif mode == "nph":
        values["H_ext_eV"] = sim.ensemble.get_conserved_energy(state, conditions)

    print(f"step={sim.step_count}", *(f"{name}={value:.12g}" for name, value in values.items()))
    print(f"box_A={state.box.tolist()}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ensemble", choices=("nve", "nvt", "npt", "nph"), required=True)
    parser.add_argument("--steps", type=int, default=8, help="number of steps")
    parser.add_argument("--beads", type=int, default=4, help="number of beads")
    parser.add_argument("--temperature", type=float, default=300.0, help="reference temperature in K")
    parser.add_argument("--dt-fs", type=float, default=0.25, help="timestep in fs")
    parser.add_argument(
        "--pressure-gpa", type=float, default=1.0, help="static hydrostatic pressure for NPT and NPH in GPa",
    )
    parser.add_argument("--seed", type=int, default=2026, help="trajectory root seed")
    args = parser.parse_args()
    if args.steps < 1 or args.beads < 1:
        parser.error("--steps and --beads must be positive")
    if not math.isfinite(args.dt_fs) or args.dt_fs <= 0:
        parser.error("--dt-fs must be finite and positive")

    state = State().from_atoms(bulk("Cu", cubic=True))
    state.register_extension(RingPolymerExtension(P=args.beads))
    forces = BeadForceEvaluator(
        ForceEvaluator.from_model(EMTForceModel()), (FORCES, POTENTIAL_ENERGY, VIRIAL),
    )
    target_stress = None
    if args.ensemble == "nve":
        ensemble = PIMDNVE(forces, kind="cayley")
    elif args.ensemble == "nvt":
        ensemble = PIMDNVT(forces, tau=0.1, kind="cayley")
    else:
        target_stress = TargetStress.constant(
            {"x": args.pressure_gpa, "y": args.pressure_gpa, "z": args.pressure_gpa}, unit="GPa",
        )
        barostat = BarostatConfig.iso(p_tau=1.0)
        if args.ensemble == "npt":
            ensemble = PIMDMTKNPT(forces, barostat, tau_t=0.1, kind="cayley")
        else:
            ensemble = PIMDMTKNPH(forces, barostat, kind="cayley")

    sim = Simulation(
        state,
        SimulationContext(target_temp=args.temperature, target_stress=target_stress),
        dt=args.dt_fs * 0.001,
        initializer=[RingPolymerInitializer()],
        ensemble=ensemble,
        trajectory_seed=args.seed,
    )
    sim.initialize()
    print(
        f"ensemble={args.ensemble} atoms={state.n_global} beads={args.beads} "
        f"reference_temperature_K={args.temperature:g} dt_fs={args.dt_fs:g} seed={args.seed}"
    )
    if target_stress is not None:
        print(f"target_pressure_GPa={args.pressure_gpa:g}")
    print_sample(sim, args.ensemble)
    sim.run(args.steps)
    print_sample(sim, args.ensemble)
    sim.finalize()


if __name__ == "__main__":
    main()
