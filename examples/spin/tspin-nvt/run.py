"""Fixed-lattice canonical-spin NVT example with one inactive site."""

import argparse
import math


def parse_args():
    """Parse TSPIN NVT simulation parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--t-tau", type=float, default=0.05)
    parser.add_argument("--inertia", type=float, default=0.02)
    parser.add_argument("--kappa", type=float, default=0.7)
    parser.add_argument("--quartic", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=20260902)
    return parser.parse_args()


def main():
    """Run fixed-lattice TSPIN NVT and report invariant diagnostics."""
    args = parse_args()

    import cupy as cp

    from pydyn import (
        CanonicalSpinExtension,
        ForceEvaluator,
        LandauHeisenbergForceModel,
        Simulation,
        SimulationContext,
        State,
        TSPINNVT,
    )
    from pydyn.constants import Constants
    from pydyn.initializer import TSPINMaxwellBoltzmannDistribution

    cp.random.seed(args.seed)
    state = State(
        r=cp.asarray(
            [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]]
        ),
        p=cp.zeros((3, 3)),
        m=cp.ones(3),
        box=cp.eye(3) * 20.0,
        atomic_number=cp.ones(3, dtype=int),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            [[0.2, -0.1, 0.05], [0.0, 0.0, 0.0], [-0.15, 0.08, 0.03]],
            inertias=[args.inertia] * 3,
            active_mask=cp.asarray([True, False, True]),
        )
    )
    initial_positions = state.r.copy()
    ensemble = TSPINNVT(
        args.t_tau,
        ForceEvaluator.from_model(
            LandauHeisenbergForceModel(
                a=args.kappa,
                b=args.quartic,
                J=0.0,
            )
        ),
    )
    simulation = Simulation(
        state=state,
        context=SimulationContext(
            target_temp=args.temperature,
            constraints=[],
        ),
        dt=args.dt,
        initializer=[TSPINMaxwellBoltzmannDistribution()],
        ensemble=ensemble,
    )

    simulation.initialize()
    initial_energy = float(
        ensemble.get_conserved_energy(state, simulation.conditions)
    )
    maximum_absolute_energy_error = 0.0
    for _ in range(args.steps):
        simulation.step()
        energy = float(
            ensemble.get_conserved_energy(state, simulation.conditions)
        )
        maximum_absolute_energy_error = max(
            maximum_absolute_energy_error,
            abs(energy - initial_energy),
        )

    spin_temperature = float(
        2.0
        * state.spin.kinetic_energy
        / (state.spin.degrees_of_freedom * Constants.kB)
    )
    reports = {
        "Target temperature": args.temperature,
        "Final spin kinetic temperature": spin_temperature,
        "Maximum absolute extended-energy error": maximum_absolute_energy_error,
        "Inactive spin norm": float(cp.linalg.norm(state.spin.spins[1])),
        "Inactive momentum norm": float(cp.linalg.norm(state.spin.momenta[1])),
        "Maximum atomic-coordinate change": float(
            cp.max(cp.abs(state.r - initial_positions))
        ),
    }
    for label, value in reports.items():
        print(f"{label}: {value:.12e}")

    invariant_zeros = (
        reports["Inactive spin norm"] == 0.0
        and reports["Inactive momentum norm"] == 0.0
        and reports["Maximum atomic-coordinate change"] == 0.0
    )
    return (
        0
        if invariant_zeros
        and all(math.isfinite(value) for value in reports.values())
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
