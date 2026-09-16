"""One-site harmonic oscillator evolved with canonical TSPIN NVE dynamics."""

import argparse
import math


def parse_args():
    """Parse the harmonic TSPIN simulation parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--inertia", type=float, default=1.0)
    parser.add_argument("--spin", type=float, default=1.0)
    parser.add_argument("--momentum", type=float, default=0.5)
    return parser.parse_args()


def main():
    """Run the one-site harmonic TSPIN trajectory and report diagnostics."""
    args = parse_args()

    import cupy as cp

    from pydyn import (
        CanonicalSpinExtension,
        ForceEvaluator,
        LandauHeisenbergForceModel,
        SimulationContext,
        State,
    )
    from pydyn.dynamics import Simulation, TSPINNVE

    state = State(
        r=cp.zeros((1, 3)),
        p=cp.zeros((1, 3)),
        m=cp.ones(1),
        box=cp.eye(3) * 100.0,
        atomic_number=cp.asarray([1]),
        pbc=cp.asarray([False, False, False]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            [[args.spin, 0.0, 0.0]],
            [[args.momentum, 0.0, 0.0]],
            args.inertia,
        )
    )
    ensemble = TSPINNVE(
        ForceEvaluator.from_model(
            LandauHeisenbergForceModel(a=args.kappa, b=0, J=0)
        )
    )
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=0.0, constraints=[]),
        dt=args.dt,
        initializer=[],
        ensemble=ensemble,
    )

    simulation.initialize()
    initial_energy = float(ensemble.get_conserved_energy(state, simulation.conditions))
    initial_magnitude = float(state.spin.magnitude[0])
    maximum_absolute_energy_error = 0.0
    for _ in range(args.steps):
        simulation.step()
        energy = float(ensemble.get_conserved_energy(state, simulation.conditions))
        maximum_absolute_energy_error = max(
            maximum_absolute_energy_error,
            abs(energy - initial_energy),
        )

    final_energy = float(ensemble.get_conserved_energy(state, simulation.conditions))
    final_magnitude = float(state.spin.magnitude[0])
    reports = {
        "Initial energy": initial_energy,
        "Final energy": final_energy,
        "Maximum absolute energy error": maximum_absolute_energy_error,
        "Initial spin magnitude": initial_magnitude,
        "Final spin magnitude": final_magnitude,
    }
    for label, value in reports.items():
        print(f"{label}: {value:.12e}")

    return 0 if all(math.isfinite(value) for value in reports.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
