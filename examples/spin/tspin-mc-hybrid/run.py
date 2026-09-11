"""Run fixed-lattice TSPIN NVT with periodic Cartesian spin MC updates."""

import argparse
import math


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be finite and strictly positive")
    return parsed


def positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be strictly positive")
    return parsed


def nonnegative_int(value):
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=nonnegative_int, default=1000)
    parser.add_argument("--dt", type=positive_float, default=0.001)
    parser.add_argument("--interval", type=positive_int, default=100)
    parser.add_argument("--attempts", type=positive_int, default=64)
    parser.add_argument("--temperature", type=positive_float, default=300.0)
    parser.add_argument("--seed", type=int, default=20260904)
    return parser.parse_args()


def simple_cubic_pairs(size):
    import numpy as np

    sites = np.arange(size**3).reshape((size, size, size))
    return (
        np.concatenate([sites.ravel() for _ in range(3)]),
        np.concatenate(
            [np.roll(sites, -1, axis=axis).ravel() for axis in range(3)]
        ),
    )


def main():
    args = parse_args()

    import cupy as cp
    import numpy as np

    from pydyn import (
        CanonicalSpinExtension,
        ForceEvaluator,
        LandauHeisenbergForceModel,
        MonteCarloUpdater,
        Simulation,
        SimulationContext,
        State,
        TSPINNVT,
    )
    from pydyn.constants import Constants
    from pydyn.forces.properties import MAGNETIC_ENERGY
    from pydyn.initializer import TSPINMaxwellBoltzmannDistribution
    from pydyn.mc import (
        CanonicalTarget,
        CartesianSpinMove,
        ForceEvaluatorEnergy,
        MetropolisSampler,
    )

    size = 3
    n_active = size**3
    n_atoms = n_active + 1
    positions = np.zeros((n_atoms, 3))
    positions[:n_active] = (
        np.indices((size, size, size)).reshape(3, -1).T * 2.0
    )
    positions[-1] = [100.0, 100.0, 100.0]
    rng = np.random.default_rng(args.seed)
    spins = np.zeros((n_atoms, 3))
    spins[:n_active] = rng.normal(size=(n_active, 3))
    spins[:n_active] /= np.linalg.norm(
        spins[:n_active], axis=1, keepdims=True
    )
    spins[:n_active] *= 0.75
    active_mask = np.zeros(n_atoms, dtype=bool)
    active_mask[:n_active] = True
    state = State(
        r=cp.asarray(positions),
        p=cp.zeros((n_atoms, 3)),
        m=cp.ones(n_atoms),
        box=cp.eye(3) * (2.0 * size),
        atomic_number=cp.ones(n_atoms, dtype=int),
        pbc=cp.asarray([True, True, True]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            spins=spins,
            inertias=0.002,
            active_mask=active_mask,
        )
    )
    initial_positions = state.r.copy()
    pair_i, pair_j = simple_cubic_pairs(size)

    class FixedPairModel(LandauHeisenbergForceModel):
        def __init__(self):
            super().__init__(a=0.05, b=0.10, J=0.005)
            self.pair_i = cp.asarray(pair_i, dtype=int)
            self.pair_j = cp.asarray(pair_j, dtype=int)

        def _neighbor_pairs(self, current_state):
            return self.pair_i, self.pair_j

    model = FixedPairModel()
    evaluator = ForceEvaluator.from_model(model)
    sampler = MetropolisSampler(
        moves=[CartesianSpinMove(width=0.35)],
        energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
        target=CanonicalTarget(),
        seed=args.seed,
    )
    updater = MonteCarloUpdater(
        sampler=sampler,
        interval=args.interval,
        attempts=args.attempts,
    )
    cp.random.seed(args.seed)
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=args.temperature),
        dt=args.dt,
        initializer=[TSPINMaxwellBoltzmannDistribution()],
        ensemble=TSPINNVT(0.05, evaluator),
        updaters=[updater],
    )
    simulation.run(args.steps)

    energy = float(
        evaluator.compute(
            state,
            simulation.conditions,
            properties=[MAGNETIC_ENERGY],
        )[MAGNETIC_ENERGY]
    )
    spin_temperature = (
        2.0
        * float(state.spin.kinetic_energy)
        / (state.spin.degrees_of_freedom * Constants.kB)
    )
    inactive_zero = bool(
        cp.all(state.spin.spins[~state.spin.active_mask] == 0)
        and cp.all(state.spin.momenta[~state.spin.active_mask] == 0)
    )
    atomic_change = float(cp.max(cp.abs(state.r - initial_positions)))
    thermostat = state.tspin_nh_thermostat
    finite = all(
        bool(cp.all(cp.isfinite(array)))
        for array in (
            state.spin.spins,
            state.spin.momenta,
            thermostat.eta,
            thermostat.p_eta,
        )
    )

    print(f"MD steps: {simulation.step_count}")
    print(f"Physical time: {simulation.time:.6e} ps")
    print(f"MC attempts: {sampler.attempt_count}")
    print(f"MC acceptance rate: {sampler.acceptance_rate:.6f}")
    print(f"Spin kinetic temperature: {spin_temperature:.6f} K")
    print(f"Configurational energy: {energy:.8e} eV")
    print(f"Inactive exact zero: {inactive_zero}")
    print(f"Maximum atomic-coordinate change: {atomic_change:.6e}")
    print(f"All spin/pi/NHC arrays finite: {finite}")
    print("MC jumps do not advance MD time and have no kinetic-time meaning.")

    return 0 if inactive_zero and atomic_change == 0.0 and finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
