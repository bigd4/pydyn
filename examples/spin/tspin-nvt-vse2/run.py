"""Test whether random V moments order under 100 K TSPIN NVT dynamics."""

import argparse
import math
from pathlib import Path


EXAMPLE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = EXAMPLE_DIR.parents[1] / "assets" / "vse2"


def positive_float(value):
    """Parse a finite, strictly positive command-line scalar."""
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be finite and strictly positive")
    return parsed


def positive_int(value):
    """Parse a strictly positive integer."""
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be strictly positive")
    return parsed


def nonnegative_int(value):
    """Parse a nonnegative integer."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def parse_args():
    """Parse the fixed-lattice VSe2 TSPIN NVT experiment parameters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature", type=positive_float, default=100.0)
    parser.add_argument("--steps", type=nonnegative_int, default=5000)
    parser.add_argument("--dt", type=positive_float, default=0.001)
    parser.add_argument("--t-tau", type=positive_float, default=0.05)
    parser.add_argument("--inertia", type=positive_float, default=0.02)
    parser.add_argument(
        "--repeat",
        type=positive_int,
        default=6,
        help="in-plane primitive-cell repeat (must be at least 5)",
    )
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--log-interval", type=positive_int, default=100)
    parser.add_argument("--ferro-threshold", type=positive_float, default=0.9)
    args = parser.parse_args()
    if args.repeat < 5:
        parser.error("--repeat must be at least 5 for the 6 Angstrom cutoff")
    if args.ferro_threshold > 1.0:
        parser.error("--ferro-threshold must not exceed 1")
    return args


def build_supercell(repeat, source_atoms):
    """Build an ideal cell from the asset lattice and majority VSe2 basis."""
    import numpy as np
    from ase import Atoms

    cell = np.asarray(source_atoms.cell, dtype=float).copy()
    cell[0] /= 30.0
    cell[1] /= 30.0
    primitive = Atoms(
        "VSe2",
        scaled_positions=[
            [0.0, 0.0, 0.5],
            [1.0 / 3.0, 2.0 / 3.0, 0.41989759],
            [1.0 / 3.0, 2.0 / 3.0, 0.58010241],
        ],
        cell=cell,
        pbc=True,
    )
    return primitive.repeat((repeat, repeat, 1))


def spin_metrics(state):
    """Return normalized order, plane character, and moment-length range."""
    import cupy as cp

    active_spins = state.spin.spins[state.spin.active_mask]
    magnitudes = cp.linalg.norm(active_spins, axis=1)
    net = cp.sum(active_spins, axis=0)
    net_norm = float(cp.linalg.norm(net))
    magnitude_sum = float(cp.sum(magnitudes))
    alignment = net_norm / magnitude_sum if magnitude_sum > 0.0 else 0.0
    in_plane = (
        float(cp.linalg.norm(net[:2])) / net_norm if net_norm > 0.0 else 0.0
    )
    return {
        "alignment": alignment,
        "in_plane": in_plane,
        "norm_min": float(cp.min(magnitudes)),
        "norm_mean": float(cp.mean(magnitudes)),
        "norm_max": float(cp.max(magnitudes)),
    }


def classify_order(alignment, in_plane, threshold):
    """Classify collinear order separately from in-plane orientation."""
    ferromagnetic = alignment >= threshold
    return ferromagnetic, ferromagnetic and in_plane >= threshold


def main():
    """Run the real-model experiment and print stability/order diagnostics."""
    args = parse_args()

    import cupy as cp
    import numpy as np
    from ase.io import read

    from pydyn import (
        CanonicalSpinExtension,
        ForceEvaluator,
        MiaoForceModel,
        Simulation,
        SimulationContext,
        State,
        TSPINNVT,
    )
    from pydyn.constants import Constants
    from pydyn.forces.properties import MAGNETIC_ENERGY
    from pydyn.initializer import TSPINMaxwellBoltzmannDistribution
    from pydyn.neighbors.cuda_neighbor import CudaNeighborList

    source_atoms = read(ASSETS_DIR / "VSe2.traj")
    atoms = build_supercell(args.repeat, source_atoms)
    active_mask = np.asarray(atoms.get_atomic_numbers()) == 23
    n_active = int(np.count_nonzero(active_mask))

    rng = np.random.default_rng(args.seed)
    spins = np.zeros((len(atoms), 3), dtype=float)
    random_directions = rng.standard_normal((n_active, 3))
    random_directions /= np.linalg.norm(
        random_directions,
        axis=1,
        keepdims=True,
    )
    spins[active_mask] = random_directions

    state = State().from_atoms(atoms)
    state.register_extension(
        CanonicalSpinExtension(
            spins=spins,
            inertias=args.inertia,
            active_mask=active_mask,
        )
    )
    initial_positions = state.r.copy()

    neighbor_list = CudaNeighborList(len(atoms), 60, 6.0)
    model = MiaoForceModel(
        neighbor_list,
        str(ASSETS_DIR / "model.pt"),
        spin=True,
    )
    force_evaluator = ForceEvaluator.from_model(model)
    ensemble = TSPINNVT(args.t_tau, force_evaluator)
    cp.random.seed(args.seed)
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

    def report():
        magnetic_energy = float(
            force_evaluator.compute(
                state,
                simulation.conditions,
                properties=[MAGNETIC_ENERGY],
            )[MAGNETIC_ENERGY]
        )
        kinetic_energy = float(state.spin.kinetic_energy)
        thermostat = state.tspin_nh_thermostat
        extended_energy = (
            magnetic_energy
            + kinetic_energy
            + thermostat.get_thermostat_energy(
                state,
                simulation.conditions,
            )
        )
        kinetic_temperature = (
            2.0
            * kinetic_energy
            / (state.spin.degrees_of_freedom * Constants.kB)
        )
        values = spin_metrics(state)
        values.update(
            {
                "temperature": kinetic_temperature,
                "magnetic_energy": magnetic_energy,
                "extended_energy": extended_energy,
            }
        )
        return values

    print(
        f"System: {len(atoms)} atoms ({n_active} magnetic V sites), "
        f"{args.repeat}x{args.repeat}x1"
    )
    print(
        f"TSPIN NVT: T={args.temperature:g} K, dt={args.dt:g} ps, "
        f"steps={args.steps}, inertia={args.inertia:g}, "
        f"t_tau={args.t_tau:g} ps, seed={args.seed}"
    )
    print(
        " step   time_ps  alignment  in_plane  norm_min  norm_mean  "
        "norm_max   Tkin_K      Emag_eV       dHext_eV"
    )

    initial = report()
    maximum_energy_error = 0.0
    sampled_temperatures = [initial["temperature"]]

    def print_report(values):
        print(
            f"{simulation.step_count:5d}  {simulation.time:8.3f}  "
            f"{values['alignment']:9.6f}  {values['in_plane']:8.6f}  "
            f"{values['norm_min']:8.6f}  {values['norm_mean']:9.6f}  "
            f"{values['norm_max']:8.6f}  {values['temperature']:8.3f}  "
            f"{values['magnetic_energy']:12.6f}  "
            f"{values['extended_energy'] - initial['extended_energy']:+.6e}",
            flush=True,
        )

    print_report(initial)
    final = initial
    for _ in range(args.steps):
        simulation.step()
        if (
            simulation.step_count % args.log_interval == 0
            or simulation.step_count == args.steps
        ):
            final = report()
            maximum_energy_error = max(
                maximum_energy_error,
                abs(final["extended_energy"] - initial["extended_energy"]),
            )
            sampled_temperatures.append(final["temperature"])
            print_report(final)

    thermostat = state.tspin_nh_thermostat
    finite_state = all(
        bool(cp.all(cp.isfinite(array)))
        for array in (
            state.spin.spins,
            state.spin.momenta,
            thermostat.Q,
            thermostat.eta,
            thermostat.p_eta,
        )
    ) and all(math.isfinite(value) for value in final.values())
    inactive = ~state.spin.active_mask
    inactive_zero = bool(cp.all(state.spin.spins[inactive] == 0)) and bool(
        cp.all(state.spin.momenta[inactive] == 0)
    )
    positions_fixed = bool(cp.array_equal(state.r, initial_positions))
    ferromagnetic, in_plane_ferromagnetic = classify_order(
        final["alignment"],
        final["in_plane"],
        args.ferro_threshold,
    )

    print(
        "Maximum sampled absolute extended-energy error: "
        f"{maximum_energy_error:.6e} eV"
    )
    print(
        "Mean sampled kinetic temperature: "
        f"{sum(sampled_temperatures) / len(sampled_temperatures):.3f} K"
    )
    print(f"Final normalized alignment: {final['alignment']:.6f}")
    print(f"Final in-plane fraction: {final['in_plane']:.6f}")
    print(f"Numerically stable: {finite_state}")
    print(f"Inactive sites exact zero: {inactive_zero}")
    print(f"Atomic coordinates fixed: {positions_fixed}")
    print(f"Ferromagnetic: {ferromagnetic}")
    print(f"In-plane ferromagnetic: {in_plane_ferromagnetic}")
    return 0 if finite_state and inactive_zero and positions_fixed else 1


if __name__ == "__main__":
    raise SystemExit(main())
