"""Validate TSPIN NVT against Landau and 3D Heisenberg reference results."""

import argparse
import math


HEISENBERG_BETA_C = 0.693035
HEISENBERG_REDUCED_TC = 1.0 / HEISENBERG_BETA_C
GROUND_A = 0.7
GROUND_B = 0.4
GROUND_J = 0.25
FIXED_LENGTH_A = -1.0
FIXED_LENGTH_B = 1.0
FIXED_LENGTH_J = 0.001
VALIDATION_DT = 0.001


def positive_float(value):
    """Parse a finite, strictly positive scalar."""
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
    """Parse both validation-layer configurations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-size", type=positive_int, default=4)
    parser.add_argument("--ground-temperature", type=positive_float, default=100.0)
    parser.add_argument("--ground-steps", type=nonnegative_int, default=5000)
    parser.add_argument("--sizes", type=positive_int, nargs="+", default=[6, 8, 10])
    parser.add_argument(
        "--reduced-temperatures",
        type=positive_float,
        nargs="+",
        default=[1.30, HEISENBERG_REDUCED_TC, 1.60],
        metavar="KBT_OVER_J",
    )
    parser.add_argument("--burn-in", type=nonnegative_int, default=2000)
    parser.add_argument("--sample-steps", type=positive_int, default=3000)
    parser.add_argument("--sample-interval", type=positive_int, default=10)
    parser.add_argument("--ground-t-tau", type=positive_float, default=0.12)
    parser.add_argument("--critical-t-tau", type=positive_float, default=0.05)
    parser.add_argument("--ground-inertia", type=positive_float, default=0.02)
    parser.add_argument("--critical-inertia", type=positive_float, default=0.0002)
    parser.add_argument("--lattice-constant", type=positive_float, default=2.0)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.set_defaults(dt=VALIDATION_DT)
    args = parser.parse_args()
    if any(size < 3 for size in [args.ground_size, *args.sizes]):
        parser.error("all cubic sizes must be at least 3")
    return args


def ground_state_magnitude(a, b, exchange, coordination):
    """Return the uniform zero-temperature magnitude on a regular lattice."""
    if b <= 0.0:
        raise ValueError("b must be strictly positive")
    quadratic = coordination * exchange - a
    return math.sqrt(quadratic / b) if quadratic > 0.0 else 0.0


def build_simple_cubic(size, lattice_constant):
    """Return a periodic simple-cubic lattice with one site per cell."""
    import numpy as np
    from ase import Atoms

    grid = np.indices((size, size, size)).reshape(3, -1).T
    return Atoms(
        "H" * size**3,
        positions=grid * lattice_constant,
        cell=np.eye(3) * size * lattice_constant,
        pbc=True,
    )


def simple_cubic_pairs(size):
    """Return each nearest-neighbor periodic bond exactly once."""
    import numpy as np

    sites = np.arange(size**3).reshape((size, size, size))
    idx_i = []
    idx_j = []
    for axis in range(3):
        idx_i.append(sites.ravel())
        idx_j.append(np.roll(sites, -1, axis=axis).ravel())
    return np.concatenate(idx_i), np.concatenate(idx_j)


def summarize_samples(magnetization_squared, energies, n_sites, kbt):
    """Summarize rotationally invariant finite-size observables."""
    import numpy as np

    m2 = np.asarray(magnetization_squared, dtype=float)
    energy = np.asarray(energies, dtype=float)
    if m2.size == 0 or energy.size == 0 or m2.size != energy.size:
        raise ValueError(
            "magnetization and energy samples must be nonempty and matched"
        )
    mean_m2 = float(np.mean(m2))
    mean_m4 = float(np.mean(m2**2))
    mean_energy = float(np.mean(energy))
    energy_variance = float(np.var(energy))
    binder = 1.0 - mean_m4 / (3.0 * mean_m2**2) if mean_m2 > 0.0 else 0.0
    return {
        "magnetization_squared": mean_m2,
        "binder": binder,
        "susceptibility": n_sites * mean_m2 / kbt,
        "energy_per_site": mean_energy / n_sites,
        "specific_heat_per_site": energy_variance / (n_sites * kbt**2),
    }


def estimate_binder_crossings(rows):
    """Linearly interpolate sign changes between adjacent size curves."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["size"], {})[row["reduced_temperature"]] = row[
            "binder"
        ]
    crossings = []
    sizes = sorted(grouped)
    for smaller, larger in zip(sizes, sizes[1:]):
        temperatures = sorted(set(grouped[smaller]) & set(grouped[larger]))
        for left, right in zip(temperatures, temperatures[1:]):
            delta_left = grouped[smaller][left] - grouped[larger][left]
            delta_right = grouped[smaller][right] - grouped[larger][right]
            if delta_left == 0.0:
                crossings.append((smaller, larger, left))
                break
            if delta_left * delta_right <= 0.0 and delta_left != delta_right:
                crossing = left - delta_left * (right - left) / (
                    delta_right - delta_left
                )
                crossings.append((smaller, larger, crossing))
                break
    return crossings


def binder_crossings_consistent(crossings, sizes, relative_tolerance=0.10):
    """Require a near-reference crossing for every adjacent size pair."""
    unique_sizes = sorted(set(sizes))
    expected_pairs = set(zip(unique_sizes, unique_sizes[1:]))
    observed = {
        (smaller, larger): crossing for smaller, larger, crossing in crossings
    }
    return bool(expected_pairs) and expected_pairs == set(observed) and all(
        abs(crossing - HEISENBERG_REDUCED_TC) / HEISENBERG_REDUCED_TC
        <= relative_tolerance
        for crossing in observed.values()
    )


def fixed_length_approximation(rows, rms_tolerance=0.03):
    """Require the full local-length RMS deviation to remain small."""
    return bool(rows) and all(
        row["local_norm_rms_deviation"] <= rms_tolerance for row in rows
    )


def mean_squared_local_norm_deviation(norms):
    """Average ``(|S|-1)^2`` over every site in one sample."""
    return ((norms - 1.0) ** 2).mean()


def local_norm_rms_deviation(sample_mean_squares):
    """Combine per-sample site means into a site-and-time RMS deviation."""
    values = list(sample_mean_squares)
    if not values:
        raise ValueError("at least one local-norm sample is required")
    return math.sqrt(float(sum(values) / len(values)))


def extended_energy_drift_ratio(max_abs_error, n_sites, kbt):
    """Scale extended-energy drift by the system thermal-energy scale."""
    return max_abs_error / (n_sites * kbt)


def extended_energy_drift_is_small(
    max_abs_error,
    n_sites,
    kbt,
    relative_tolerance=0.05,
):
    """Return whether drift is at most 5% of ``N kB T`` by default."""
    return (
        math.isfinite(max_abs_error)
        and max_abs_error >= 0.0
        and n_sites > 0
        and math.isfinite(kbt)
        and kbt > 0.0
        and extended_energy_drift_ratio(max_abs_error, n_sites, kbt)
        <= relative_tolerance
    )


def random_spins(n_sites, magnitude, seed):
    """Generate deterministic isotropic spin vectors."""
    import numpy as np

    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((n_sites, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return directions * magnitude


def make_simulation(
    size,
    temperature,
    a,
    b,
    exchange,
    spins,
    inertia,
    t_tau,
    args,
    seed,
):
    """Build one periodic simple-cubic TSPIN NVT simulation."""
    import cupy as cp

    from pydyn import (
        CanonicalSpinExtension,
        ForceEvaluator,
        LandauHeisenbergForceModel,
        SimulationContext,
        State,
    )
    from pydyn.dynamics import Simulation, TSPINNVT, TSPINMaxwellBoltzmannDistribution

    class FixedCubicLandauHeisenbergForceModel(LandauHeisenbergForceModel):
        """Use immutable analytic bonds for this fixed simple-cubic lattice."""

        def __init__(self, *model_args, pair_i, pair_j, **model_kwargs):
            super().__init__(*model_args, **model_kwargs)
            self.pair_i = cp.asarray(pair_i)
            self.pair_j = cp.asarray(pair_j)

        def _neighbor_pairs(self, state):
            return self.pair_i, self.pair_j

    atoms = build_simple_cubic(size, args.lattice_constant)
    state = State().from_atoms(atoms)
    state.register_extension(
        CanonicalSpinExtension(
            spins=spins,
            inertias=inertia,
        )
    )
    pair_i, pair_j = simple_cubic_pairs(size)
    model = FixedCubicLandauHeisenbergForceModel(
        a=a,
        b=b,
        J=exchange,
        cutoff=1.01 * args.lattice_constant,
        pair_i=pair_i,
        pair_j=pair_j,
    )
    force_evaluator = ForceEvaluator.from_model(model)
    ensemble = TSPINNVT(t_tau, force_evaluator)
    cp.random.seed(seed)
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=temperature, constraints=[]),
        dt=args.dt,
        initializer=[TSPINMaxwellBoltzmannDistribution()],
        ensemble=ensemble,
    )
    simulation.initialize()
    return simulation, model


def instantaneous_values(simulation):
    """Return total energy, magnetization, local norms, and kinetic temperature."""
    import cupy as cp

    from pydyn.constants import Constants
    from pydyn.forces.properties import MAGNETIC_ENERGY

    state = simulation.state
    energy = float(
        simulation.ensemble.force_evaluator.compute(
            state,
            simulation.conditions,
            properties=[MAGNETIC_ENERGY],
        )[MAGNETIC_ENERGY]
    )
    spins = state.spin.spins
    magnetization = cp.mean(spins, axis=0)
    norms = cp.linalg.norm(spins, axis=1)
    kinetic_temperature = float(
        2.0
        * state.spin.kinetic_energy
        / (state.spin.degrees_of_freedom * Constants.kB)
    )
    return {
        "energy": energy,
        "magnetization_squared": float(cp.sum(magnetization**2)),
        "local_norm_mean": float(cp.mean(norms)),
        "local_norm_std": float(cp.std(norms)),
        "local_norm_squared_deviation": float(
            mean_squared_local_norm_deviation(norms)
        ),
        "kinetic_temperature": kinetic_temperature,
    }


def simulation_arrays_finite(simulation):
    """Inspect physical and thermostat arrays, not only scalar summaries."""
    import cupy as cp

    spin = simulation.state.spin
    thermostat = simulation.state.tspin_nh_thermostat
    return all(
        bool(cp.all(cp.isfinite(array)))
        for array in (
            spin.spins,
            spin.momenta,
            thermostat.Q,
            thermostat.eta,
            thermostat.p_eta,
        )
    )


def run_ground_state_layer(args):
    """Check the analytic uniform state and low-temperature recovery."""
    import cupy as cp
    import numpy as np

    from pydyn.constants import Constants
    from pydyn.forces.properties import MAGNETIC_FORCES

    magnitude = ground_state_magnitude(GROUND_A, GROUND_B, GROUND_J, 6)
    n_sites = args.ground_size**3
    uniform = np.zeros((n_sites, 3))
    uniform[:, 0] = magnitude
    static_simulation, _ = make_simulation(
        args.ground_size,
        args.ground_temperature,
        GROUND_A,
        GROUND_B,
        GROUND_J,
        uniform,
        args.ground_inertia,
        args.ground_t_tau,
        args,
        args.seed,
    )
    residual = float(
        cp.max(
            cp.abs(
                static_simulation.ensemble.force_evaluator.compute(
                    static_simulation.state,
                    static_simulation.conditions,
                    properties=[MAGNETIC_FORCES],
                )[MAGNETIC_FORCES]
            )
        )
    )

    initial_spins = random_spins(n_sites, magnitude, args.seed)
    simulation, _ = make_simulation(
        args.ground_size,
        args.ground_temperature,
        GROUND_A,
        GROUND_B,
        GROUND_J,
        initial_spins,
        args.ground_inertia,
        args.ground_t_tau,
        args,
        args.seed,
    )
    initial_positions = simulation.state.local.r.copy()
    reference_energy = float(
        simulation.ensemble.get_conserved_energy(
            simulation.state,
            simulation.conditions,
        )
    )
    maximum_energy_error = 0.0
    energy_check_interval = max(
        args.sample_interval,
        max(1, args.ground_steps // 50),
    )
    for step in range(args.ground_steps):
        simulation.step()
        if (step + 1) % energy_check_interval == 0:
            energy = float(
                simulation.ensemble.get_conserved_energy(
                    simulation.state,
                    simulation.conditions,
                )
            )
            maximum_energy_error = max(
                maximum_energy_error,
                abs(energy - reference_energy),
            )
    final_energy = float(
        simulation.ensemble.get_conserved_energy(
            simulation.state,
            simulation.conditions,
        )
    )
    maximum_energy_error = max(
        maximum_energy_error,
        abs(final_energy - reference_energy),
    )
    final = instantaneous_values(simulation)
    alignment = math.sqrt(final["magnetization_squared"]) / final["local_norm_mean"]
    norm_relative_error = abs(final["local_norm_mean"] - magnitude) / magnitude
    kbt = Constants.kB * args.ground_temperature
    energy_drift_ratio = extended_energy_drift_ratio(
        maximum_energy_error,
        n_sites,
        kbt,
    )
    stable = (
        all(math.isfinite(value) for value in final.values())
        and bool(cp.array_equal(simulation.state.local.r, initial_positions))
        and simulation_arrays_finite(simulation)
        and extended_energy_drift_is_small(
            maximum_energy_error,
            n_sites,
            kbt,
        )
    )
    passed = residual < 1e-10 and alignment >= 0.9 and norm_relative_error <= 0.05
    print("Layer 1: analytic ground state and low-temperature recovery")
    print(
        f"L={args.ground_size}, T={args.ground_temperature:g} K, "
        f"dt={args.dt:g} ps, steps={args.ground_steps}, "
        f"inertia={args.ground_inertia:g}, t_tau={args.ground_t_tau:g} ps"
    )
    print(f"Analytic ground-state magnitude: {magnitude:.9f}")
    print(f"Uniform-state maximum force residual: {residual:.6e} eV/mu_B")
    print(f"Final normalized alignment: {alignment:.6f}")
    print(f"Final mean local magnitude: {final['local_norm_mean']:.6f} mu_B")
    print(
        "Maximum extended-energy drift: "
        f"{maximum_energy_error:.6e} eV ({energy_drift_ratio:.3%} of N kBT)"
    )
    print(f"Ground-state recovery passed: {passed}")
    return stable, passed


def run_critical_trajectory(size, reduced_temperature, args, seed):
    """Sample one fixed-length-limit lattice at one reduced temperature."""
    import numpy as np

    from pydyn.constants import Constants

    temperature = reduced_temperature * FIXED_LENGTH_J / Constants.kB
    n_sites = size**3
    spins = random_spins(n_sites, 1.0, seed)
    simulation, _ = make_simulation(
        size,
        temperature,
        FIXED_LENGTH_A,
        FIXED_LENGTH_B,
        FIXED_LENGTH_J,
        spins,
        args.critical_inertia,
        args.critical_t_tau,
        args,
        seed,
    )
    initial_positions = simulation.state.local.r.copy()
    reference_energy = float(
        simulation.ensemble.get_conserved_energy(
            simulation.state,
            simulation.conditions,
        )
    )
    maximum_energy_error = 0.0
    for step in range(args.burn_in):
        simulation.step()
        if (step + 1) % args.sample_interval == 0:
            energy = float(
                simulation.ensemble.get_conserved_energy(
                    simulation.state,
                    simulation.conditions,
                )
            )
            maximum_energy_error = max(
                maximum_energy_error,
                abs(energy - reference_energy),
            )

    m2_samples = []
    energy_samples = []
    norm_samples = []
    norm_std_samples = []
    norm_squared_deviation_samples = []
    kinetic_temperatures = []
    for step in range(args.sample_steps):
        simulation.step()
        if (step + 1) % args.sample_interval == 0 or step + 1 == args.sample_steps:
            values = instantaneous_values(simulation)
            extended_energy = float(
                simulation.ensemble.get_conserved_energy(
                    simulation.state,
                    simulation.conditions,
                )
            )
            maximum_energy_error = max(
                maximum_energy_error,
                abs(extended_energy - reference_energy),
            )
            m2_samples.append(values["magnetization_squared"])
            energy_samples.append(values["energy"])
            norm_samples.append(values["local_norm_mean"])
            norm_std_samples.append(values["local_norm_std"])
            norm_squared_deviation_samples.append(
                values["local_norm_squared_deviation"]
            )
            kinetic_temperatures.append(values["kinetic_temperature"])

    summary = summarize_samples(
        m2_samples,
        energy_samples,
        n_sites,
        Constants.kB * temperature,
    )
    summary.update(
        {
            "size": size,
            "reduced_temperature": reduced_temperature,
            "temperature": temperature,
            "magnetization": math.sqrt(summary["magnetization_squared"]),
            "local_norm_mean": float(np.mean(norm_samples)),
            "local_norm_std": float(np.mean(norm_std_samples)),
            "local_norm_rms_deviation": local_norm_rms_deviation(
                norm_squared_deviation_samples
            ),
            "kinetic_temperature": float(np.mean(kinetic_temperatures)),
            "maximum_extended_energy_error": maximum_energy_error,
            "extended_energy_drift_ratio": extended_energy_drift_ratio(
                maximum_energy_error,
                n_sites,
                Constants.kB * temperature,
            ),
            "positions_fixed": bool(
                np.array_equal(
                    cp_asnumpy(simulation.state.local.r),
                    cp_asnumpy(initial_positions),
                )
            ),
        }
    )
    summary["finite"] = all(
        math.isfinite(value)
        for key, value in summary.items()
        if key not in {"positions_fixed", "finite"}
    )
    summary["arrays_finite"] = simulation_arrays_finite(simulation)
    summary["numerical_integrity"] = (
        summary["finite"]
        and summary["positions_fixed"]
        and summary["arrays_finite"]
        and extended_energy_drift_is_small(
            maximum_energy_error,
            n_sites,
            Constants.kB * temperature,
        )
    )
    return summary


def cp_asnumpy(array):
    """Convert a CuPy array without importing CuPy during CLI discovery."""
    import cupy as cp

    return cp.asnumpy(array)


def run_critical_layer(args):
    """Run the finite-size fixed-length-limit critical benchmark."""
    rows = []
    print("Layer 2: 3D fixed-length Heisenberg critical benchmark")
    print(
        f"dt={args.dt:g} ps, burn-in={args.burn_in}, "
        f"sample-steps={args.sample_steps}, inertia={args.critical_inertia:g}, "
        f"t_tau={args.critical_t_tau:g} ps"
    )
    print(
        f"Published kBTc/J: {HEISENBERG_REDUCED_TC:.8f}; "
        f"J={FIXED_LENGTH_J:g} eV; Tc="
        f"{HEISENBERG_REDUCED_TC * FIXED_LENGTH_J / 8.617333262145e-5:.6f} K"
    )
    print(
        " L  kBT/J      T_K       |M|       Binder       chi       E/N   "
        "<|S|>  rms_dS   dH/NkT   Tkin_K"
    )
    trajectory_index = 0
    for size in sorted(set(args.sizes)):
        for reduced_temperature in sorted(set(args.reduced_temperatures)):
            row = run_critical_trajectory(
                size,
                reduced_temperature,
                args,
                args.seed + trajectory_index,
            )
            trajectory_index += 1
            rows.append(row)
            print(
                f"{size:2d}  {reduced_temperature:6.4f}  "
                f"{row['temperature']:8.3f}  {row['magnetization']:8.5f}  "
                f"{row['binder']:10.6f}  {row['susceptibility']:8.2f}  "
                f"{row['energy_per_site']:8.5f}  "
                f"{row['local_norm_mean']:6.4f}  "
                f"{row['local_norm_rms_deviation']:7.4f}  "
                f"{row['extended_energy_drift_ratio']:7.4f}  "
                f"{row['kinetic_temperature']:8.3f}",
                flush=True,
            )

    crossings = estimate_binder_crossings(rows)
    for smaller, larger, crossing in crossings:
        relative_error = abs(crossing - HEISENBERG_REDUCED_TC) / HEISENBERG_REDUCED_TC
        print(
            f"Binder crossing L={smaller}/{larger}: kBT/J={crossing:.6f}, "
            f"relative error={relative_error:.3%}"
        )
    ordered_above_disordered = all(
        max(
            row["magnetization"]
            for row in rows
            if row["size"] == size
            and row["reduced_temperature"] == min(args.reduced_temperatures)
        )
        > max(
            row["magnetization"]
            for row in rows
            if row["size"] == size
            and row["reduced_temperature"] == max(args.reduced_temperatures)
        )
        for size in set(args.sizes)
    )
    norm_stable = fixed_length_approximation(rows)
    crossing_consistent = binder_crossings_consistent(crossings, args.sizes)
    passed = ordered_above_disordered and norm_stable and crossing_consistent
    stable = all(row["numerical_integrity"] for row in rows)
    print(
        "Low-temperature magnetization exceeds high-temperature: "
        f"{ordered_above_disordered}"
    )
    print(f"Fixed-length approximation within 3%: {norm_stable}")
    print(f"Binder crossings within 10% of reference: {crossing_consistent}")
    print(f"Critical benchmark passed: {passed}")
    return stable, passed, rows, crossings


def main():
    """Run both requested validation layers."""
    args = parse_args()
    ground_stable, _ = run_ground_state_layer(args)
    critical_stable, _, _, _ = run_critical_layer(args)
    stable = ground_stable and critical_stable
    print(f"Numerical integrity passed: {stable}")
    return 0 if stable else 1


if __name__ == "__main__":
    raise SystemExit(main())
