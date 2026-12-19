"""Compare fixed-length Heisenberg Monte Carlo with the Spirit paper."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


REFERENCE_J_EV = 0.001
REFERENCE_TC_K = 16.71
REFERENCE_MC_TC_K = 16.60
REFERENCE_EXPONENT = 0.33
REFERENCE_BINDER_CROSSING_K = 16.5
REFERENCE_BINDER_UNCERTAINTY_K = 0.25
DEFAULT_SIZES = (10, 15, 20)
DEFAULT_TEMPERATURES = (14.0, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 19.0)
DEFAULT_SEEDS = (20260905, 20260906, 20260907, 20260908)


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


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be finite and strictly positive")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        choices=("generic", "checkerboard"),
        default="generic",
        help="sampling engine; checkerboard is an even-L benchmark accelerator",
    )
    parser.add_argument(
        "--sizes", nargs="+", type=positive_int, default=list(DEFAULT_SIZES)
    )
    parser.add_argument(
        "--temperatures",
        nargs="+",
        type=positive_float,
        default=list(DEFAULT_TEMPERATURES),
    )
    parser.add_argument(
        "--burn-in-sweeps", type=nonnegative_int, default=2000
    )
    parser.add_argument("--sample-sweeps", type=positive_int, default=10000)
    parser.add_argument("--sample-interval", type=positive_int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--theta-max", type=positive_float, default=1.0)
    parser.add_argument("--fit-max-temperature", type=positive_float, default=16.0)
    parser.add_argument("--require-paper-match", action="store_true")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if min(args.sizes) < 3:
        parser.error("every size must be at least 3 for unambiguous periodic bonds")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("sizes must be unique")
    if len(set(args.temperatures)) != len(args.temperatures):
        parser.error("temperatures must be unique")
    if args.sample_interval > args.sample_sweeps:
        parser.error("sample interval must not exceed sample sweeps")
    if args.theta_max > math.pi:
        parser.error("theta-max must not exceed pi")
    if args.engine == "checkerboard" and any(size % 2 for size in args.sizes):
        parser.error("checkerboard engine requires every size to be even")
    args.sizes = sorted(args.sizes)
    args.temperatures = sorted(args.temperatures)
    return args


def summarize_samples(magnetizations, energies, n_sites, kbt):
    """Return the paper's magnetization and fluctuation observables."""
    magnetizations = np.asarray(magnetizations, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if magnetizations.ndim != 1 or energies.ndim != 1:
        raise ValueError("samples must be one-dimensional")
    if magnetizations.size == 0 or magnetizations.size != energies.size:
        raise ValueError(
            "magnetization and energy samples must be nonempty and aligned"
        )
    if not np.all(np.isfinite(magnetizations)) or not np.all(np.isfinite(energies)):
        raise ValueError("samples must be finite")
    if n_sites <= 0 or not math.isfinite(kbt) or kbt <= 0.0:
        raise ValueError("n_sites and kbt must be positive")

    mean_m = float(np.mean(magnetizations))
    mean_m2 = float(np.mean(magnetizations**2))
    mean_m4 = float(np.mean(magnetizations**4))
    mean_energy = float(np.mean(energies))
    energy_variance = float(np.mean(energies**2) - mean_energy**2)
    return {
        "magnetization": mean_m,
        "magnetization_squared": mean_m2,
        "magnetization_fourth": mean_m4,
        "binder": 1.0 - mean_m4 / (3.0 * mean_m2**2),
        "susceptibility": n_sites * (mean_m2 - mean_m**2) / kbt,
        "energy_per_site": mean_energy / n_sites,
        "specific_heat_per_site": energy_variance / (n_sites * kbt**2),
    }


def block_summaries(magnetizations, energies, n_sites, kbt, maximum_blocks=8):
    """Summarize contiguous blocks without treating correlated sweeps as IID."""
    magnetizations = np.asarray(magnetizations, dtype=float)
    energies = np.asarray(energies, dtype=float)
    n_blocks = min(maximum_blocks, max(1, magnetizations.size // 2))
    block_size = magnetizations.size // n_blocks
    summaries = []
    for index in range(n_blocks):
        start = index * block_size
        stop = (index + 1) * block_size
        summaries.append(
            summarize_samples(
                magnetizations[start:stop],
                energies[start:stop],
                n_sites,
                kbt,
            )
        )
    return summaries


def aggregate_block_summaries(summaries):
    if not summaries:
        raise ValueError("at least one block summary is required")
    result = {}
    for name in summaries[0]:
        values = np.asarray([summary[name] for summary in summaries])
        standard_error = (
            float(values.std(ddof=1) / math.sqrt(values.size))
            if values.size > 1
            else 0.0
        )
        result[name] = float(values.mean())
        result[f"{name}_se"] = standard_error
    result["n_blocks"] = len(summaries)
    return result


def estimate_binder_crossings(rows):
    """Interpolate the adjacent-size crossing nearest the reference Tc."""
    sizes = sorted({int(row["size"]) for row in rows})
    by_size = {
        size: {
            float(row["temperature"]): float(row["binder"])
            for row in rows
            if int(row["size"]) == size
        }
        for size in sizes
    }
    crossings = []
    for smaller, larger in zip(sizes, sizes[1:]):
        temperatures = sorted(set(by_size[smaller]) & set(by_size[larger]))
        differences = [
            by_size[smaller][temperature] - by_size[larger][temperature]
            for temperature in temperatures
        ]
        candidates = []
        for index, difference in enumerate(differences):
            if difference == 0.0:
                candidates.append(float(temperatures[index]))
                continue
            if index == len(differences) - 1:
                continue
            following = differences[index + 1]
            if difference * following < 0.0:
                low = temperatures[index]
                high = temperatures[index + 1]
                candidates.append(
                    float(
                        low
                        - difference
                        * (high - low)
                        / (following - difference)
                    )
                )
        if candidates:
            crossing = min(
                candidates,
                key=lambda value: abs(value - REFERENCE_TC_K),
            )
            crossings.append((smaller, larger, float(crossing)))
    return crossings


def fit_critical_magnetization(temperatures, magnetizations):
    """Fit A*(1-T/Tc)^b to positive data below the fitted Tc."""
    from scipy.optimize import curve_fit

    temperatures = np.asarray(temperatures, dtype=float)
    magnetizations = np.asarray(magnetizations, dtype=float)
    valid = (
        np.isfinite(temperatures)
        & np.isfinite(magnetizations)
        & (magnetizations > 0)
    )
    temperatures = temperatures[valid]
    magnetizations = magnetizations[valid]
    if temperatures.size < 4:
        raise ValueError(
            "at least four finite positive magnetization points are required"
        )

    def power_law(temperature, amplitude, critical_temperature, exponent):
        return amplitude * (1.0 - temperature / critical_temperature) ** exponent

    maximum_temperature = float(np.max(temperatures))
    parameters, _ = curve_fit(
        power_law,
        temperatures,
        magnetizations,
        p0=(1.0, max(REFERENCE_MC_TC_K, maximum_temperature + 0.5), REFERENCE_EXPONENT),
        bounds=(
            (0.0, np.nextafter(maximum_temperature, math.inf), 0.0),
            (2.0, max(2.0 * maximum_temperature, 2.0 * REFERENCE_TC_K), 2.0),
        ),
        maxfev=20000,
    )
    return {
        "amplitude": float(parameters[0]),
        "critical_temperature": float(parameters[1]),
        "exponent": float(parameters[2]),
    }


def assess_paper_comparison(sizes, crossings, critical_fit, maximum_length_error):
    """Classify a complete multi-size comparison against published values."""
    sizes = sorted(set(int(size) for size in sizes))
    single_size = len(sizes) == 1
    expected_pairs = set(zip(sizes, sizes[1:]))
    actual_pairs = {(int(a), int(b)) for a, b, _ in crossings}
    crossings_complete = bool(expected_pairs) and actual_pairs == expected_pairs
    crossing_values = [float(item[2]) for item in crossings]
    crossings_close = crossings_complete and all(
        abs(value - REFERENCE_TC_K) <= 0.05 * REFERENCE_TC_K
        for value in crossing_values
    )
    fit_available = critical_fit is not None
    fit_close = fit_available and (
        abs(critical_fit["critical_temperature"] - REFERENCE_MC_TC_K)
        <= 0.05 * REFERENCE_MC_TC_K
        and abs(critical_fit["exponent"] - REFERENCE_EXPONENT) <= 0.15
    )
    fixed_length = maximum_length_error < 2e-12
    complete = fit_available if single_size else crossings_complete and fit_available
    passed = bool(
        complete
        and fit_close
        and fixed_length
        and (single_size or crossings_close)
    )
    return {
        "mode": (
            "single_size_critical_fit" if single_size else "binder_and_critical_fit"
        ),
        "status": "passed" if passed else ("failed" if complete else "inconclusive"),
        "passed": passed,
        "crossings_complete": crossings_complete,
        "crossings_close": crossings_close,
        "fit_available": fit_available,
        "fit_close": bool(fit_close),
        "fixed_length": fixed_length,
    }


def simple_cubic_topology(size):
    """Return 3N unique positive-axis bonds and six neighbors per site."""
    sites = np.arange(size**3).reshape((size, size, size))
    pair_i = []
    pair_j = []
    neighbors = []
    for axis in range(3):
        pair_i.append(sites.ravel())
        pair_j.append(np.roll(sites, -1, axis=axis).ravel())
        neighbors.append(np.roll(sites, -1, axis=axis).ravel())
        neighbors.append(np.roll(sites, 1, axis=axis).ravel())
    return (
        np.concatenate(pair_i),
        np.concatenate(pair_j),
        np.stack(neighbors, axis=1),
    )


class FixedCubicHeisenbergEnergy:
    """Exact fixed-topology energy with O(6) single-spin local deltas."""

    def __init__(self, size, exchange=REFERENCE_J_EV):
        import cupy as cp

        pair_i, pair_j, neighbors = simple_cubic_topology(size)
        self.n_sites = size**3
        self.exchange = float(exchange)
        self.pair_i = cp.asarray(pair_i)
        self.pair_j = cp.asarray(pair_j)
        self.neighbors = cp.asarray(neighbors)

    def validate(self, state, conditions):
        if state.local.n_owned != self.n_sites:
            raise ValueError("state size does not match the cubic topology")

    def total_energy(self, state, conditions):
        import cupy as cp

        spins = state.spin.spins
        return float(
            -self.exchange
            * cp.sum(spins[self.pair_i] * spins[self.pair_j])
        )

    def delta_energy(self, state, proposal, conditions):
        import cupy as cp

        metadata = proposal.metadata
        if metadata.get("domain") != "canonical_spin":
            return None
        site = int(metadata["site"])
        old_spin = cp.asarray(metadata["old_spin"])
        new_spin = cp.asarray(metadata["new_spin"])
        local_sum = cp.sum(state.spin.spins[self.neighbors[site]], axis=0)
        return float(-self.exchange * cp.dot(new_spin - old_spin, local_sum))

    def invalidate(self):
        return None


class CheckerboardHeisenbergSampler:
    """Batched fixed-spin Metropolis sampler for even cubic benchmarks."""

    def __init__(self, state, energy, temperature, seed, theta_max):
        import cupy as cp

        from pydyn.constants import Constants

        size = round(energy.n_sites ** (1.0 / 3.0))
        if size**3 != energy.n_sites or size % 2:
            raise ValueError(
                "checkerboard sampling requires an even simple-cubic size"
            )
        sites = cp.arange(energy.n_sites).reshape((size, size, size))
        coordinates = cp.indices((size, size, size))
        parity = cp.sum(coordinates, axis=0).ravel() % 2
        self.colors = tuple(sites.ravel()[parity == color] for color in (0, 1))
        self.state = state
        self.energy = energy
        self.spins = state.spin.spins
        self.kbt = Constants.kB * float(temperature)
        self.cos_theta_min = math.cos(float(theta_max))
        self.rng = cp.random.default_rng(seed)
        self.current_energy = cp.asarray(
            energy.total_energy(state, conditions=None)
        )
        self.accepted = cp.asarray(0, dtype=cp.int64)
        self.attempt_count = 0

    @property
    def acceptance_rate(self):
        if self.attempt_count == 0:
            return 0.0
        return float(self.accepted) / self.attempt_count

    def _step_color(self, indices):
        import cupy as cp

        old_spins = self.spins[indices]
        references = cp.zeros_like(old_spins)
        use_x_axis = cp.abs(old_spins[:, 0]) < 0.9
        references[:, 0] = use_x_axis
        references[:, 1] = ~use_x_axis
        basis_1 = cp.cross(old_spins, references)
        basis_1 /= cp.linalg.norm(basis_1, axis=1, keepdims=True)
        basis_2 = cp.cross(old_spins, basis_1)

        cos_theta = self.rng.uniform(
            self.cos_theta_min, 1.0, size=indices.size
        )
        sin_theta = cp.sqrt(cp.maximum(0.0, 1.0 - cos_theta**2))
        phi = self.rng.uniform(0.0, 2.0 * math.pi, size=indices.size)
        new_spins = cos_theta[:, None] * old_spins + sin_theta[:, None] * (
            cp.cos(phi)[:, None] * basis_1
            + cp.sin(phi)[:, None] * basis_2
        )
        new_spins /= cp.linalg.norm(new_spins, axis=1, keepdims=True)

        local_sums = cp.sum(self.spins[self.energy.neighbors[indices]], axis=1)
        delta_energies = -self.energy.exchange * cp.sum(
            (new_spins - old_spins) * local_sums, axis=1
        )
        accepted = (delta_energies <= 0.0) | (
            cp.log(self.rng.random(indices.size))
            < -delta_energies / self.kbt
        )
        self.spins[indices[accepted]] = new_spins[accepted]
        self.current_energy += cp.sum(
            cp.where(accepted, delta_energies, 0.0)
        )
        self.accepted += cp.count_nonzero(accepted)

    def step(self):
        for indices in self.colors:
            self._step_color(indices)
        self.attempt_count += self.energy.n_sites

    def run(self, sweeps):
        for _ in range(sweeps):
            self.step()


def build_state(size, seed):
    import cupy as cp

    from pydyn.state import CanonicalSpinExtension, State

    rng = np.random.default_rng(seed)
    spins = rng.normal(size=(size**3, 3))
    spins /= np.linalg.norm(spins, axis=1, keepdims=True)
    positions = np.indices((size, size, size)).reshape(3, -1).T * 2.0
    state = State(
        r=cp.asarray(positions),
        p=cp.zeros((size**3, 3)),
        m=cp.ones(size**3),
        box=cp.eye(3) * (2.0 * size),
        atomic_number=cp.ones(size**3, dtype=int),
        pbc=cp.asarray([True, True, True]),
    )
    state.register_extension(CanonicalSpinExtension(spins=spins, inertias=1.0))
    return state


def reference_energy_checks(size):
    """Check the paper's ground energy and one exact local energy change."""
    import cupy as cp

    from pydyn.mc.proposal import ArrayPatch, PatchProposal

    state = build_state(size, seed=0)
    state.spin.spins[...] = cp.asarray([0.0, 0.0, 1.0])
    original = state.spin.spins.copy()
    energy = FixedCubicHeisenbergEnergy(size)
    ground_energy = energy.total_energy(state, conditions=None)
    site = 0
    old_spin = state.spin.spins[site].copy()
    new_spin = cp.asarray([1.0, 0.0, 0.0], dtype=old_spin.dtype)
    proposal = PatchProposal(
        state,
        [ArrayPatch(state.spin.spins, site, old_spin.copy(), new_spin.copy())],
        metadata={
            "domain": "canonical_spin",
            "site": site,
            "old_spin": old_spin.copy(),
            "new_spin": new_spin.copy(),
        },
    )
    local_delta = energy.delta_energy(state, proposal, conditions=None)
    proposal.apply()
    full_delta = energy.total_energy(state, conditions=None) - ground_energy
    proposal.revert()
    return {
        "size": size,
        "ground_energy_per_site": ground_energy / state.n_global,
        "expected_single_spin_delta": 6.0 * energy.exchange,
        "local_single_spin_delta": local_delta,
        "full_single_spin_delta": full_delta,
        "restoration_error": float(cp.max(cp.abs(state.spin.spins - original))),
    }


def run_chain(
    size,
    temperature,
    burn_in,
    sample_sweeps,
    sample_interval,
    seed,
    theta_max,
    engine="generic",
):
    if engine == "checkerboard":
        return run_checkerboard_chain(
            size,
            temperature,
            burn_in,
            sample_sweeps,
            sample_interval,
            seed,
            theta_max,
        )
    if engine != "generic":
        raise ValueError(f"unknown Monte Carlo engine: {engine!r}")

    import cupy as cp

    from pydyn.constants import Constants
    from pydyn.context import SimulationContext
    from pydyn.mc import (
        CanonicalTarget,
        MetropolisSampler,
        MonteCarlo,
        SpinRotationMove,
    )

    state = build_state(size, seed)
    initial_positions = state.local.r.copy()
    energy = FixedCubicHeisenbergEnergy(size)
    sampler = MetropolisSampler(
        moves=[SpinRotationMove(theta_max=theta_max)],
        energy=energy,
        target=CanonicalTarget(),
        seed=seed,
    )
    driver = MonteCarlo(
        state=state,
        context=SimulationContext(target_temp=temperature),
        sampler=sampler,
    )
    driver.run(burn_in)
    magnetizations = []
    energies = []
    maximum_length_error = 0.0
    for sweep in range(sample_sweeps):
        driver.step()
        if (sweep + 1) % sample_interval != 0:
            continue
        spins = state.spin.spins
        norms = cp.linalg.norm(spins, axis=1)
        maximum_length_error = max(
            maximum_length_error,
            float(cp.max(cp.abs(norms - 1.0))),
        )
        magnetization = cp.mean(spins, axis=0)
        magnetizations.append(float(cp.linalg.norm(magnetization)))
        energies.append(float(sampler.current_energy))

    exact_energy = energy.total_energy(state, driver.conditions)
    energy_error = abs(exact_energy - float(sampler.current_energy))
    atomic_change = float(cp.max(cp.abs(state.local.r - initial_positions)))
    blocks = block_summaries(
        magnetizations,
        energies,
        size**3,
        Constants.kB * temperature,
    )
    return {
        "blocks": blocks,
        "acceptance": driver.acceptance_rate,
        "maximum_length_error": maximum_length_error,
        "energy_cache_error": energy_error,
        "atomic_change": atomic_change,
    }


def run_checkerboard_chain(
    size,
    temperature,
    burn_in,
    sample_sweeps,
    sample_interval,
    seed,
    theta_max,
):
    import cupy as cp

    state = build_state(size, seed)
    initial_positions = state.local.r.copy()
    energy = FixedCubicHeisenbergEnergy(size)
    sampler = CheckerboardHeisenbergSampler(
        state=state,
        energy=energy,
        temperature=temperature,
        seed=seed,
        theta_max=theta_max,
    )
    sampler.run(burn_in)

    sample_count = sample_sweeps // sample_interval
    magnetizations = cp.empty(sample_count)
    energies = cp.empty(sample_count)
    length_errors = cp.empty(sample_count)
    sample_index = 0
    for sweep in range(sample_sweeps):
        sampler.step()
        if (sweep + 1) % sample_interval != 0:
            continue
        spins = state.spin.spins
        magnetizations[sample_index] = cp.linalg.norm(cp.mean(spins, axis=0))
        length_errors[sample_index] = cp.max(
            cp.abs(cp.linalg.norm(spins, axis=1) - 1.0)
        )
        energies[sample_index] = sampler.current_energy
        sample_index += 1

    magnetizations_host = cp.asnumpy(magnetizations)
    energies_host = cp.asnumpy(energies)
    maximum_length_error = float(cp.max(length_errors))
    exact_energy = energy.total_energy(state, conditions=None)
    energy_error = abs(exact_energy - float(sampler.current_energy))
    atomic_change = float(cp.max(cp.abs(state.local.r - initial_positions)))
    blocks = block_summaries(
        magnetizations_host,
        energies_host,
        size**3,
        8.617333262145e-5 * temperature,
    )
    return {
        "blocks": blocks,
        "acceptance": sampler.acceptance_rate,
        "maximum_length_error": maximum_length_error,
        "energy_cache_error": energy_error,
        "atomic_change": atomic_change,
    }


def run_benchmark(args):
    rows = []
    energy_checks = [reference_energy_checks(size) for size in args.sizes]
    reference_energy_valid = all(
        abs(check["ground_energy_per_site"] + 3.0 * REFERENCE_J_EV) < 1e-12
        and abs(
            check["local_single_spin_delta"]
            - check["expected_single_spin_delta"]
        )
        < 1e-12
        and abs(
            check["full_single_spin_delta"]
            - check["expected_single_spin_delta"]
        )
        < 1e-12
        and check["restoration_error"] == 0.0
        for check in energy_checks
    )
    maximum_length_error = 0.0
    maximum_energy_cache_error = 0.0
    maximum_atomic_change = 0.0
    for size in args.sizes:
        for temperature in args.temperatures:
            blocks = []
            acceptances = []
            for seed in args.seeds:
                chain = run_chain(
                    size,
                    temperature,
                    args.burn_in_sweeps,
                    args.sample_sweeps,
                    args.sample_interval,
                    seed,
                    args.theta_max,
                    engine=args.engine,
                )
                blocks.extend(chain["blocks"])
                acceptances.append(chain["acceptance"])
                maximum_length_error = max(
                    maximum_length_error, chain["maximum_length_error"]
                )
                maximum_energy_cache_error = max(
                    maximum_energy_cache_error, chain["energy_cache_error"]
                )
                maximum_atomic_change = max(
                    maximum_atomic_change, chain["atomic_change"]
                )
            row = aggregate_block_summaries(blocks)
            row.update(
                size=size,
                temperature=temperature,
                reduced_temperature=temperature * 8.617333262145e-5 / REFERENCE_J_EV,
                acceptance=float(np.mean(acceptances)),
            )
            rows.append(row)
            print(
                f"L={size:2d} T={temperature:5.2f} K "
                f"M={row['magnetization']:.6f}+/-{row['magnetization_se']:.2e} "
                f"U4={row['binder']:.6f}+/-{row['binder_se']:.2e} "
                f"chi={row['susceptibility']:.6g} "
                f"Cv/N={row['specific_heat_per_site']:.6g} "
                f"E/N={row['energy_per_site']:.8e} "
                f"acc={row['acceptance']:.4f}"
            )

    crossings = estimate_binder_crossings(rows)
    largest_size = max(args.sizes)
    fit_rows = [
        row
        for row in rows
        if row["size"] == largest_size
        and row["temperature"] <= args.fit_max_temperature
    ]
    try:
        critical_fit = fit_critical_magnetization(
            [row["temperature"] for row in fit_rows],
            [row["magnetization"] for row in fit_rows],
        )
    except ValueError:
        critical_fit = None
    assessment = assess_paper_comparison(
        args.sizes,
        crossings,
        critical_fit,
        maximum_length_error,
    )
    numerical_integrity = (
        reference_energy_valid
        and maximum_length_error < 2e-12
        and maximum_energy_cache_error < 1e-9
        and maximum_atomic_change == 0.0
    )
    return {
        "reference": {
            "exchange_eV": REFERENCE_J_EV,
            "critical_temperature_K": REFERENCE_TC_K,
            "paper_mc_critical_temperature_K": REFERENCE_MC_TC_K,
            "paper_exponent": REFERENCE_EXPONENT,
            "paper_binder_crossing_K": REFERENCE_BINDER_CROSSING_K,
            "paper_binder_uncertainty_K": REFERENCE_BINDER_UNCERTAINTY_K,
        },
        "parameters": {
            "engine": args.engine,
            "sizes": args.sizes,
            "temperatures": args.temperatures,
            "burn_in_sweeps": args.burn_in_sweeps,
            "sample_sweeps": args.sample_sweeps,
            "sample_interval": args.sample_interval,
            "seeds": args.seeds,
            "theta_max": args.theta_max,
        },
        "rows": rows,
        "energy_checks": energy_checks,
        "reference_energy_valid": reference_energy_valid,
        "crossings": crossings,
        "critical_fit": critical_fit,
        "assessment": assessment,
        "numerical_integrity": numerical_integrity,
        "maximum_length_error": maximum_length_error,
        "maximum_energy_cache_error": maximum_energy_cache_error,
        "maximum_atomic_change": maximum_atomic_change,
    }


def print_summary(result):
    print("Spirit paper reference: Tc=16.71 K, MC Tc=16.60 K, b=0.33")
    for smaller, larger, temperature in result["crossings"]:
        print(f"Binder crossing L={smaller}/{larger}: {temperature:.6f} K")
    if result["critical_fit"] is None:
        print("Critical fit: unavailable (need at least four low-temperature points)")
    else:
        fit = result["critical_fit"]
        print(
            f"Critical fit: Tc={fit['critical_temperature']:.6f} K, "
            f"b={fit['exponent']:.6f}, A={fit['amplitude']:.6f}"
        )
    print(f"Reference energy checks: {result['reference_energy_valid']}")
    print(f"Fixed-length invariant: {result['maximum_length_error'] < 2e-12}")
    print(f"Maximum spin-length error: {result['maximum_length_error']:.6e}")
    print(f"Maximum energy-cache error: {result['maximum_energy_cache_error']:.6e} eV")
    print(f"Atomic coordinates fixed: {result['maximum_atomic_change'] == 0.0}")
    print(f"Numerical integrity: {result['numerical_integrity']}")
    print(f"Paper comparison status: {result['assessment']['status']}")


def main():
    args = parse_args()
    result = run_benchmark(args)
    print_summary(result)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if not result["numerical_integrity"]:
        return 1
    if args.require_paper_match and not result["assessment"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
