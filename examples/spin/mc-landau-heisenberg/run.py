"""Sample soft or fixed-length Landau--Heisenberg spins with Monte Carlo."""

import argparse
import math


SOFT_A = 0.05
SOFT_B = 0.10
SOFT_J = 0.005
FIXED_J = 0.01
TSPIN_DT = 0.001
TSPIN_STEPS_PER_SWEEP = 10
COMPARISON_SEEDS = 4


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
    parser.add_argument("--mode", choices=("soft", "fixed"), default="soft")
    parser.add_argument("--temperature", type=positive_float, default=500.0)
    parser.add_argument("--size", type=positive_int, default=4)
    parser.add_argument("--burn-in-sweeps", type=nonnegative_int, default=500)
    parser.add_argument("--sample-sweeps", type=positive_int, default=1000)
    parser.add_argument("--sample-interval", type=positive_int, default=5)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--compare-tspin", action="store_true")
    args = parser.parse_args()
    if args.size < 3:
        parser.error("--size must be at least 3")
    if args.sample_interval > args.sample_sweeps:
        parser.error("--sample-interval must not exceed --sample-sweeps")
    if args.compare_tspin and args.mode != "soft":
        parser.error("--compare-tspin requires --mode soft")
    return args


def simple_cubic_pairs(size):
    """Return each positive-axis periodic nearest-neighbor bond once."""
    import numpy as np

    sites = np.arange(size**3).reshape((size, size, size))
    left = []
    right = []
    for axis in range(3):
        left.append(sites.ravel())
        right.append(np.roll(sites, -1, axis=axis).ravel())
    return np.concatenate(left), np.concatenate(right)


def block_means(values, block_size=None):
    """Return complete contiguous block means for correlated samples."""
    import numpy as np

    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or data.size == 0 or not np.all(np.isfinite(data)):
        raise ValueError("values must be a nonempty finite one-dimensional array")
    if block_size is None:
        block_size = max(1, data.size // 8)
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("block_size must be a positive integer")
    if block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    n_blocks = data.size // block_size
    if n_blocks == 0:
        raise ValueError("block_size exceeds the number of samples")
    return data[: n_blocks * block_size].reshape(n_blocks, block_size).mean(axis=1)


def mean_and_standard_error(values, block_size=None):
    """Estimate a mean and standard error from contiguous block means."""
    import numpy as np

    means = block_means(values, block_size)
    standard_error = (
        float(means.std(ddof=1) / math.sqrt(means.size))
        if means.size > 1
        else 0.0
    )
    return float(means.mean()), standard_error, int(means.size)


class FixedPairLandauHeisenberg:
    """Factory wrapper defined lazily so ``--help`` avoids CuPy imports."""

    @staticmethod
    def create(pair_i, pair_j, **parameters):
        import cupy as cp

        from pydyn.forces.landau_heisenberg_force import (
            LandauHeisenbergForceModel,
        )

        class Model(LandauHeisenbergForceModel):
            def __init__(self):
                super().__init__(**parameters)
                self._pair_i = cp.asarray(pair_i, dtype=int)
                self._pair_j = cp.asarray(pair_j, dtype=int)

            def _neighbor_pairs(self, state):
                return self._pair_i, self._pair_j

        return Model()


def initial_spins(n_active, mode, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n_active, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    if mode == "soft":
        directions *= 0.75
    spins = np.zeros((n_active + 1, 3))
    spins[:n_active] = directions
    return spins


def build_state(size, mode, seed):
    import cupy as cp
    import numpy as np

    from pydyn.state import CanonicalSpinExtension, State

    n_active = size**3
    positions = np.zeros((n_active + 1, 3))
    positions[:n_active] = (
        np.indices((size, size, size)).reshape(3, -1).T * 2.0
    )
    positions[-1] = [100.0, 100.0, 100.0]
    active_mask = np.zeros(n_active + 1, dtype=bool)
    active_mask[:n_active] = True
    state = State(
        r=cp.asarray(positions),
        p=cp.zeros((n_active + 1, 3)),
        m=cp.ones(n_active + 1),
        box=cp.eye(3) * (2.0 * size),
        atomic_number=cp.ones(n_active + 1, dtype=int),
        pbc=cp.asarray([True, True, True]),
    )
    state.register_extension(
        CanonicalSpinExtension(
            spins=initial_spins(n_active, mode, seed),
            inertias=0.002,
            active_mask=active_mask,
        )
    )
    return state


def build_model(size, mode):
    pair_i, pair_j = simple_cubic_pairs(size)
    parameters = (
        {"a": SOFT_A, "b": SOFT_B, "J": SOFT_J}
        if mode == "soft"
        else {"a": 0.0, "b": 0.0, "J": FIXED_J}
    )
    return FixedPairLandauHeisenberg.create(pair_i, pair_j, **parameters)


def instantaneous_observables(state, energy):
    import cupy as cp

    active = state.spin.active_mask
    spins = state.spin.spins[active]
    norms = cp.linalg.norm(spins, axis=1)
    magnetization = cp.mean(spins, axis=0)
    return {
        "energy_per_site": float(energy) / int(cp.count_nonzero(active)),
        "mean_norm": float(cp.mean(norms)),
        "mean_norm2": float(cp.mean(norms**2)),
        "norm_q25": float(cp.quantile(norms, 0.25)),
        "norm_median": float(cp.quantile(norms, 0.50)),
        "norm_q75": float(cp.quantile(norms, 0.75)),
        "magnetization2": float(cp.dot(magnetization, magnetization)),
    }


def summarize_samples(samples):
    import numpy as np

    summary = {}
    blocks = {}
    for name in (
        "energy_per_site",
        "mean_norm",
        "mean_norm2",
        "norm_q25",
        "norm_median",
        "norm_q75",
        "magnetization2",
    ):
        values = [item[name] for item in samples]
        mean, se, count = mean_and_standard_error(values)
        summary[name] = (mean, se, count)
        blocks[name] = block_means(values).tolist()

    m2 = np.asarray([item["magnetization2"] for item in samples])
    block_size = max(1, len(m2) // 8)
    n_blocks = len(m2) // block_size
    binder_blocks = []
    for block in m2[: n_blocks * block_size].reshape(n_blocks, block_size):
        mean_m2 = float(block.mean())
        binder_blocks.append(
            1.0 - float(np.mean(block**2)) / (3.0 * mean_m2**2)
            if mean_m2 > 0.0
            else 0.0
        )
    summary["binder"] = mean_and_standard_error(binder_blocks, block_size=1)
    blocks["binder"] = binder_blocks
    return summary, blocks


def run_mc(args, seed=None, quiet=False):
    import cupy as cp

    from pydyn.context import SimulationContext
    from pydyn.forces.evaluator import ForceEvaluator
    from pydyn.forces.properties import MAGNETIC_ENERGY
    from pydyn.mc.driver import MonteCarlo
    from pydyn.mc.energy import ForceEvaluatorEnergy
    from pydyn.mc.moves import CartesianSpinMove, SpinRotationMove
    from pydyn.mc.sampler import MetropolisSampler
    from pydyn.mc.targets import CanonicalTarget

    seed = args.seed if seed is None else seed
    state = build_state(args.size, args.mode, seed)
    initial_positions = state.r.copy()
    initial_norms = cp.linalg.norm(
        state.spin.spins[state.spin.active_mask], axis=1
    )
    model = build_model(args.size, args.mode)
    evaluator = ForceEvaluator.from_model(model)
    move = (
        CartesianSpinMove(width=0.35)
        if args.mode == "soft"
        else SpinRotationMove(theta_max=1.0)
    )
    sampler = MetropolisSampler(
        moves=[move],
        energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
        target=CanonicalTarget(),
        seed=seed,
    )
    driver = MonteCarlo(
        state,
        SimulationContext(target_temp=args.temperature),
        sampler,
    )
    driver.run(args.burn_in_sweeps)
    samples = []
    for sweep in range(args.sample_sweeps):
        driver.step()
        if (sweep + 1) % args.sample_interval == 0:
            samples.append(
                instantaneous_observables(state, sampler.current_energy)
            )
    summary, blocks = summarize_samples(samples)
    current_norms = cp.linalg.norm(
        state.spin.spins[state.spin.active_mask], axis=1
    )
    length_error = float(cp.max(cp.abs(current_norms - initial_norms)))
    inactive_norm = float(cp.linalg.norm(state.spin.spins[~state.spin.active_mask]))
    atomic_change = float(cp.max(cp.abs(state.r - initial_positions)))
    fixed_invariant = args.mode != "fixed" or length_error < 2e-12
    result = {
        "summary": summary,
        "blocks": blocks,
        "acceptance": sampler.acceptance_rate,
        "length_error": length_error,
        "inactive_norm": inactive_norm,
        "atomic_change": atomic_change,
        "fixed_invariant": fixed_invariant,
    }
    if not quiet:
        print_report("Monte Carlo", args, result)
    return result


def run_tspin(args, seed, quiet=True):
    import cupy as cp

    from pydyn.context import SimulationContext
    from pydyn.ensembles.tspin import TSPINNVT
    from pydyn.forces.evaluator import ForceEvaluator
    from pydyn.forces.properties import MAGNETIC_ENERGY
    from pydyn.initializer import TSPINMaxwellBoltzmannDistribution
    from pydyn.simulation import Simulation

    state = build_state(args.size, "soft", seed)
    initial_positions = state.r.copy()
    model = build_model(args.size, "soft")
    evaluator = ForceEvaluator.from_model(model)
    cp.random.seed(seed)
    simulation = Simulation(
        state=state,
        context=SimulationContext(target_temp=args.temperature),
        dt=TSPIN_DT,
        initializer=[TSPINMaxwellBoltzmannDistribution()],
        ensemble=TSPINNVT(0.05, evaluator),
    )
    simulation.initialize()
    simulation.run(args.burn_in_sweeps * TSPIN_STEPS_PER_SWEEP)
    samples = []
    sample_stride = args.sample_interval * TSPIN_STEPS_PER_SWEEP
    total_steps = args.sample_sweeps * TSPIN_STEPS_PER_SWEEP
    for step in range(total_steps):
        simulation.step()
        if (step + 1) % sample_stride == 0:
            energy = evaluator.compute(
                state,
                simulation.conditions,
                properties=[MAGNETIC_ENERGY],
            )[MAGNETIC_ENERGY]
            samples.append(instantaneous_observables(state, energy))
    summary, blocks = summarize_samples(samples)
    inactive_norm = float(cp.linalg.norm(state.spin.spins[~state.spin.active_mask]))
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
    result = {
        "summary": summary,
        "blocks": blocks,
        "acceptance": float("nan"),
        "length_error": float("nan"),
        "inactive_norm": inactive_norm,
        "atomic_change": atomic_change,
        "fixed_invariant": finite,
    }
    if not quiet:
        print_report("TSPIN NVT", args, result)
    return result


def print_report(label, args, result):
    print(
        f"{label}: mode={args.mode}, size={args.size}^3 active sites, "
        f"T={args.temperature:g} K, seed={args.seed}"
    )
    for name, display in (
        ("energy_per_site", "E/N"),
        ("mean_norm", "<|S|>"),
        ("mean_norm2", "<|S|^2>"),
        ("norm_q25", "|S| q25"),
        ("norm_median", "|S| median"),
        ("norm_q75", "|S| q75"),
        ("magnetization2", "<M^2>"),
        ("binder", "Binder"),
    ):
        mean, se, count = result["summary"][name]
        print(f"{display}: {mean:.8e} +/- {se:.3e} ({count} blocks)")
    print(f"Acceptance rate: {result['acceptance']:.6f}")
    print(f"Fixed-length invariant: {result['fixed_invariant']}")
    print(f"Maximum length change: {result['length_error']:.6e}")
    print(f"Inactive norm: {result['inactive_norm']:.6e}")
    print(f"Atomic-coordinate change: {result['atomic_change']:.6e}")
    print(
        f"Sweeps: burn-in={args.burn_in_sweeps}, sample={args.sample_sweeps}; "
        f"attempts/sweep={args.size**3}; no physical time is assigned"
    )


def compare_tspin(args):
    import numpy as np

    mc_blocks = {}
    tspin_blocks = {}
    acceptances = []
    all_invariants = True
    for offset in range(COMPARISON_SEEDS):
        seed = args.seed + offset
        mc = run_mc(args, seed=seed, quiet=True)
        tspin = run_tspin(args, seed=seed, quiet=True)
        acceptances.append(mc["acceptance"])
        all_invariants = all_invariants and all(
            (
                mc["inactive_norm"] == 0.0,
                mc["atomic_change"] == 0.0,
                tspin["inactive_norm"] == 0.0,
                tspin["atomic_change"] == 0.0,
                tspin["fixed_invariant"],
            )
        )
        for name in mc["blocks"]:
            mc_blocks.setdefault(name, []).extend(mc["blocks"][name])
            tspin_blocks.setdefault(name, []).extend(tspin["blocks"][name])

    print(f"MC/TSPIN comparison ({COMPARISON_SEEDS} independent seeds)")
    passed = all_invariants
    for name, display in (
        ("energy_per_site", "E/N"),
        ("mean_norm", "<|S|>"),
        ("mean_norm2", "<|S|^2>"),
        ("norm_q25", "|S| q25"),
        ("norm_median", "|S| median"),
        ("norm_q75", "|S| q75"),
        ("magnetization2", "<M^2>"),
        ("binder", "Binder"),
    ):
        mean_mc, se_mc, n_mc = mean_and_standard_error(
            mc_blocks[name], block_size=1
        )
        mean_tspin, se_tspin, n_tspin = mean_and_standard_error(
            tspin_blocks[name], block_size=1
        )
        combined = math.sqrt(se_mc**2 + se_tspin**2)
        difference = abs(mean_mc - mean_tspin)
        normalized = difference / combined if combined > 0 else math.inf
        item_passed = difference <= 4.0 * combined
        passed = passed and item_passed
        print(
            f"{display}: MC={mean_mc:.8e}+/-{se_mc:.3e} ({n_mc} blocks), "
            f"TSPIN={mean_tspin:.8e}+/-{se_tspin:.3e} ({n_tspin} blocks), "
            f"normalized_difference={normalized:.3f}, pass={item_passed}"
        )
    print(f"MC acceptance across seeds: {np.mean(acceptances):.6f}")
    print(f"Fixed atoms and inactive-zero invariant: {all_invariants}")
    print(f"MC/TSPIN comparison passed: {passed}")
    return passed


def main():
    args = parse_args()
    result = run_mc(args)
    passed = result["fixed_invariant"]
    if args.compare_tspin:
        passed = compare_tspin(args) and passed
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
