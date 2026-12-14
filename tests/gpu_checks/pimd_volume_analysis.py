"""Analyse independent, post-equilibration MTK volume trajectories.

Pass one completed pimd_volume_reference.py NPZ per independent seed. The
script checks frame cadence, production length, model and reference before
pooling. The volume unit is Å³ and the time unit is ps. Use
--compare for a second group of independent seeds at the same state point.

The initial positive-pair autocorrelation estimate guides the time-block size.
Errors come from deleting whole time blocks that never span two seeds. The CDF
probes use fixed reference quantiles, so their block errors account for
correlations without an iid distribution-test assumption.
"""

import argparse
import json
from pathlib import Path

import numpy as np


PROBABILITIES = np.array([0.1, 0.5, 0.9])
FIELDS = ("mean_A3", "sd_A3", "cdf_at_q10", "cdf_at_q50", "cdf_at_q90")


def load_run(path, reference):
    with np.load(path, allow_pickle=False) as data:
        volume = data["volume"]
        if volume.ndim != 1 or not np.all(np.isfinite(volume) & (volume > 0)):
            raise ValueError(f"{path}: expected a finite, positive 1D volume series")
        burn = data["burn_samples"].item()
        stride = data["stride"].item()
        seed = data["seed"].item()
        dt = float(data["dt_ps"].item())
        if (not isinstance(burn, int) or burn < 0 or len(volume) - burn < 8
                or not isinstance(stride, int) or stride < 1
                or not isinstance(seed, int) or not np.isfinite(dt) or dt <= 0):
            raise ValueError(f"{path}: invalid seed/cadence/burn or fewer than 8 retained samples")
        # The fixture publishes partial progress to the same file. A partial
        # trajectory cannot represent the predeclared production segment.
        if data["completed_steps"].item() != data["target_steps"].item():
            raise ValueError(f"{path}: production run is still incomplete")
        if data["completed_steps"].item() != len(volume) * stride:
            raise ValueError(f"{path}: frame count differs from the recorded cadence")
        if (not np.array_equal(data["reference_grid"], reference["grid"])
                or not np.array_equal(data["reference_cdf"], reference["cdf"])
                or not np.array_equal([data["reference_mean"], data["reference_sd"]],
                                      reference["expected"][:2])):
            raise ValueError(f"{path}: analytic volume reference differs")
        model = {k: data[k].tolist() for k in
                 ("beads", "temperature_K", "V0", "A", "k0", "coefficients", "mass_amu")}
        protocol = {k: data[k].item() for k in ("classical", "tau_p_ps", "tau_t_ps")}
        return dict(path=str(path), seed=seed, dt_ps=dt, stride=stride, model=model,
                    protocol=protocol, burn_samples=burn, series=volume[burn:].astype(float, copy=False))


def load_reference(path):
    with np.load(path, allow_pickle=False) as data:
        grid = np.array(data["reference_grid"], dtype=float)
        cdf = np.array(data["reference_cdf"], dtype=float)
        mean, sd = (float(data[key].item()) for key in ("reference_mean", "reference_sd"))
    if (grid.ndim != 1 or grid.shape != cdf.shape or grid.size < 2
            or not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0)
            or not np.all(np.isfinite(cdf)) or not np.all(np.diff(cdf) >= 0)
            or np.any((cdf < -1e-10) | (cdf > 1 + 1e-10))
            or cdf[0] > 1e-6 or cdf[-1] < 1 - 1e-6
            or not np.isfinite([mean, sd]).all() or mean <= 0 or sd <= 0):
        raise ValueError(f"{path}: invalid volume reference grid, CDF or moments")
    cuts = np.interp(PROBABILITIES, cdf, grid)
    return dict(grid=grid, cdf=cdf, cuts=cuts, expected=np.r_[mean, sd, PROBABILITIES])


def metrics(volume, cuts):
    return np.r_[volume.mean(), volume.std(), [(volume <= q).mean() for q in cuts]]


def inefficiency(values):
    """FFT autocorrelation and initial monotone positive pairs, in saved frames."""
    x = values.astype(float, copy=False) - values.mean()
    if not np.any(x):
        return None
    n = len(x)
    fft_length = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(x, n=fft_length)
    cov = np.fft.irfft(spectrum * spectrum.conj(), n=fft_length)[:n // 2]
    rho = cov / cov[0]
    pairs = rho[:(len(rho) // 2) * 2].reshape(-1, 2).sum(axis=1)
    pairs = np.minimum.accumulate(pairs)
    return max(1., float(2 * pairs[pairs > 0].sum() - 1))


def block_errors(series, cuts, size):
    """Delete-one-block SE of mean, nonlinear SD and empirical CDF values."""
    counts = [len(v) // size for v in series]
    kept = [v[:n * size].reshape(n, size) for v, n in zip(series, counts) if n]
    nblocks = sum(counts)
    report = dict(block_samples=size, blocks_per_seed=counts,
                  trailing_samples_excluded_from_se=sum(len(v) % size for v in series))
    if nblocks < 2:
        return report, None
    # Center before squaring for stable leave-one-block variance.
    values = np.concatenate(kept)
    center = values.mean()
    dv = values - center
    summaries = np.column_stack([dv.mean(axis=1), (dv * dv).mean(axis=1),
                                 *[(values <= q).mean(axis=1) for q in cuts]])
    leave_one = (summaries.sum(axis=0) - summaries) / (nblocks - 1)
    leave_one[:, 1] = np.sqrt(np.maximum(0, leave_one[:, 1] - leave_one[:, 0]**2))
    error = np.sqrt((nblocks - 1) / nblocks * ((leave_one - leave_one.mean(axis=0))**2).sum(axis=0))
    return report, error


def named(vector):
    return dict(zip(FIELDS, map(float, vector))) if vector is not None else None


def difference(values, expected, error):
    delta = values - expected
    scores = None if error is None else {
        name: float(d / se) if se > 0 else None for name, d, se in zip(FIELDS, delta, error)
    }
    return dict(difference=named(delta), difference_over_se=scores)


def analyze(paths, reference, block_size):
    runs = [load_run(path, reference) for path in paths]
    cadences = {(run["dt_ps"], run["stride"]) for run in runs}
    seeds = [run["seed"] for run in runs]
    if len(cadences) != 1 or len(set(seeds)) != len(seeds):
        raise ValueError("Trajectories in one group need matching cadence and distinct seeds")
    model, protocol = runs[0]["model"], runs[0]["protocol"]
    if any(run["model"] != model or run["protocol"] != protocol for run in runs):
        raise ValueError("Trajectories in one group must share model and protocol")
    series = [run["series"] for run in runs]
    pool = np.concatenate(series)
    cuts = reference["cuts"]
    estimate = metrics(pool, cuts)
    seed_reports = []
    longest = 1.
    for run in runs:
        v = run["series"]
        probes = [v, (v - estimate[0])**2, *(v <= q for q in cuts)]
        ineff = {name: inefficiency(probe) for name, probe in zip(FIELDS, probes)}
        longest = max([longest] + [g for g in ineff.values() if g is not None])
        seed_reports.append({
            **{key: run[key] for key in ("path", "seed", "burn_samples")},
            "retained_samples": len(v), "estimates": named(metrics(v, cuts)),
            "statistical_inefficiency_frames": ineff,
        })

    # Ten correlation times if tau_int is defined as g / 2. Always report
    # half/double choices; short runs may lack blocks for the largest choice.
    size = block_size if block_size is not None else max(1, int(np.ceil(5 * longest)))
    if size < 1:
        raise ValueError("--block-samples must be a positive integer")
    sizes = sorted({max(1, size // 2), size, size * 2})
    sensitivity = {}
    for b in sizes:
        details, se = block_errors(series, cuts, b)
        sensitivity[str(b)] = dict(**details, standard_error=named(se))
    primary, se = block_errors(series, cuts, size)
    ps_per_sample = runs[0]["dt_ps"] * runs[0]["stride"]

    halves = [[], []]
    for v, report in zip(series, seed_reports):
        _, single_se = block_errors([v], cuts, size)
        report["block_standard_error"] = named(single_se)
        h = len(v) // 2
        report["half_means_A3"] = [float(v[:h].mean()), float(v[-h:].mean())]
        report["half_sds_A3"] = [float(v[:h].std()), float(v[-h:].std())]
        halves[0].append(v[:h])
        halves[1].append(v[-h:])
    half_values = [metrics(np.concatenate(parts), cuts) for parts in halves]
    half_errors = [block_errors(parts, cuts, size)[1] for parts in halves]
    combined_se = (None if any(e is None for e in half_errors)
                   else np.hypot(half_errors[0], half_errors[1]))

    nseeds = len(series)
    # Equal-weight between-run SE is most informative for equal-length repeats.
    seed_values = np.stack([metrics(v, cuts) for v in series])
    between = seed_values.std(axis=0, ddof=1) / np.sqrt(nseeds) if nseeds > 1 else None
    sorted_values = np.sort(pool)
    reference_at_v = np.interp(sorted_values, reference["grid"], reference["cdf"])
    ranks = np.arange(1, len(pool) + 1) / len(pool)
    ks = max(np.max(ranks - reference_at_v), np.max(reference_at_v - ranks + 1 / len(pool)))

    flags = []
    if nseeds < 2:
        flags.append("Only one independent seed")
    if sum(primary["blocks_per_seed"]) < 16 or min(primary["blocks_per_seed"]) < 4:
        flags.append("Fewer than 16 pooled time blocks or fewer than 4 per seed")
    if any(any(g is None for g in r["statistical_inefficiency_frames"].values())
           for r in seed_reports):
        flags.append("At least one per-seed diagnostic is constant")
    if len({len(v) for v in series}) > 1:
        flags.append("Unequal run lengths: pooled estimates weight frames; between-seed SE weights runs")
    report = dict(
        model=model, protocol=protocol, estimates=named(estimate), block_standard_error=named(se),
        equal_weight_between_seed_standard_error=named(between),
        retained_samples=len(pool), sample_interval_ps=ps_per_sample,
        primary_block_samples=size, primary_block_ps=size * ps_per_sample,
        reference_quantiles_A3=cuts.tolist(), empirical_quantiles_A3=np.quantile(pool, PROBABILITIES).tolist(),
        ks_distance_to_reference=float(ks), reference_estimates=named(reference["expected"]),
        reference_comparison=difference(estimate, reference["expected"], se),
        block_sensitivity=sensitivity, seed_diagnostics=seed_reports, sampling_flags=flags,
        half_diagnostics=dict(first=named(half_values[0]), second=named(half_values[1]),
                              **difference(half_values[1], half_values[0], combined_se)),
    )
    return report, estimate, se, set(seeds), sorted_values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="one NPZ per independent seed")
    parser.add_argument("--compare", nargs="+", type=Path, help="second group at the same state point")
    parser.add_argument("--reference", type=Path, help="reference NPZ (default: first trajectory)")
    parser.add_argument("--block-samples", type=int, help="override automatic time block length")
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    reference = load_reference(args.reference or args.paths[0])
    group, estimate, se, seeds, volumes = analyze(args.paths, reference, args.block_samples)
    result = dict(primary=group)
    if args.compare:
        other, other_estimate, other_se, other_seeds, other_volumes = analyze(
            args.compare, reference, args.block_samples)
        if other["model"] != group["model"]:
            parser.error("Comparison groups must share a physical volume distribution")
        if seeds & other_seeds:
            parser.error("Independent comparison requires distinct seeds across groups")
        combined = None if se is None or other_se is None else np.hypot(se, other_se)
        grid = np.union1d(volumes, other_volumes)
        observed_gap = (np.searchsorted(volumes, grid, side="right") / len(volumes)
                        - np.searchsorted(other_volumes, grid, side="right") / len(other_volumes))
        result["comparison_group"] = other
        result["primary_minus_comparison"] = {
            "empirical_cdf_max_gap": float(np.abs(observed_gap).max()),
            "independent_standard_error": named(combined), **difference(estimate, other_estimate, combined)
        }
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
