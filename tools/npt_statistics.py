"""Calibrate partially coupled NPT on bulk Si using a supplied NEP model.

Run from the checkout with python -m tools.npt_statistics. Retain the raw
observation series so other analyses need no GPU or access to private weights.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


DT_PS = 0.001
REPEAT_STEPS = 100
BURN_STEPS = 20_000
SAMPLE_STEPS = 80_000
STRIDE = 10
SEEDS = (157, 283)
COLUMNS = ("temperature_K", "pressure_GPa", "volume_A3", "pxx_GPa", "pyy_GPa", "pzz_GPa")


def estimate(x):
    """Estimate inefficiency using positive, decreasing autocovariance pairs.

    For slow modes, also estimate the error from twenty batch means. Use
    the larger error and never claim more than one effective sample per row.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 40 or n % 20 or not np.isfinite(x).all() or x.std() == 0:
        raise ValueError("Need varying finite samples in 20 equal blocks of at least two")
    sd = x.std(ddof=1)
    transform = np.fft.rfft(x - x.mean(), n=2 * n)
    covariance = np.fft.irfft(transform * transform.conj(), n=2 * n)[:n]
    rho = covariance / covariance[0]
    pairs = np.minimum.accumulate(rho.reshape(-1, 2).sum(axis=1))
    g = max(1.0, 2 * pairs[pairs > 0].sum() - 1)
    batch_se = x.reshape(20, -1).mean(axis=1).std(ddof=1) / np.sqrt(20)
    se = max(sd * np.sqrt(g / n), batch_se)
    return dict(mean=x.mean(), sd=sd, q05_q50_q95=np.quantile(x, [.05, .5, .95]).tolist(),
                lag_one=rho[1], tau_int_steps=g * STRIDE / 2, batch_se=batch_se,
                ess=min(float(n), (sd / se)**2), mean_se=se)


def difference(a, b):
    """Absolute difference of means in units of combined standard error."""
    return abs(a["mean"] - b["mean"]) / np.hypot(a["mean_se"], b["mean_se"])


def summarize(rows, *, sample_steps=SAMPLE_STEPS):
    """Estimate mean and variance uncertainty with separate correlation scales."""
    expected = np.arange(STRIDE, BURN_STEPS + sample_steps + 1, STRIDE)
    np.testing.assert_array_equal(rows[:, 0], expected)
    if not np.isfinite(rows).all() or np.any(rows[:, [1, 3]] <= 0):
        raise ValueError("Invalid temperature, pressure or volume record")

    def squared(x):
        # The variance influence series up to a constant. Center each window
        # separately so a change in the mean cannot inflate a half's spread.
        return (x - x.mean())**2

    def stats(x, left, right):
        return {**estimate(x), "split_z": difference(estimate(left), estimate(right))}

    result = {}
    for j, name in enumerate(COLUMNS, 1):
        observed = rows[expected > BURN_STEPS, j]
        a, b = np.split(observed, 2)
        result[name] = stats(observed, a, b)
        result[name]["centered_square"] = stats(squared(observed), squared(a), squared(b))
    return result


def screen(first, second, *, variance=False):
    """Compare one moment across seeds and across each seed's two halves."""
    replica_z = {}
    passed = True
    for name in COLUMNS:
        a, b = first[name], second[name]
        if variance:
            a, b = a["centered_square"], b["centered_square"]
        replica_z[name] = difference(a, b)
        passed &= replica_z[name] <= 5 and all(
            s["ess"] >= 50 and s["split_z"] <= 5 for s in (a, b)
        )
    return replica_z, bool(passed)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _initial_hash(state):
    """Retain the P06 byte order using the arrays bound by preparation."""
    import cupy as cp

    fingerprint = hashlib.sha256()
    local = state.local
    for field in (local.r, local.p, local.m, state.box, local.atomic_number, state.pbc):
        fingerprint.update(cp.asnumpy(field).tobytes())
    return fingerprint.hexdigest()


def observe_nep(model, library, seed, steps, *, reference=None):
    """Use one resident trajectory. Pressure is positive in compression."""
    import cupy as cp
    from ase.build import bulk
    from pydyn import SimulationContext, State, TargetStress
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.dynamics import BarostatConfig, MTTKNPT, MaxwellBoltzmannDistribution, Simulation
    from pydyn.forces import ForceEvaluator, NEPForceModel
    from pydyn.neighbors import SharedNeighborList

    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (3, 3, 3)
    state = State().from_atoms(atoms)
    physical = NEPForceModel(model, library=library, neighbor_backend="pydyn")
    SharedNeighborList.bind({"nep": physical}, skin=.3)
    npt = MTTKNPT(.1, BarostatConfig("xyz", "xy", p_tau=1.),
                  ForceEvaluator.from_model(physical))
    stress = TargetStress.constant({"x": 1., "y": 1., "z": -.5}, unit="GPa")
    context = SimulationContext(target_temp=300., target_stress=stress,
                                constraints=[RemoveCOMMomentum()])
    sim = Simulation(state, context, DT_PS, [MaxwellBoltzmannDistribution()], npt)
    rows = []

    def record(driver):
        stress = cp.asnumpy(npt.get_stress(driver.state, driver.conditions, unit="GPa"))
        rows.append([driver.step_count, driver.conditions.get_temperature(driver.state),
                     stress.trace() / 3, float(driver.state.volume), *stress.diagonal()])

    sim.attach(record, interval=STRIDE)
    # The classical Maxwell initializer draws from CuPy on the current device.
    cp.random.seed(seed)
    report = sim.prepare(backend="device")
    try:
        if report["execution_type"] != "resident":
            raise RuntimeError(f"Resident NPT required, got {report}")
        state_hash = _initial_hash(state)
        # Check the repeated prefix before spending the rest of the long run.
        sim.run(REPEAT_STEPS)
        if reference is not None:
            prefix, initial_hash = reference
            if initial_hash != state_hash:
                raise RuntimeError("Inconsistent initial state for the same seed")
            np.testing.assert_allclose(rows, prefix, atol=1e-10, rtol=0, equal_nan=False)
        if steps > REPEAT_STEPS:
            sim.run(steps - REPEAT_STEPS)
        if sim.step_count != steps:
            raise RuntimeError("Incomplete NPT trajectory")
    finally:
        sim.finalize()
    return np.asarray(rows), state_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sample-steps", type=int, default=SAMPLE_STEPS,
                        help="MD steps after the fixed 20 ps burn-in (default 80000)")
    args = parser.parse_args()
    # Each half-window needs twenty equal batches of at least two samples.
    block = 2 * 20 * STRIDE
    if args.sample_steps < 2 * block or args.sample_steps % block:
        parser.error(f"sample steps must be a multiple of {block} and at least {2 * block}")
    import ase
    import cupy as cp
    import pydyn
    from pydyn.dynamics import _native_device, _native_npt

    root = Path(__file__).resolve().parents[1]
    if Path(pydyn.__file__).resolve().parents[1] != root:
        raise RuntimeError("Imported PyDyn from another checkout")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())["name"].decode(),
        cupy=cp.__version__, numpy=np.__version__, ase=ase.__version__,
        cuda_runtime=cp.cuda.runtime.runtimeGetVersion(), cuda_driver=cp.cuda.runtime.driverGetVersion(),
        model_sha256=digest(args.model), library_sha256=digest(args.library),
        native_device_sha256=digest(_native_device.__file__), native_npt_sha256=digest(_native_npt.__file__),
        backend="resident", state_precision="float64", atoms=216, ensemble="MTTKNPT",
        lattice_A=5.43, thermostat_ps=.1, barostat_ps=1., skin_A=.3, remove_com=True,
        target_K=300., target_GPa=[1., 1., -.5], couple="xy", dt_ps=DT_PS,
        burn_steps=BURN_STEPS, sample_steps=args.sample_steps, stride=STRIDE,
        columns=["step", *COLUMNS], replicas={},
    )
    reference = observe_nep(args.model, args.library, SEEDS[0], REPEAT_STEPS)
    repeat = reference[0]
    np.testing.assert_array_equal(repeat[:, 0], np.arange(STRIDE, REPEAT_STEPS + 1, STRIDE))
    np.save(args.output / "repeat.npy", repeat)
    for seed in SEEDS:
        rows, state_hash = observe_nep(args.model, args.library, seed, BURN_STEPS + args.sample_steps,
                                       reference=reference if seed == SEEDS[0] else None)
        np.save(args.output / f"seed-{seed}.npy", rows)
        if seed == SEEDS[0]:
            report["max_repeat_delta"] = np.abs(repeat - rows[:len(repeat)]).max(axis=0).tolist()
        report["replicas"][seed] = dict(
            initial_sha256=state_hash, statistics=summarize(rows, sample_steps=args.sample_steps)
        )
    if len({r["initial_sha256"] for r in report["replicas"].values()}) != len(SEEDS):
        raise RuntimeError("Identical initial state across distinct seeds")
    first, second = [replica["statistics"] for replica in report["replicas"].values()]
    report["replica_z"], report["mean_screen_passed"] = screen(first, second)
    report["variance_replica_z"], report["variance_screen_passed"] = screen(
        first, second, variance=True
    )
    report["screen_passed"] = (
        max(report["max_repeat_delta"]) <= 1e-10
        and report["mean_screen_passed"] and report["variance_screen_passed"]
    )
    (args.output / "statistics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if not report["screen_passed"]:
        raise SystemExit("Insufficient agreement or sampling. See statistics.json.")


if __name__ == "__main__":
    main()
