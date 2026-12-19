"""Calibrate NVE science and disk restart independently of throughput timing.

Run with python -m tools.validate_large_cell from a checkout. Output must be a
new directory. --collect-only records GPU data. --analyze-only reads it and
does independent CPU checks with PyNEP (NEP) or double TorchScript (HotPP).
Use the same arguments for both phases. Omitting --limits yields measurements,
never a numerical pass. Only use trusted models and locally produced evidence.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from ._large_cell_reference import CPUReference, image_digest, verlet
from .benchmark_nve import add_system_arguments, build_system, check_flash_arguments, hash_state, sha256


SHORT = ("control", "repeat", "prefix", "resume")
REFINEMENT = {"dt": 1, "half": 2, "quarter": 4}


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _time(dt, count):
    # Match repeated binary64 clock increments even on Python 3.12+.
    t = 0.
    for _ in range(count):
        t += dt
    return t


def window(args):
    """Compare one-step windows at startup, resume, next event and endpoint."""
    next_event = (args.save_at // args.observe_every + 1) * args.observe_every
    if not 0 < args.save_at < next_event < args.steps:
        raise ValueError("Need a save, a later observation, then at least one more step")
    return sorted({1, args.save_at + 1, next_event, args.steps})


def _energy(sim):
    values = sim.ensemble.force_evaluator.compute(sim.state, sim.conditions, ["potential_energy"])
    return float(values["potential_energy"] + sim.state.kinetic_energy)


def _frame(sim, model):
    import cupy as cp

    values = sim.ensemble.force_evaluator.compute(
        sim.state, sim.conditions, ["potential_energy", "forces", "virial"])
    view = model.neighbor_list
    i, j, _ = view.find_neighbor(sim.state)
    return dict(
        r=cp.asnumpy(sim.state.local.r), p=cp.asnumpy(sim.state.local.p), box=cp.asnumpy(sim.state.box),
        m=cp.asnumpy(sim.state.local.m), z=cp.asnumpy(sim.state.local.atomic_number),
        energy=float(values["potential_energy"]), forces=cp.asnumpy(values["forces"]),
        virial=cp.asnumpy(values["virial"]), cutoff=view.cutoff, edges=len(i),
        images=image_digest(cp.asnumpy(i), cp.asnumpy(j), cp.asnumpy(view.last_image_shifts)),
    )


def _short(args, sim, model):
    """Observe real kicks without substituting operators or tracing timed runs."""
    import cupy as cp
    from pydyn.dynamics.ensembles.base import MomentumOp, PositionOp
    from pydyn.observers import TableLogger

    out, role = args.output, args.worker
    split = role in ("prefix", "resume")
    first = args.save_at if role == "resume" else 0
    last = args.save_at if role == "prefix" else args.steps
    path = out / "restart.npz"
    log = out / ("split.tsv" if split else f"{role}.tsv")
    sim.observers.append(TableLogger(log, {"energy_eV": _energy},
                                     interval=args.observe_every, include_time=False))
    if role == "resume":
        sim.restore_checkpoint(path)
    else:
        sim.initialize()
    if role == "prefix":
        sim.checkpoint_every(args.save_at, path)

    sampled = {step - offset for step in window(args) for offset in (0, 1)} | {args.save_at}
    events, operators = [], []
    calls = {"propagation": 0, "diagnostics": 0}
    half = None
    inside_kick = False
    run_model = getattr(type(model), "run_model", None)

    def trace(frame, event, value):
        nonlocal half, inside_kick
        if frame.f_code is MomentumOp.apply.__code__:
            if event == "call":
                inside_kick = True
                operators.append("kick")
            elif event == "return":
                inside_kick = False
                if len(operators) == 1 and sim.step_count + 1 in sampled:
                    half = cp.asnumpy(sim.state.local.p)
        elif frame.f_code is PositionOp.apply.__code__ and event == "call":
            operators.append("drift")
        elif run_model and frame.f_code is run_model.__code__ and event == "call":
            calls["propagation" if inside_kick else "diagnostics"] += 1

    def save_snapshot(s):
        before = getattr(model, "evaluation_count", 0)
        snapshot = _frame(s, model)
        calls["diagnostics"] += getattr(model, "evaluation_count", 0) - before
        if s.step_count > first:
            snapshot["half"] = half
        np.savez(out / f"{role}-{s.step_count}.npz", **snapshot)

    def record(s):
        if operators != ["kick", "drift", "kick"]:
            raise RuntimeError(f"Unexpected step {s.step_count} operations {operators}")
        operators.clear()
        events.append((s.step_count, s.time))
        if s.step_count in sampled:
            save_snapshot(s)

    if sim.step_count != first or sim.time != _time(args.dt, first):
        raise RuntimeError("Wrong initial clock")
    sim.attach(record)
    # Let Flash compile and capture this segment's first force outside the
    # Python operator profiler. save_snapshot still counts this evaluation.
    if args.potential == "flash":
        save_snapshot(sim)
    previous = sys.getprofile()
    sys.setprofile(trace)
    try:
        if args.potential != "flash":
            save_snapshot(sim)
        sim.run(last - first)
    finally:
        sys.setprofile(previous)
    sim.finalize()
    if hasattr(model, "evaluation_count"):
        calls["propagation"] = model.evaluation_count - calls["diagnostics"]
    if len(events) != last - first:
        raise RuntimeError("Wrong number of completed steps")
    t = _time(args.dt, first)
    for k, (step, time) in enumerate(events, first + 1):
        t += args.dt
        if step != k or time != t:
            raise RuntimeError(f"Unexpected clock at step {k}")
    return {"clocks": events, "kicks": 2 * len(events), "model_calls": calls}


def _refine(args, sim):
    import cupy as cp

    # Match physical duration and sample times when halving the time step.
    scale = REFINEMENT[args.worker]
    sim.initialize()
    if scale == 4:
        sim.run(scale * args.steps)
        result = {}
    else:
        samples = [[0., _energy(sim) / sim.state.n_global]]

        def sample(s):
            samples.append([s.time, _energy(s) / s.state.n_global])

        sim.attach(sample, interval=scale * args.drift_every)
        sim.run(scale * args.steps)
        result = {"time_ps_energy_eV_atom": samples}
    np.savez(args.output / f"{args.worker}.npz",
             r=cp.asnumpy(sim.state.local.r), p=cp.asnumpy(sim.state.local.p))
    if scale != 4:
        sim.run(scale * (args.drift_steps - args.steps))
    sim.finalize()
    return result


def _worker(args):
    args.dt /= REFINEMENT.get(args.worker, 1)
    sim, model, _ = build_system(args)
    state_id = hash_state(sim.state)
    result = _short(args, sim, model) if args.worker in SHORT else _refine(args, sim)
    result.update(state_sha256=state_id, provider=type(model).__name__)
    if args.potential == "flash":
        from ._hotpp_flash import flash_counters, flash_info
        result.update(flash=flash_info(model), graph=flash_counters(model))
    _json(args.output / f"{args.worker}.json", result)


def _load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def _diff(actual, reference):
    """Maximum component errors. Normalize extensive energies and virials."""
    n = len(actual["r"])
    result = {}
    for name, expected in reference.items():
        if name in ("images", "z", "m", "cutoff", "edges"):
            if not np.array_equal(actual[name], expected):
                raise ValueError(f"{name} mismatch")
            continue
        value = actual[name]
        if np.shape(value) != np.shape(expected):
            raise ValueError(f"{name} shape mismatch")
        scale = n if name in ("energy", "virial") else 1
        result[name] = float(np.max(np.abs(value - expected))) / scale
        if name in ("p", "half"):
            delta = np.abs(value - expected) / actual["m"][:, None]
            result[name + "_velocity"] = float(np.max(delta))
        if not math.isfinite(result[name]):
            raise ValueError(f"Nonfinite error in {name}")
    return result


def _check_logs(out, args):
    def rows(stem):
        header, *lines = (out / f"{stem}.tsv").read_text().splitlines()
        if header != "Step\tenergy_eV":
            raise ValueError(f"Missing log header in {stem}")
        return [line.split("\t") for line in lines]

    expected = list(range(args.observe_every, args.steps + 1, args.observe_every))
    prefix = rows("split")
    if len(prefix) != args.save_at // args.observe_every:
        raise ValueError("Unexpected output at saved boundary")
    schedules = {"control": rows("control"), "repeat": rows("repeat"),
                 "restart": prefix + rows("split.part001")}
    for name, data in schedules.items():
        if [int(k) for k, _ in data] != expected or not all(math.isfinite(float(e)) for _, e in data):
            raise ValueError(f"Wrong {name} output cadence or nonfinite energy")
    return expected


def _compare(args):
    """Measure repeat and restart differences at matching physical steps."""
    out = args.output
    if args.potential == "flash":
        oracle = CPUReference("torchscript", args.reference_model)
    else:
        oracle = CPUReference(args.potential, args.model)
    results = {"repeat": {}, "restart": {}, "oracle": {}}
    samples = window(args)
    frames, split, static, resumed = {}, {}, {}, {}
    for k in sorted({step - offset for step in samples for offset in (0, 1)} | {args.save_at}):
        control = frames[k] = _load(out / f"control-{k}.npz")
        results["repeat"][k] = _diff(_load(out / f"repeat-{k}.npz"), control)
        segment = "prefix" if k <= args.save_at else "resume"
        part = _load(out / f"{segment}-{k}.npz")
        results["restart"][k] = _diff(part, control)
        if k == args.save_at:
            # The reader has state at the boundary but did not execute that kick.
            restored = _load(out / f"resume-{k}.npz")
            for name in ("r", "p", "m", "z", "box"):
                if not np.array_equal(part[name], restored[name]):
                    raise ValueError(f"Checkpoint round trip changed {name}")
            saved = {name: x for name, x in control.items() if name != "half"}
            results["restart"]["restored"] = _diff(restored, saved)
            part = restored
        reference = static[k] = oracle.evaluate(control, control["r"])
        results["oracle"][k] = _diff(control, {**reference, "box": frames[0]["box"]})
        if k >= args.save_at:
            split[k] = part
            if not np.array_equal(part["r"], control["r"]):
                reference = oracle.evaluate(part, part["r"])
            resumed[k] = reference
            results["oracle"][f"resume-{k}"] = _diff(part, {**reference, "box": frames[0]["box"]})

    def predict(initial, force):
        return verlet(initial["r"], initial["p"], initial["m"], args.dt, force,
                      lambda r: oracle.evaluate(initial, r)["forces"])

    for step in samples:
        initial = frames[step - 1]
        prediction = predict(initial, static[step - 1]["forces"])
        results["oracle"][step].update(_diff(frames[step], prediction))
        if step > args.save_at:
            start = split[step - 1]
            if not all(np.array_equal(start[q], initial[q]) for q in ("r", "p")):
                prediction = predict(start, resumed[step - 1]["forces"])
            results["oracle"][f"resume-{step}"].update(_diff(split[step], prediction))
    return {"reference": oracle.kind, "directed_edges": {k: int(f["edges"]) for k, f in frames.items()},
            "errors": results}


def _drift(samples):
    time, energy = np.asarray(samples).T
    return {"slope_eV_atom_ps": float(np.polyfit(time, energy, 1)[0]),
            "max_deviation_eV_atom": float(np.max(np.abs(energy - energy[0])))}


def _order(coarse, fine, finest):
    first = float(np.sqrt(np.mean((coarse - fine) ** 2)))
    second = float(np.sqrt(np.mean((fine - finest) ** 2)))
    return {"rms_dt_vs_half": first, "rms_half_vs_quarter": second,
            "observed_order": math.log2(first / second) if first and second else None}


def _flash_route(phases, plan):
    """Check the actual compiled route used by all seven fresh processes."""
    expected = {key: plan[key] for key in
                ("model_sha256", "reference_sha256", "hotpp_revision", "radial_table")}
    expected.update(backend="flash", compensated=False)
    route = phases["control"]["flash"]
    if not route["fused_layers"] or any(route[k] != v for k, v in expected.items()):
        raise ValueError("Flash configuration or artifact differs from the collection plan")
    for role, phase in phases.items():
        if phase["flash"] != route or phase["graph"]["captures"] < 1:
            raise ValueError(f"Unmatched Flash route or missing capture in {role}")
    return {"flash": route, "graphs": {k: phase["graph"] for k, phase in phases.items()}}


def _analyze(args, plan):
    out = args.output
    phases = {name: json.loads((out / f"{name}.json").read_text()) for name in (*SHORT, *REFINEMENT)}
    for key in ("state_sha256", "provider"):
        if len({phase[key] for phase in phases.values()}) != 1:
            raise ValueError(f"Inconsistent {key} across fresh processes")
    calls = {name: phases[name]["model_calls"] for name in SHORT}
    # A full initial energy/force/virial read warms each segment. Each
    # subsequent step evaluates only the new endpoint inside the kicks.
    if any(calls[k]["propagation"] != len(phases[k]["clocks"]) for k in SHORT):
        raise ValueError("Unexpected number of propagation calls")
    if (calls["repeat"] != calls["control"]
            or calls["prefix"]["diagnostics"] + calls["resume"]["diagnostics"]
            != calls["control"]["diagnostics"] + 1):
        raise ValueError("Unexpected model calls across repeat and restart")
    report = {"state_sha256": phases["control"]["state_sha256"],
              "provider": phases["control"]["provider"],
              "short": {name: phases[name] for name in SHORT},
              "output_steps": _check_logs(out, args)}
    if args.potential == "flash":
        report.update(_flash_route(phases, plan))
    report.update(_compare(args))
    report["drift"] = {}
    for name in ("dt", "half"):
        samples = phases[name]["time_ps_energy_eV_atom"]
        expected = np.arange(0, args.drift_steps + 1, args.drift_every) * args.dt
        np.testing.assert_allclose(np.asarray(samples)[:, 0], expected, rtol=1e-10, atol=0)
        report["drift"][name] = _drift(samples)
    states = [_load(out / f"{name}.npz") for name in REFINEMENT]
    report["convergence"] = {q: _order(*(s[q] for s in states)) for q in ("r", "p")}
    return report


def _limits(path):
    """Require a complete, finite set of bounds before collecting evidence."""
    limits = json.loads(path.read_text())
    if not isinstance(limits, dict):
        raise ValueError("Expected a limits object")
    required = {
        "same_route": {"energy", "forces", "virial", "r", "box", "p_velocity", "half_velocity"},
        "oracle": {"energy", "forces", "virial", "r", "box", "p", "half"},
        "drift": {"slope_eV_atom_ps", "max_deviation_eV_atom"},
    }

    def finite(value):
        return type(value) in (float, int) and math.isfinite(value)

    for key, fields in required.items():
        bounds = limits.get(key)
        if (not isinstance(bounds, dict) or bounds.keys() != fields
                or any(not finite(x) or x < 0 for x in bounds.values())):
            raise ValueError(f"Invalid bounds for {key}")
    order = limits.get("order")
    if (not isinstance(order, list) or len(order) != 2
            or not all(map(finite, order)) or order[0] > order[1]):
        raise ValueError("Expected an increasing order interval")
    return limits


def _issues(report, limits):
    """List every departure from independently supplied calibration ceilings."""
    violations = []
    for group, steps in report["errors"].items():
        bounds = limits["oracle" if group == "oracle" else "same_route"]
        for step, errors in steps.items():
            for name, value in errors.items():
                # Use component errors for kicks and mass-scaled velocity
                # differences when comparing repeated trajectories.
                if (group == "oracle" and name.endswith("_velocity")
                        or group != "oracle" and name in ("p", "half")):
                    continue
                if value > bounds[name]:
                    violations.append(f"{group} step {step} {name}")
    for name, stats in report["drift"].items():
        for key, value in stats.items():
            if abs(value) > limits["drift"][key]:
                violations.append(f"{name} {key}")
    lo, hi = limits["order"]
    for key, stats in report["convergence"].items():
        value = stats["observed_order"]
        if value is None or not lo <= value <= hi:
            violations.append(f"{key} convergence unresolved")
    return violations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_system_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--save-at", type=int, default=8)
    parser.add_argument("--observe-every", type=int, default=5)
    parser.add_argument("--drift-steps", type=int, default=1000)
    parser.add_argument("--drift-every", type=int, default=10)
    parser.add_argument("--limits", type=Path, help="Predeclared numerical ceilings (JSON)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--collect-only", action="store_true")
    modes.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--worker", choices=(*SHORT, *REFINEMENT), help=argparse.SUPPRESS)
    args = parser.parse_args()
    check_flash_arguments(parser, args)
    if args.observe_every <= 0 or args.drift_every <= 0 or args.drift_steps % args.drift_every:
        parser.error("Require positive intervals and drift-steps divisible by drift-every")
    if args.drift_steps < max(args.steps, 2 * args.drift_every):
        parser.error("Drift window must span the short window and two sampling intervals")
    if args.worker:
        _worker(args)
        return
    out = args.output
    plan = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            if k not in ("analyze_only", "collect_only", "worker", "limits", "output")}
    plan.update(model_sha256=sha256(args.model), structure_sha256=sha256(args.structure),
                windows=window(args),
                limits=_limits(args.limits) if args.limits else None)
    if args.potential == "flash":
        from ._hotpp_flash import FLASH_REVISION
        plan.update(reference_sha256=sha256(args.reference_model), hotpp_revision=FLASH_REVISION)
    if not args.analyze_only:
        out.mkdir(parents=True)
        _json(out / "plan.json", plan)
        for role in (*SHORT, *REFINEMENT):
            print("Running", role, flush=True)
            subprocess.run([sys.executable, "-m", "tools.validate_large_cell",
                            *sys.argv[1:], "--worker", role], check=True)
    elif json.loads((out / "plan.json").read_text()) != plan:
        parser.error("Collection plan and analysis parameters or inputs differ")
    if not args.collect_only:
        report = _analyze(args, plan)
        issues = _issues(report, plan["limits"]) if args.limits else None
        report["limit_violations"] = issues
        _json(out / "report.json", report)
        if issues:
            raise SystemExit("Outside declared limits: " + ", ".join(issues))
        print("Recorded", out / "report.json")


if __name__ == "__main__":
    main()
