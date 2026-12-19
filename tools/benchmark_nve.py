"""Interleaved single-trajectory GPU NVE benchmarks for P05.

Run from a Git checkout with python -m tools.benchmark_nve --help.
Each sample starts a new interpreter. The optional CUDA tracing pass and
synchronized per-step diagnostics are excluded from throughput statistics.
"""
import argparse
from contextlib import closing, nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sqlite3
import statistics
import subprocess
import sys
from time import perf_counter

WORKLOADS = ("quiet", "production", "frequent")


def _core_fields(state):
    """Keep the original NVE fingerprint order independent of checkpoint layout."""
    atoms = state.local
    return (("r", atoms.r), ("p", atoms.p), ("m", atoms.m),
            ("atomic_number", atoms.atomic_number), ("box", state.box), ("pbc", state.pbc))


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def hash_state(state):
    """Hash all core NVE arrays including type, shape, atom order and units."""
    import cupy as cp
    import numpy as np

    result = hashlib.sha256(b"PyDyn-NVE-Angstrom-amu-ps-v1")
    for name, value in _core_fields(state):
        field = np.asarray(cp.asnumpy(value))
        result.update(json.dumps([name, field.dtype.str, field.shape]).encode())
        result.update(field.tobytes())
    return result.hexdigest()


def add_system_arguments(parser):
    parser.add_argument("--potential", choices=("nep", "torchscript", "flash"), required=True)
    parser.add_argument("--model", type=Path, required=True,
                        help="NEP, HotPP TorchScript, or trusted eager HotPP model (Flash)")
    parser.add_argument("--reference-model", type=Path, default=argparse.SUPPRESS,
                        help="Flash only: matching ASE TorchScript export for the FP64 reference")
    parser.add_argument("--radial-table", choices=("off", "inline"), default=argparse.SUPPRESS,
                        help="Flash only: opt into radial interpolation (default: off)")
    parser.add_argument("--library", type=Path, default=os.getenv("PYDYN_NEP_LIBRARY"),
                        help="NEP shared library (or PYDYN_NEP_LIBRARY)")
    parser.add_argument("--structure", type=Path, required=True, help="Fully periodic ASE input, last frame")
    parser.add_argument("--dt", type=float, default=0.0005, help="Time step in ps")
    parser.add_argument("--skin", type=float, default=0.3, help="Verlet skin in Angstrom")
    parser.add_argument("--seed", type=int, default=2026, help="Momentum seed if ASE input has no momenta")
    parser.add_argument("--temperature", type=float, default=300., help="Momentum sampling temperature in K")


def check_flash_arguments(parser, args):
    # Omit the new keys on existing routes so archived collection plans still match.
    if args.potential == "flash":
        if not hasattr(args, "reference_model"):
            parser.error("Flash requires --reference-model with matching ASE TorchScript weights")
        args.radial_table = getattr(args, "radial_table", "off")
    elif hasattr(args, "reference_model") or hasattr(args, "radial_table"):
        parser.error("--reference-model and --radial-table require --potential flash")


def build_system(args):
    """Construct a fresh, uninitialized NVE driver for timing or restart."""
    import cupy as cp
    import numpy as np
    from ase.io import read
    from pydyn import SimulationContext, State
    from pydyn.constants import Constants
    from pydyn.dynamics import Simulation, VelocityVerlet
    from pydyn.forces import ForceEvaluator, NEPForceModel
    from pydyn.neighbors import SharedNeighborList

    if not all(math.isfinite(x) and x > 0 for x in (args.dt, args.temperature, args.skin)):
        raise ValueError("dt, temperature and skin must be positive and finite")
    atoms = read(args.structure)
    if len(atoms) < 2 or not atoms.pbc.all() or np.linalg.det(atoms.cell.array) <= 0:
        raise ValueError("Use a right-handed periodic system with at least two atoms")
    state = State().from_atoms(atoms)
    if not atoms.has("momenta"):
        masses = atoms.get_masses()[:, None]
        rng = np.random.default_rng(args.seed)
        p = rng.normal(size=(len(atoms), 3)) * np.sqrt(masses * Constants.kB * args.temperature / Constants.mv2_to_e)
        p -= masses * (p.sum(axis=0) / masses.sum())
        state.local.p = cp.asarray(p)
    if args.potential == "nep":
        model = NEPForceModel(args.model, library=args.library, neighbor_backend="pydyn")
    elif args.potential == "flash":
        from ._hotpp_flash import build_flash
        model = build_flash(args.model, args.reference_model, args.radial_table)
    else:
        from pydyn.forces.hotpp_force import MiaoForceModel
        model = MiaoForceModel(None, model_file=args.model)
    neighbors = SharedNeighborList.bind({"physical": model}, skin=args.skin)
    ensemble = VelocityVerlet(ForceEvaluator.from_model(model))
    sim = Simulation(state, SimulationContext(constraints=[]), args.dt, [], ensemble)
    return sim, model, neighbors


def schedule(start, steps, interval):
    """Absolute steps strictly after warmup through the last measured step."""
    return list(range(start + interval - start % interval, start + steps + 1, interval))


def interleave(repeats):
    """Rotate which matched case goes first on each round."""
    for repeat in range(repeats):
        offset = repeat % len(WORKLOADS)
        for case in WORKLOADS[offset:] + WORKLOADS[:offset]:
            yield repeat, case


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_system_arguments(parser)
    parser.add_argument("--output", type=Path, required=True, help="New directory for reports, logs and checkpoints")
    parser.add_argument("--steps", type=int, default=200, help="Timed steps per sample")
    parser.add_argument("--warmup", type=int, default=20, help="Untimed steps on the same trajectory")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--observe-every", type=int, default=10, help="Production energy and temperature interval")
    parser.add_argument("--save-every", type=int, default=100, help="NPZ publication interval")
    parser.add_argument("--nsys", action="store_true", help="Also run a separate Nsight Systems CUDA trace per case")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    check_flash_arguments(parser, args)
    if min(args.steps, args.warmup, args.repeats, args.save_every) < 1 or args.observe_every < 2:
        parser.error("use positive lengths and a production observation interval of at least two")
    if len(schedule(args.warmup, args.steps, args.save_every)) < 2:
        parser.error("the timed window must include two or more periodic saves")
    if not schedule(args.warmup, args.steps, args.observe_every):
        parser.error("the timed window must include a production observation")
    if args.potential == "nep" and not args.library:
        parser.error("NEP requires --library or PYDYN_NEP_LIBRARY")
    return args


def provenance(args, sim, model):
    import ase
    import cupy as cp
    import numpy as np
    import pydyn
    from pydyn.forces.checkpoint import model_identity

    root = Path(__file__).resolve().parents[1]
    if Path(pydyn.__file__).resolve().parents[1] != root:
        raise RuntimeError("Benchmark and imported PyDyn come from different checkouts")

    def git(*command):
        return subprocess.check_output(["git", "-C", str(root), *command], text=True).strip()

    device = cp.cuda.Device()
    gpu = cp.cuda.runtime.getDeviceProperties(device.id)
    record = {
        "entry": "pydyn.dynamics.Simulation.run", "ensemble": type(sim.ensemble).__name__,
        "execution": "unprepared", "provider": type(model).__name__,
        "model": model_identity(model), "structure_sha256": sha256(args.structure),
        "initial_state_sha256": hash_state(sim.state), "atoms": sim.state.n_global,
        "cell_A": sim.state.box.get().tolist(), "state_dtype": str(sim.state.local.r.dtype),
        "momentum_seed_if_missing": args.seed, "temperature_K_if_missing": args.temperature,
        "dt_ps": sim.dt, "skin_A": args.skin, "revision": git("rev-parse", "HEAD"),
        "pydyn_tree": git("rev-parse", "HEAD:pydyn"),
        "source_changes": git("status", "--porcelain", "--", "pydyn", "tools/benchmark_nve.py"),
        "tool_sha256": sha256(__file__), "python": platform.python_version(),
        "ase": ase.__version__, "numpy": np.__version__, "cupy": cp.__version__,
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "gpu": gpu["name"].decode(), "device_pci": device.pci_bus_id,
        "device_capacity_bytes": int(gpu["totalGlobalMem"]),
    }
    if args.potential == "nep":
        record.update(native_library_sha256=sha256(model._lib._name),
                      precision="GPUMD mixed precision, FP64 interface")
    else:
        import torch
        lib = Path(torch.__file__).parent / "lib" / "libtorch_cuda.so"
        record.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                      libtorch_cuda_sha256=sha256(lib), precision=str(model.model_dtype),
                      tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                      tf32_cudnn=torch.backends.cudnn.allow_tf32,
                      matmul_precision=torch.get_float32_matmul_precision())
        if args.potential == "flash":
            from ._hotpp_flash import flash_info
            record["flash"] = flash_info(model)
            record["adapter_sha256"] = sha256(Path(__file__).with_name("_hotpp_flash.py"))
        else:
            record["jit_model"] = model.model.original_name
    return record


class Diagnostics:
    """Counters and device fences for a disposable worker, never the throughput runs."""

    def __init__(self, sim, model):
        self.rows = []
        self.model = model
        self.force_requests = self.forwards = self.observer_evaluations = 0
        self.memory = {}
        self.evaluator = sim.ensemble.force_evaluator

    def __enter__(self):
        from pydyn.forces.properties import FORCES
        compute = self.evaluator.compute

        def count_requests(state, context, properties):
            self.force_requests += FORCES in properties
            return compute(state, context, properties=properties)

        self.evaluator.compute = count_requests
        if hasattr(self.model, "run_model"):
            forward = self.model.run_model

            def count_forwards(inputs, properties):
                self.forwards += 1
                return forward(inputs, properties)

            self.model.run_model = count_forwards
        return self

    def __exit__(self, *exc):
        del self.evaluator.compute
        if hasattr(self.model, "run_model"):
            del self.model.run_model

    @property
    def calls(self):
        return getattr(self.model, "evaluation_count", self.forwards)

    def sample_memory(self):
        import cupy as cp
        free, total = cp.cuda.runtime.memGetInfo()
        values = {"device_used_sampled": total - free,
                  "cupy_pool_reserved_sampled": cp.get_default_memory_pool().total_bytes()}
        if hasattr(self.model, "run_model"):
            import torch
            values.update(torch_allocated=torch.cuda.max_memory_allocated(),
                          torch_reserved=torch.cuda.max_memory_reserved())
        for key, value in values.items():
            self.memory[key] = max(self.memory.get(key, 0), value)

    def step(self, sim, neighbors):
        import cupy as cp
        builds = neighbors.rebuild_count
        runtime = getattr(self.model, "runtime", None)
        captures = runtime.captures if runtime is not None else 0
        start = perf_counter()
        sim.run(1)
        submitted = perf_counter()
        cp.cuda.runtime.deviceSynchronize()
        end = perf_counter()
        self.rows.append({"step": sim.step_count, "seconds": end - start,
                          "end_fence_s": end - submitted, "rebuilds": neighbors.rebuild_count - builds})
        if runtime is not None:
            self.rows[-1].update(captures=runtime.captures - captures, capacity=runtime.capacity)
        self.sample_memory()

    def report(self, warmup_calls, warmup_requests, output):
        for row in self.rows:
            row["observed"] = row["step"] in output["observations"]
            row["published"] = row["step"] in output["publications"]
        # For a moving no-output trajectory, a cold start should cost one
        # additional model call. Geometry reuse can lower that count.
        cold = None
        if not output["observations"]:
            total = self.rows[-1]["step"]
            cold = {"steps": total, "force_requests": self.force_requests,
                    "model_calls": self.calls, "matches_moving_verlet":
                    self.force_requests == 2 * total and self.calls == total + 1}
        return {"force_requests": self.force_requests - warmup_requests,
                "cold_no_output": cold,
                "propagation_calls": self.calls - warmup_calls - self.observer_evaluations,
                "observer_calls": self.observer_evaluations, "warmup_calls": warmup_calls,
                "warmup_force_requests": warmup_requests, "peak_bytes": self.memory,
                "end_fence_s": sum(r["end_fence_s"] for r in self.rows), "steps": self.rows,
                **step_costs(self.rows)}


def step_costs(rows):
    """A step with both events belongs to both diagnostic groups, never to ordinary steps."""
    groups = {
        "ordinary_s": describe([r["seconds"] for r in rows if not r["rebuilds"] and not r.get("captures")]),
        "rebuild_s": describe([r["seconds"] for r in rows if r["rebuilds"]]),
    }
    if rows and "captures" in rows[0]:
        groups["recapture_s"] = describe([r["seconds"] for r in rows if r["captures"]])
    return groups


def describe(values):
    if not values:
        return {"n": 0}
    return {"n": len(values), "median": statistics.median(values), "min": min(values),
            "max": max(values), "population_sd": statistics.pstdev(values)}


def validate_files(directory, observed, saved):
    """Read actual files outside the timer. No inferred success from cadence."""
    from pydyn.checkpoint import read_checkpoint_frame

    table = directory / "observables.tsv"
    steps = []
    if table.exists():
        with table.open() as rows:
            next(rows)
            for row in rows:
                step, energy, temperature = row.split()
                if not all(math.isfinite(float(v)) for v in (energy, temperature)):
                    raise ValueError("Nonfinite observation")
                steps.append(int(step))
    paths = list(directory.glob("*.npz"))
    published = sorted(read_checkpoint_frame(path).step for path in paths)
    if steps != observed or published != saved:
        raise ValueError(f"Unexpected output steps {steps} or checkpoint steps {published}")
    return {"observations": steps, "publications": published,
            "log_bytes": table.stat().st_size if table.exists() else 0,
            "npz_bytes": sum(path.stat().st_size for path in paths)}


def measure(args, sim, neighbors, case, diagnostics, trace):
    """Retain both publications at distinct paths without reading inside the timer."""
    import cupy as cp
    from pydyn.forces.properties import POTENTIAL_ENERGY

    start, stop = sim.step_count, sim.step_count + args.steps
    interval = args.observe_every if case == "production" else 1
    observed = schedule(start, args.steps, interval) if case != "quiet" else []
    boundaries = schedule(start, args.steps, args.save_every)
    saved = boundaries if case != "quiet" else []
    evaluator = sim.ensemble.force_evaluator

    def observe(driver):
        calls = diagnostics.calls if diagnostics else 0
        result = evaluator.compute(driver.state, driver.conditions, [POTENTIAL_ENERGY])
        energy = float(result[POTENTIAL_ENERGY] + driver.state.kinetic_energy)
        temperature = float(driver.conditions.get_temperature(driver.state))
        if diagnostics:
            diagnostics.observer_evaluations += diagnostics.calls - calls
        log.write(f"{driver.step_count}\t{energy:.17g}\t{temperature:.17g}\n")
        log.flush()

    builds = neighbors.rebuild_count
    if trace:
        cp.cuda.profiler.start()
    try:
        begin = perf_counter()
        with ((args.output / "observables.tsv").open("x") if observed else nullcontext()) as log:
            if observed:
                log.write("step\tenergy_eV\ttemperature_K\n")
                sim.attach(observe, interval=interval)
            # Use identical run boundaries in the quiet control. The interval
            # remains fixed, only the filename changes between publications.
            for step in boundaries:
                if saved:
                    sim.checkpoint_every(args.save_every, args.output / f"step-{step}.npz")
                advance(sim, neighbors, diagnostics, step - sim.step_count)
            if stop > sim.step_count:
                advance(sim, neighbors, diagnostics, stop - sim.step_count)
            sim.finalize()
        cp.cuda.runtime.deviceSynchronize()
        elapsed = perf_counter() - begin
    finally:
        if trace:
            cp.cuda.profiler.stop()
    if sim.step_count != stop:
        raise RuntimeError(f"Expected step {stop}, got {sim.step_count}")
    output = validate_files(args.output, observed, saved)
    # Logical device arrays serialized by core_payload. This excludes metadata,
    # incidental transfers and the cost of any intermediate copies.
    output["checkpoint_core_d2h_payload_bytes"] = len(saved) * sum(
        field.nbytes for _, field in _core_fields(sim.state) if isinstance(field, cp.ndarray))
    return {"output": output, "seconds": elapsed, "ms_per_step": 1000 * elapsed / args.steps,
            "ns_per_day": 86.4 * args.dt * args.steps / elapsed,
            "rebuilds": neighbors.rebuild_count - builds, "final_state_sha256": hash_state(sim.state)}


def advance(sim, neighbors, diagnostics, steps):
    if diagnostics is None:
        sim.run(steps)
    else:
        for _ in range(steps):
            diagnostics.step(sim, neighbors)


def worker(args):
    mode, case = args.worker
    args.output.mkdir()
    start = perf_counter()
    import cupy as cp
    sim, model, neighbors = build_system(args)
    sim.initialize()
    cp.cuda.runtime.deviceSynchronize()
    startup = perf_counter() - start
    result = {"case": case, "mode": mode, "startup_s": startup, "route": provenance(args, sim, model)}
    with (Diagnostics(sim, model) if mode == "diagnostic" else nullcontext()) as diagnostics:
        cp.cuda.runtime.deviceSynchronize()
        before = perf_counter()
        sim.run(args.warmup)
        cp.cuda.runtime.deviceSynchronize()
        result["warmup_s"] = perf_counter() - before
        if args.potential == "flash":
            from ._hotpp_flash import flash_counters
            result["flash_after_warmup"] = flash_counters(model)
        if diagnostics:
            warmup_calls, warmup_requests = diagnostics.calls, diagnostics.force_requests
            diagnostics.sample_memory()
        result.update(measure(args, sim, neighbors, case, diagnostics, mode == "trace"))
        if args.potential == "flash":
            result["flash_after_run"] = flash_counters(model)
        if diagnostics:
            result["diagnostic"] = diagnostics.report(warmup_calls, warmup_requests, result["output"])
            if args.potential == "flash":
                result["diagnostic"].update(
                    flash_after_warmup=result["flash_after_warmup"],
                    flash_after_run=result["flash_after_run"],
                )
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def cuda_trace(path):
    """Summarize observable memcpy activities and CPU time in synchronization APIs."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        transfers = {}
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            for direction, count, size in db.execute("""
                    SELECT kind.label, COUNT(*), SUM(copy.bytes)
                    FROM CUPTI_ACTIVITY_KIND_MEMCPY copy
                    JOIN ENUM_CUDA_MEMCPY_OPER kind ON kind.id = copy.copyKind
                    GROUP BY kind.label"""):
                transfers[direction] = {"calls": count, "bytes": size}
        sync = {}
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            for name, count, ns in db.execute("""
                    SELECT s.value, COUNT(*), SUM(r.end-r.start)
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                    JOIN StringIds s ON s.id = r.nameId
                    WHERE s.value LIKE '%Synchronize%'
                    GROUP BY s.value"""):
                sync[name] = {"calls": count, "cpu_seconds": ns * 1e-9}
        warnings = []
        if "DIAGNOSTIC_EVENT" in tables:
            warnings = [r[0] for r in db.execute("SELECT DISTINCT text FROM DIAGNOSTIC_EVENT WHERE severity>=2")]
    return {"memcpy": transfers or None, "synchronization_apis": sync or None, "warnings": warnings}


def launch(argv, root, mode, case, tag):
    directory = root / tag
    command = [sys.executable, "-m", "tools.benchmark_nve", *argv,
               "--output", str(directory), "--worker", mode, case]
    if mode == "trace":
        command = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                   "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                   "--export=sqlite", "--output", str(directory), *command]
    print(f"Running {tag}", flush=True)
    log = root / f"{tag}.log"
    with log.open("w") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Worker {tag} exited with {result.returncode}. See {log}")
    return json.loads((directory / "result.json").read_text())


def timing_summary(samples):
    return {case: {name: describe([row[name] for row in samples if row["case"] == case])
                   for name in ("startup_s", "warmup_s", "ms_per_step", "ns_per_day", "rebuilds")}
            for case in WORKLOADS}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.worker:
        worker(args)
        return

    root = args.output
    root.mkdir(parents=True)
    report = {
        "protocol": {name: getattr(args, name) for name in
                     ("warmup", "steps", "repeats", "observe_every", "save_every")},
        "scope": {
            "timings": "Independent processes, startup through initialization, warmup, then full steps "
                       "including scheduled output, publication, close and final device fence",
            "diagnostics": "Separate run(1) per step with a device fence. Counts exclude warmup "
                           "except warmup_* and cold_no_output",
            "peak_bytes": "Device use and CuPy pool sampled after warmup and at step ends. "
                          "Torch allocator high water marks cover worker lifetime. Do not add.",
            "checkpoint_core_d2h_payload_bytes": "Logical GPU array payload, excludes metadata and copies",
            "cuda_traces": "Optional profiler-visible copies and CPU durations of runtime Synchronize "
                           "APIs in the measured window. Review warnings. Null means unavailable.",
        },
        "samples": [], "diagnostics": {}, "cuda_traces": {},
    }

    def collect(mode, case, tag):
        result = launch(argv, root, mode, case, tag)
        route = result.pop("route")
        if route != report.setdefault("route", route):
            raise RuntimeError(f"Unmatched workload in {tag}. Check model, source, hardware and state")
        return result

    def save():
        (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    for repeat, case in interleave(args.repeats):
        sample = collect("timing", case, f"{repeat:02d}-{case}")
        report["samples"].append({"repeat": repeat, **sample})
    report["timings"] = timing_summary(report["samples"])
    save()
    for case in WORKLOADS:
        diagnostic = collect("diagnostic", case, f"diagnostic-{case}")["diagnostic"]
        diagnostic.pop("steps")  # Kept in the worker result.
        report["diagnostics"][case] = diagnostic
        save()
    if args.nsys:
        report["nsys"] = subprocess.check_output(["nsys", "--version"], text=True).strip()
        for case in WORKLOADS:
            collect("trace", case, f"trace-{case}")
            report["cuda_traces"][case] = cuda_trace(root / f"trace-{case}.sqlite")
            save()
    print(root / "summary.json")


if __name__ == "__main__":
    main()
