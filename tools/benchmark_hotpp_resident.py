"""Measure complete HotPP NPT steps, then diagnose individual resident stages."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(args):
    import cupy as cp
    import torch
    from ase.io import read
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.context import SimulationContext, TargetStress
    from pydyn.dynamics import BarostatConfig, MTTKNPT, MaxwellBoltzmannDistribution, Simulation
    from pydyn.forces import ForceEvaluator, OptimizedMiaoForceModel
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.neighbors import SharedNeighborList
    from pydyn.state import State

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    cp.random.seed(args.seed)
    state = State().from_atoms(read(args.structure))
    model = OptimizedMiaoForceModel(
        None, model_file=args.model, backend=args.backend, compensated=args.compensated,
        radial_table="inline" if args.inline_radial else False,
        runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL),
        resident_edge_capacity=args.edge_capacity, native_bridge=not args.no_bridge,
        native_displacement=not args.no_displacement,
    )
    SharedNeighborList.bind({"physical": model}, skin=args.skin)
    context = SimulationContext(
        target_temp=args.temperature, constraints=[RemoveCOMMomentum()],
        target_stress=TargetStress.constant(dict.fromkeys("xyz", args.pressure_gpa), unit="GPa"),
    )
    ensemble = MTTKNPT(.1, BarostatConfig.iso(1.), ForceEvaluator.from_model(model))
    return Simulation(state, context, args.dt_fs / 1000.,
                      [MaxwellBoltzmannDistribution(args.temperature)], ensemble)


def counters(plan):
    p = plan.program
    return dict(replays=p.hotpp_replays, calls=p.force_calls, rebuilds=plan.neighbors.rebuild_count,
                conditional_steps=getattr(p, "conditional_steps", 0),
                edge_reads=p.hotpp_count_readbacks, cell_hits=p.hotpp_cell_hits,
                cell_refreshes=p.hotpp_cell_refreshes, motion_packets=getattr(p, "hotpp_motion_packets", 0),
                affine_hits=getattr(p, "hotpp_affine_hits", 0))


def measure(sim, plan, steps):
    import cupy as cp
    import torch

    before = counters(plan)
    start = sim.step_count
    torch.cuda.synchronize()
    t = perf_counter()
    sim.run(steps)
    torch.cuda.synchronize()
    ms = (perf_counter() - t) * 1000 / steps
    counts = {key: value - before[key] for key, value in counters(plan).items()}
    if not (start + steps == sim.step_count == plan.program.committed_step
            and counts["replays"] == counts["calls"] == steps):
        raise RuntimeError(f"Unexpected force or step counts: {counts}")
    if not bool(cp.isfinite(sim.state.r).all() & cp.isfinite(sim.state.p).all()
                & (cp.linalg.det(sim.state.box) > 0)):
        raise RuntimeError("Invalid final state")
    return dict(ms_per_step=ms, start=start, steps=steps, **counts)


def profile_synchronization(sim, plan, steps):
    """Count runtime calls on a separate uninterrupted, fully warmed chunk."""
    from collections import Counter
    from tempfile import TemporaryDirectory

    import torch
    from torch.profiler import ProfilerActivity, profile

    before = counters(plan)
    start = sim.step_count
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        sim.run(steps)
    counts = {k: v - before[k] for k, v in counters(plan).items()}
    if not (start + steps == sim.step_count == plan.program.committed_step
            and counts["replays"] == counts["calls"] == steps):
        raise RuntimeError(f"Unexpected profiling step counts: {counts}")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "runtime.json"
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    api = Counter(e["name"] for e in events if e.get("cat") == "cuda_runtime")
    copies = Counter(e["name"] for e in events if e.get("cat") == "gpu_memcpy")
    if not api["cudaGraphLaunch"]:
        raise RuntimeError("No CUDA graph launches in the trace. Check CUDA profiler access.")
    return dict(start=start, steps=steps, **counts, cuda_runtime=api, gpu_memcpy=copies)


def interface_windows(reference, reference_plan, args):
    """Replay owned physical packets in a separate simulation, outside model inference.

    This benchmark is single-process and single-threaded. Only the benchmark
    preparation substitutes the graph. Never install a replay in a user's MD.
    """
    from types import SimpleNamespace
    from unittest.mock import patch

    import cupy as cp
    import torch
    from pydyn.dynamics import _hotpp_resident

    steps = args.interface_steps
    real = reference_plan.hotpp
    keys = ("hp_energy", "hp_forces", "hp_virial")
    input_keys = ("hp_i", "hp_j", "hp_coordinate", "hp_offset")
    packets = {k: real.tensors[k].new_empty((steps + 1, *real.tensors[k].shape)) for k in keys}
    reference_plan.refresh_at_current_step()
    for frame in range(steps + 1):
        if frame:
            reference.run(1)
        for k in keys:
            packets[k][frame].copy_(real.tensors[k])
    torch.cuda.synchronize()

    class PacketGraph:
        def __init__(self, provider, dummy):
            self.label = "Recorded HotPP outputs (interface benchmark)"
            self.geometry64 = real.geometry64
            self.capacity = real.capacity
            self.tensors = {k: torch.empty_like(real.tensors[k]) for k in (*input_keys, *keys)}
            self.index = torch.zeros(1, dtype=torch.int64, device=packets[keys[0]].device)

            def load():
                for key in keys:
                    torch.index_select(packets[key], 0, self.index, out=self.tensors[key].unsqueeze(0))
                self.index.add_(1)

            load()
            self.index.zero_()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                load()
            self.replay = SimpleNamespace(graph=graph)
            self.handle = graph.raw_cuda_graph_exec()

        def validate(self):
            if self.handle != self.replay.graph.raw_cuda_graph_exec():
                raise RuntimeError("Packet replay graph changed")

    sim = build(args)
    try:
        with patch.object(_hotpp_resident, "HotPPGraph", PacketGraph):
            report = sim.prepare(backend="device")
        if report["execution_type"] != "resident" or not report["hotpp_native_bridge"]:
            raise RuntimeError(f"Missing native HotPP input bridge: {report}")
        plan = sim._execution_plan.resident_execution
        route = plan.hotpp
        arrays = [sim.state.r, sim.state.p, sim.state.box]
        for _, ext in sim.state.iter_extensions():
            arrays.extend(a for a in vars(ext).values() if isinstance(a, cp.ndarray))
        saved = [a.copy() for a in arrays]

        def verify():
            if route.index.item() != steps + 1:
                raise RuntimeError("Unexpected recorded packet count")
            for k in ("r", "p", "box"):
                cp.testing.assert_allclose(getattr(sim.state, k), getattr(reference.state, k),
                                           rtol=0, atol=1.e-10)
            for k in input_keys:
                if not torch.equal(real.tensors[k], route.tensors[k]):
                    raise RuntimeError(f"Different final graph input: {k}")

        windows = []
        for window in range(args.windows + 1):
            if window:
                for a, start in zip(arrays, saved):
                    cp.copyto(a, start)
                route.index.zero_()
            plan.refresh_at_current_step()
            if route.index.item() != 1:
                raise RuntimeError("The initial packet was not consumed exactly once")
            row = measure(sim, plan, steps)
            verify()
            if window:
                windows.append(row)
        return dict(mode="recorded_outputs", steps=steps, windows=windows,
                    median_ms=median(w["ms_per_step"] for w in windows),
                    conditional_graphs=report.get("conditional_graphs", False),
                    blas_workspace_bytes=report.get("blas_workspace_bytes", 0),
                    includes="integration, neighbor service, input packing, packet copy and publication")
    finally:
        sim.finalize()


def profile(sim, args):
    import cupy as cp
    import hotpp
    import pydyn
    import torch
    from pydyn.dynamics import _native_device, _native_npt

    root = Path(pydyn.__file__).resolve().parent
    if args.package_root and args.package_root.resolve() != root:
        raise RuntimeError(f"Expected {args.package_root}, imported {root}")
    modules = [Path(m.__file__).resolve() for m in (_native_device, _native_npt)]
    if not all(path.is_relative_to(root) for path in modules):
        raise RuntimeError("Mixed PyDyn installations")
    report = sim.prepare(backend="device")
    if (report["execution_type"] != "resident"
            or f"HotPP {args.backend} CUDA Graph" not in report["native_fragments"]):
        raise RuntimeError(f"Unexpected execution route: {report}")
    plan = sim._execution_plan.resident_execution
    if args.backend == "native_cuda":
        modules.append(Path(plan.hotpp.replay.graph._lib._name))
    if args.interface_steps:
        data = interface_windows(sim, plan, args)
        data.update(atoms=sim.state.N, backend=args.backend, gpu=torch.cuda.get_device_name(),
                    pydyn=root, hotpp=hotpp.__file__, options=vars(args),
                    torch=torch.__version__, cupy=cp.__version__,
                    model_sha256=digest(args.model), structure_sha256=digest(args.structure),
                    libraries={str(p): digest(p) for p in modules})
        return data
    sim.run(args.warmup)
    windows = [measure(sim, plan, args.steps) for _ in range(args.windows)]
    ms = median(w["ms_per_step"] for w in windows)
    # Each diagnostic stage adds synchronization. Keep it outside throughput timing.
    plan.program.diagnostics(True)
    try:
        diagnostic = measure(sim, plan, args.probe_steps)
        stages = plan.program.diagnostic_times()
        diagnostic["ms_per_step_by_stage"] = {
            k: sum(v) / args.probe_steps for k, v in stages.items()
        }
    finally:
        plan.program.diagnostics(False)
    trace = profile_synchronization(sim, plan, args.sync_steps) if args.sync_steps else None
    return dict(atoms=sim.state.N, backend=args.backend, options=vars(args),
                conditional_graphs=report.get("conditional_graphs", False),
                blas_workspace_bytes=report.get("blas_workspace_bytes", 0),
                virial_parts=report.get("hotpp_virial_parts"),
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, cupy=cp.__version__,
                pydyn=root, hotpp=hotpp.__file__, model_sha256=digest(args.model),
                structure_sha256=digest(args.structure), libraries={str(p): digest(p) for p in modules},
                fragments=report["native_fragments"], capacity=report["resident_edge_capacity"],
                windows=windows, median_ms=ms, ns_per_day=args.dt_fs * 86.4 / ms,
                synchronized_diagnostic=diagnostic, synchronization_trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="trusted eager HotPP model")
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, help="expected imported pydyn package directory")
    parser.add_argument("--backend", choices=("flash", "native_cuda"), required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--pressure-gpa", type=float, required=True)
    parser.add_argument("--dt-fs", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skin", type=float, default=.5)
    parser.add_argument("--edge-capacity", type=int)
    parser.add_argument("--inline-radial", action="store_true")
    parser.add_argument("--compensated", action="store_true")
    parser.add_argument("--no-bridge", action="store_true")
    parser.add_argument("--no-displacement", action="store_true")
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--probe-steps", type=int, default=32)
    parser.add_argument("--sync-steps", type=int, default=0,
                        help="extra steps to count CUDA runtime calls with the Torch profiler")
    parser.add_argument("--interface-steps", type=int, default=0,
                        help="isolate the PyDyn interface using this many pre-recorded physical steps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.steps, args.windows, args.probe_steps, args.warmup) < 1:
        parser.error("All step and window counts must be positive")
    if args.sync_steps < 0:
        parser.error("--sync-steps must be nonnegative")
    if args.interface_steps < 0 or (args.interface_steps and (args.no_bridge or args.sync_steps)):
        parser.error("--interface-steps needs a positive count, the native bridge and no --sync-steps")
    sim = build(args)
    try:
        result = profile(sim, args)
        args.output.write_text(json.dumps(result, default=str, indent=2) + "\n", encoding="utf-8")
        if args.interface_steps:
            print(f"{args.backend} {sim.state.N} atoms, PyDyn with recorded outputs only, "
                  f"{result['median_ms']:.4f} ms/step")
            return
        print(f"{args.backend} {sim.state.N} atoms  {result['median_ms']:.4f} ms/step  "
              f"{result['ns_per_day']:.4f} ns/day")
    finally:
        sim.finalize()


if __name__ == "__main__":
    main()
