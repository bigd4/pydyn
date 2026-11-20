"""GPU smoke test for the BZP NPT path (compute node only).
BZP NPT 路径的 GPU 冒烟测试（只能在计算节点跑）。

Two checks that are actually decidable on a real potential:

1. **NPH enthalpy drift.**  With the thermostats switched off the extended
   enthalpy is the conserved quantity, so its drift is meaningful and must shrink
   with ``dt``.  With PILE on there is no conserved quantity at all -- Langevin is
   stochastic -- so an enthalpy check would be testing nothing.
2. **NPT stationarity.**  With the thermostats on, the mean centroid-virial
   pressure must hover around the target and nothing may go non-finite.

两条在真实势能上真能判定的检查：NPH 的焓漂移（关掉恒温器时才守恒，且应随 dt 减小）、
NPT 的平稳性（开恒温器后平均压强围绕目标，且不出现非有限值）。带 PILE 时没有守恒量，
那时查焓等于什么都没验。

Usage::

    python tests/gpu_checks/pimd_npt_smoke.py --model-file ... --structure ... --outdir ...
"""

import argparse
import json
import math
import time
from pathlib import Path

try:
    from _metrics import (
        block_statistics,
        dt_scan_problem,
        fit_order,
        plateau_problem,
        plateau_verdict,
    )
except ImportError:  # imported as a module rather than run as a script
    from tests.gpu_checks._metrics import (
        block_statistics,
        dt_scan_problem,
        fit_order,
        plateau_problem,
        plateau_verdict,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--pressure-gpa", type=float, default=0.5)
    parser.add_argument("--tau-p", type=float, default=0.5)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261112)
    parser.add_argument("--nph-dt-fs", type=float, nargs="+", default=[0.5, 0.25, 0.125])
    parser.add_argument("--nph-time-ps", type=float, default=0.1,
                        help="fixed physical duration for every dt in the NPH scan")
    parser.add_argument("--equil-steps", type=int, default=500)
    parser.add_argument("--sample-steps", type=int, default=1500)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    if args.sample_steps < 100:
        parser.error("require sample-steps >= 100 (a shorter window has no "
                     "usable standard error and would bypass the gate)")
    outdir = Path(args.outdir)
    if (outdir / "finished").exists() or (outdir / "summary.json").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    import cupy as cp
    import numpy as np
    import torch
    from ase.io import read

    from pydyn import (
        ForceEvaluator,
        OptimizedMiaoForceModel,
        SimulationContext,
        State,
        VerletCudaNeighborList,
    )
    from pydyn.constants import Constants
    from pydyn.dynamics.beadforce import BeadForceEvaluator
    from pydyn.dynamics.ensembles.pimd import (
        BeadKickOp,
        BZPCentroidCellOp,
        BZPBarostatKickOp,
        ModePropagationOp,
        PIMDNPT,
    )
    from pydyn.dynamics.initializer import RingPolymerInitializer
    from pydyn.dynamics.ringpolymer import bead_to_mode, build_mode_matrix
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import RingPolymerExtension

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp.random.seed(args.seed)

    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    neighbor = VerletCudaNeighborList(
        atoms.get_global_number_of_atoms(), 64, float(model.cutoff),
        skin=args.skin,
    )
    provider = OptimizedMiaoForceModel(
        neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
    )
    evaluator = ForceEvaluator.from_model(provider)

    P = args.beads
    temperature = args.temperature

    def fresh():
        cp.random.seed(args.seed)
        state = State().from_atoms(atoms)
        extension = RingPolymerExtension(
            P=P, T_ref=temperature, nm_factor=cp.ones(P)
        )
        state.register_extension(extension)
        context = SimulationContext(target_temp=temperature, constraints=[])
        RingPolymerInitializer(rng=cp.random.default_rng(args.seed)).initialize(
            state, context
        )
        bead_evaluator = BeadForceEvaluator(
            evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(
            bead_evaluator, pressure=args.pressure_gpa, tau_p=args.tau_p,
            rng=cp.random.default_rng(args.seed),
        )
        ensemble.prepare_barostat(state, context)
        return state, extension, context, ensemble, bead_evaluator

    # ---- 1. NPH enthalpy drift ---------------------------------------------
    nph_scan = []
    total_time = args.nph_time_ps
    for dt_fs in args.nph_dt_fs:
        state, extension, context, ensemble, _ = fresh()
        piston = BZPBarostatKickOp(args.pressure_gpa, ensemble.barostat)
        piston.force_evaluator = ensemble.force_evaluator
        affine = BZPCentroidCellOp(ensemble.barostat)
        kick = BeadKickOp(ensemble.force_evaluator)
        propagate = ModePropagationOp()
        ensemble.op_list = [
            (piston, 0.5), (kick, 0.5),
            (affine, 0.5), (propagate, 0.5),
            (affine, 0.5), (propagate, 0.5),
            (piston, 0.5), (kick, 0.5),
        ]
        dt = dt_fs * 0.001
        # Fixed total time so the two dt values cover the same physics.
        # 固定总时间，使两个 dt 覆盖相同的物理时长。
        steps = max(1, int(round(total_time / dt)))
        reference = float(ensemble.get_conserved_energy(state, context))
        worst = 0.0
        for _ in range(steps):
            ensemble.step(state, context, dt)
            current = float(ensemble.get_conserved_energy(state, context))
            # ``max(0.0, nan)`` returns 0.0 in Python, so a NaN excursion would
            # silently look like a perfect scan.  Gate before folding it in.
            # Python 里 ``max(0.0, nan)`` 返回 0.0，NaN 偏离会被静默当成完美扫描。先判有限再折入。
            if not math.isfinite(current) or not math.isfinite(reference):
                raise SystemExit(
                    f"non-finite conserved energy during the dt scan "
                    f"(reference={reference}, current={current})"
                )
            worst = max(worst, abs(current - reference))
        nph_scan.append({
            "dt_fs": dt_fs,
            "steps": steps,
            "worst_relative": worst / max(abs(reference), 1e-12),
        })
    for previous, current in zip(nph_scan, nph_scan[1:]):
        current["ratio_to_previous_dt"] = (
            previous["worst_relative"] / current["worst_relative"]
            if current["worst_relative"] > 0 else None
        )
    # Fitted slope of log(drift) vs log(dt); a second-order split gives ~2.
    # log(drift) 对 log(dt) 的拟合斜率；二阶分裂约为 2。
    nph_order, nph_points, nph_verdict = fit_order(
        [row["dt_fs"] for row in nph_scan],
        [row["worst_relative"] for row in nph_scan],
    )

    # ---- 2. NPT stationarity ------------------------------------------------
    state, extension, context, ensemble, bead_evaluator = fresh()
    dt = args.dt_fs * 0.001
    for _ in range(args.equil_steps):
        ensemble.step(state, context, dt)

    pressures, volumes = [], []
    started = time.perf_counter()
    for step in range(1, args.sample_steps + 1):
        ensemble.step(state, context, dt)
        estimators = ensemble.get_estimators(state, context)
        pressures.append(float(estimators["p_cv"]))
        volumes.append(float(state.volume))
        if step % 100 == 0:
            for name, value in (("bead_r", extension.bead_r),
                                ("bead_p", extension.bead_p),
                                ("cell", state.box)):
                if not bool(cp.isfinite(value).all()):
                    raise SystemExit(f"non-finite {name} at step {step}")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    def stats(values):
        array = np.asarray(values)
        if array.size < 2:
            raise SystemExit("need at least two samples for a standard error")
        result = {
            "mean": float(array.mean()),
            "stderr": float(array.std(ddof=1) / np.sqrt(array.size)),
        }
        if not np.isfinite(result["mean"]) or not np.isfinite(result["stderr"]):
            raise SystemExit(f"non-finite statistics: {result}")
        return result

    report = {
        "beads": P,
        "target_pressure_gpa": args.pressure_gpa,
        "temperature": temperature,
        "nph_scan": nph_scan,
        "nph_order": nph_order,
        "nph_order_points": nph_points,
        "nph_order_verdict": nph_verdict,
        "npt": {
            "steps": args.sample_steps,
            "ms_per_step": 1000.0 * elapsed / args.sample_steps,
            "pressure": stats(pressures),
            "volume": stats(volumes),
        },
    }

    problems = []
    for row in nph_scan:
        if row["worst_relative"] > 5e-3:
            problems.append(
                f"NPH enthalpy drift {row['worst_relative']:.2e} at "
                f"{row['dt_fs']} fs exceeds 5e-3"
            )
    nph_problem = dt_scan_problem(nph_verdict, nph_order, nph_points, label="NPH")
    if nph_problem:
        problems.append(nph_problem)
    pressure = report["npt"]["pressure"]
    # The threshold must itself be finite; ``max(5*NaN, x)`` is NaN and every
    # comparison against NaN is False, which would pass a gross mismatch.
    # 阈值本身必须有限：``max(5*NaN, x)`` 是 NaN，而任何与 NaN 的比较都为 False，会让严重的
    # 偏差通过。
    tolerance = max(5.0 * pressure["stderr"], 0.5 * args.pressure_gpa)
    if not math.isfinite(tolerance):
        problems.append(f"non-finite pressure tolerance from {pressure}")
    elif abs(pressure["mean"] - args.pressure_gpa) > tolerance:
        problems.append(
            f"<p_cv> = {pressure['mean']:.4f} GPa, target {args.pressure_gpa}"
        )
    # Final finiteness pass over the live state, independent of the periodic
    # check inside the sampling loop.
    # 对活状态做最后一次有限性检查，与采样循环内的周期检查相互独立。
    for name, value in (("bead_r", extension.bead_r),
                        ("bead_p", extension.bead_p),
                        ("cell", state.box),
                        ("centroid", state.r)):
        if not bool(cp.isfinite(value).all()):
            problems.append(f"non-finite {name} at the end of the run")
    report["problems"] = problems

    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    if problems:
        print("NPT SMOKE FAILED:", problems)
        return 1
    (outdir / "finished").write_text("ok\n")
    print("NPT SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
