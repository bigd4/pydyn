"""Does a checkpoint actually resume the same trajectory? (GPU only)
检查点是否真的续跑出同一条轨迹？（仅 GPU）

The roadmap asks for consistency between a continuous run and a save/restore
resume, with the numerical tolerance and the RNG guarantee stated.  A checkpoint
that restores coordinates but restarts the clock or the noise stream produces a
different trajectory that looks perfectly healthy, so the only way to know is to
compare against a continuous run of the same length.

路线要求验证"连续运行"与"存-恢复续跑"的一致性，并说明数值容差与 RNG 保证。只恢复坐标但
重启时钟或噪声流的检查点会产出一条看起来完全正常的不同轨迹，所以唯一的判定方式是与等长的
连续运行对比。

Usage::

    python tests/gpu_checks/pimd_restart_smoke.py --model-file ... --structure ... --outdir ...
"""

import argparse
import json

import numpy as np
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--beads", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--first", type=int, default=10)
    parser.add_argument("--second", type=int, default=10)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if (outdir / "finished").exists() or (outdir / "summary.json").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    import cupy as cp
    import torch
    from ase.io import read

    from pydyn import (
        ForceEvaluator, OptimizedMiaoForceModel, SimulationContext, State,
        VerletCudaNeighborList,
    )
    from pydyn.dynamics import (
        BeadForceEvaluator, PIMDNVT, RingPolymerInitializer, Simulation,
    )
    from pydyn.dynamics.pimd_checkpoint import (
        capture_simulation, load, restore_simulation, save,
    )
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import RingPolymerExtension

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")

    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    neighbor = VerletCudaNeighborList(
        atoms.get_global_number_of_atoms(), 64, float(model.cutoff), skin=args.skin
    )
    provider = OptimizedMiaoForceModel(
        neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
    )
    evaluator = ForceEvaluator.from_model(provider)

    def fresh(initialize=True):
        """Identical initial conditions for both legs."""
        cp.random.seed(args.seed)
        state = State().from_atoms(atoms)
        extension = RingPolymerExtension(
            P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
        )
        state.register_extension(extension)
        context = SimulationContext(target_temp=args.temperature, constraints=[])
        bead_evaluator = BeadForceEvaluator(
            evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNVT(
            bead_evaluator,
            seed=args.seed,
        )
        simulation = Simulation(
            state, context, args.dt_fs * 0.001,
            [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
            ensemble,
        )
        # ``initialize=False`` leaves the driver in the state a user actually
        # rebuilds before resuming: constructed, initializers attached, not yet run.
        # ``initialize=False`` 留下的是用户真正会重建的状态：已构造、挂着初始化器、尚未运行。
        if initialize:
            simulation.initialize()
        return state, extension, ensemble, simulation

    # ---- continuous: first + second steps in one go -------------------------
    state_c, extension_c, _ensemble_c, simulation_c = fresh()
    simulation_c.run(args.first + args.second)
    reference_r = cp.array(extension_c.bead_r, copy=True)
    reference_p = cp.array(extension_c.bead_p, copy=True)

    # ---- split: first, checkpoint, resume, second ---------------------------
    state_s, extension_s, ensemble_s, simulation_s = fresh()
    simulation_s.run(args.first)
    # Public entry: it reads the clock, the extension and the noise operators from the
    # driver and derives the signature, so this script exercises the same path a user
    # would take rather than a hand-assembled payload.
    # 公共入口：从 driver 读时钟、扩展与噪声算子并派生签名，因此本脚本走的是用户会走的
    # 路径，而不是手工拼装的载荷。
    payload = capture_simulation(simulation_s)
    checkpoint_dir = outdir / "checkpoint"
    save(payload, checkpoint_dir)

    # Rebuild from the saved checkpoint in a fresh process-like sequence: this is
    # what a user resuming tomorrow would do.
    reloaded = load(checkpoint_dir)
    state_r, extension_r, ensemble_r, _simulation_unused = fresh()

    # Restore into a driver, clock included.  Applying the arrays and then building
    # a fresh Simulation leaves step_count at zero, which looks right in bead space
    # and breaks every time-dependent feature.
    # 恢复到 driver 且含时钟。只应用数组再新建 Simulation 会让 step_count 停在零，bead 空间
    # 看起来正确，而所有依赖时间的功能都会出错。
    resumed = Simulation(
        state_r, SimulationContext(target_temp=args.temperature, constraints=[]),
        args.dt_fs * 0.001, [], ensemble_r,
    )
    clock = restore_simulation(reloaded, resumed)

    # A fresh driver that still carries initializers must be refused: its next step
    # would re-run them and overwrite what was just restored.
    # 仍带初始化器的 fresh driver 必须被拒绝：它的下一步会重跑初始化器并覆盖刚恢复的内容。
    failures = []
    refused_initializer = False
    _state3, _ext3, _ensemble3, fresh3 = fresh(initialize=False)
    try:
        restore_simulation(reloaded, fresh3)
    except ValueError as error:
        refused_initializer = "initializer" in str(error)
    if not refused_initializer:
        failures.append("a fresh driver with initializers accepted the restore")
    residual = max(extension_r.centroid_mismatch(state_r))

    resumed.run(args.second)

    gap_r = float(cp.max(cp.abs(extension_r.bead_r - reference_r)))
    gap_p = float(cp.max(cp.abs(extension_r.bead_p - reference_p)))
    scale_r = float(cp.max(cp.abs(reference_r)))
    scale_p = float(cp.max(cp.abs(reference_p)))

    # The tolerance is set by the arithmetic, not by taste: state arrays are
    # float32, so one epsilon is 1.19e-7, and ten steps of divergence growth on top
    # of that puts a few hundred epsilons as the honest bound.  Comparing against
    # 1e-9 -- tighter than the dtype can represent -- would fail a correct resume.
    # 容差由算术精度决定：状态数组是 float32，一个 epsilon 是 1.19e-7，再加十步的发散增长，
    # 诚实的界是几百个 epsilon。用比 dtype 还能表示的更严的 1e-9 会把正确的续跑判成失败。
    tolerance = 500.0 * float(np.finfo(np.float32).eps)
    if residual > 1e-12:
        failures.append(f"centroid mismatch after restore: {residual}")
    if int(clock["step"]) != args.first:
        failures.append(f"restored clock step {clock['step']} != {args.first}")
    if resumed.step_count != args.first + args.second:
        failures.append(
            f"driver clock did not advance from the restore point: "
            f"step_count={resumed.step_count}, expected {args.first + args.second}"
        )
    if gap_r > tolerance * scale_r:
        failures.append(
            f"positions diverged after resume: {gap_r:.3e} "
            f"({gap_r / scale_r:.2e} relative)"
        )
    if gap_p > tolerance * scale_p:
        failures.append(
            f"momenta diverged after resume: {gap_p:.3e} "
            f"({gap_p / scale_p:.2e} relative)"
        )

    report = {
        "beads": args.beads,
        "first_steps": args.first,
        "second_steps": args.second,
        "clock_restored": clock,
        "fresh_driver_with_initializers_refused": refused_initializer,
        "driver_step_count_after_run": int(resumed.step_count),
        "driver_time_after_run": float(resumed.time),
        "centroid_mismatch_after_restore": residual,
        "position_gap": gap_r,
        "position_gap_relative": gap_r / scale_r,
        "momentum_gap": gap_p,
        "momentum_gap_relative": gap_p / scale_p,
        "tolerance_relative": tolerance,
        "failures": failures,
    }
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        print("RESTART SMOKE FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("RESTART SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
