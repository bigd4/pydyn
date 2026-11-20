"""Checkpoint a PIMD run, resume it, and *check* that the resume is a continuation.
对一次 PIMD 运行做检查点、续跑，并**检查**续跑确实是延续。

This is an acceptance program, not a demonstration: a resumed trajectory that
diverges, produces a non-finite value, or carries the wrong clock or noise counters
makes it exit non-zero.  An earlier version only printed a position gap, so a broken
resume still exited successfully.

这是一个验收程序，不是演示：续跑轨迹若发散、出现非有限值、或时钟与噪声计数不对，它会以非零码
退出。此前的版本只打印位置差，坏掉的续跑仍能正常退出。

The restart contract / 续跑契约:

* capture freezes a **complete** signature for the ensemble (``require_signature``);
* the resume driver is built **without initializers** -- a driver that still carries
  them would re-run them on the next step and overwrite the restore;
* noise sources must be seeded; an opaque generator state is refused;
* a different signature is refused before anything is written.

Example / 示例::

    python examples/dynamics/pimd-restart/run.py --structure cell.xyz --model-file model.pt \
        --ensemble npt --pressure-gpa 0.5 --beads 8 --run-steps 100
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cupy as cp
import torch
from ase.io import read

from pydyn import (
    ForceEvaluator,
    OptimizedMiaoForceModel,
    RingPolymerExtension,
    SimulationContext,
    State,
    TargetStress,
    VerletCudaNeighborList,
)
from pydyn.dynamics import (
    BeadForceEvaluator,
    build_signature,
    PIMDNPT,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
    capture_simulation,
    load_checkpoint,
    require_signature,
    restore_simulation_checkpoint,
    save_checkpoint,
)
from pydyn.dynamics.pimd_verify import compare_trajectories
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL

PROPERTIES = (FORCES, POTENTIAL_ENERGY, VIRIAL)

#: Relative tolerances for the resume comparison.  They come from the arithmetic, not
#: from taste: state arrays are float32, so one epsilon is 1.19e-7, and divergence can
#: grow over the resumed steps.  A tolerance tighter than the dtype can represent
#: would fail a correct resume.
#: 续跑比较的相对容差。它们来自算术精度而非偏好：状态数组是 float32，一个 epsilon 是
#: 1.19e-7，且发散会随续跑步数增长。比 dtype 还能表示的更严的容差会把正确续跑判成失败。
TOLERANCES = {
    "positions": 500.0 * 1.1920929e-07,
    "momenta": 5000.0 * 1.1920929e-07,
    "box": 500.0 * 1.1920929e-07,
    "clock_step": 0.0,
    "clock_time": 1e-12,
    "thermostat_draws": 0.0,
}

#: NPT additionally has a piston with its own counter and a fluctuating box.
#: NPT 另有自己计数器的活塞与涨落的盒子。
NPT_EXTRA_TOLERANCES = {"barostat_draws": 0.0}


def build(atoms, evaluator, args, *, initialize: bool):
    """Construct a driver.  ``initialize=False`` is the resume contract."""
    cp.random.seed(args.seed)
    state = State().from_atoms(atoms)
    extension = RingPolymerExtension(
        P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
    )
    state.register_extension(extension)
    context = SimulationContext(target_temp=args.temperature, constraints=[])
    if args.ensemble == "npt":
        context = SimulationContext(
            target_temp=args.temperature,
            constraints=[],
            target_stress=TargetStress.constant(
                {"x": args.pressure_gpa, "y": args.pressure_gpa,
                 "z": args.pressure_gpa}, unit="GPa"
            ),
        )
    bead_evaluator = BeadForceEvaluator(evaluator, PROPERTIES)
    if args.ensemble == "npt":
        ensemble = PIMDNPT(
            bead_evaluator, tau_t=args.tau, tau_p=args.tau_p,
            pressure=args.pressure_gpa, seed=args.seed,
        )
    else:
        ensemble = PIMDNVT(bead_evaluator, tau=args.tau, seed=args.seed)
    initializer = (
        [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))]
        if initialize else []
    )
    simulation = Simulation(
        state, context, args.dt_fs * 0.001, initializer, ensemble
    )
    if initialize:
        simulation.initialize()
    return state, extension, ensemble, simulation


def snapshot(state, extension, ensemble, simulation):
    """Everything the comparison needs from a run's live state."""
    values = {
        "positions": cp.array(extension.bead_r, copy=True),
        "momenta": cp.array(extension.bead_p, copy=True),
    }
    box = getattr(state, "box", None)
    if box is not None:
        values["box"] = cp.array(box, copy=True)
    values["clock_step"] = float(simulation.step_count)
    values["clock_time"] = float(simulation.time)
    values["thermostat_draws"] = float(getattr(ensemble.thermostat, "draws", 0))
    if getattr(ensemble, "barostat", None) is not None:
        values["barostat_draws"] = float(getattr(ensemble.barostat, "draws", 0))
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--ensemble", choices=("nvt", "npt"), default="nvt")
    parser.add_argument("--pressure-gpa", type=float, default=0.5)
    parser.add_argument("--tau-p", type=float, default=0.5,
                        help="piston coupling time (NPT only)")
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--run-steps", type=int, default=100)
    parser.add_argument("--resume-steps", type=int, default=20)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model-fingerprint", default=None,
                        help="optional identity of the force model; a checkpoint "
                             "cannot bind a hash to the provider, so it is recorded "
                             "only when the caller supplies one")
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    if args.beads < 1 or args.run_steps < 0 or args.resume_steps < 1:
        parser.error("require beads >= 1, run-steps >= 0 and resume-steps >= 1")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    neighbor = VerletCudaNeighborList(
        atoms.get_global_number_of_atoms(), 64, float(model.cutoff), skin=args.skin
    )
    evaluator = ForceEvaluator.from_model(
        OptimizedMiaoForceModel(
            neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
        )
    )

    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp())
    checkpoint = workdir / "checkpoint"
    report = {"failures": []}
    tolerances = dict(TOLERANCES)
    if args.ensemble == "npt":
        tolerances.update(NPT_EXTRA_TOLERANCES)
    status = 0
    try:
        reference = build(atoms, evaluator, args, initialize=True)
        # The signature is extracted from the driver rather than hand-written, so a
        # field the driver already knows cannot be forgotten.
        # 签名从 driver 提取而非手写，因此 driver 已知的字段不会被漏掉。
        signature = require_signature(
            build_signature(reference[3], model_fingerprint=args.model_fingerprint),
            args.ensemble,
        )
        report["signature"] = signature
        reference[3].run(args.run_steps + args.resume_steps)
        reference_values = snapshot(*reference)

        split = build(atoms, evaluator, args, initialize=True)
        split[3].run(args.run_steps)
        # The driver-level entry reads the noise operators and the clock from the
        # driver itself, so a checkpoint cannot silently omit one of them.
        # driver 级入口自行读取噪声算子与时钟，检查点不会静默漏掉其中之一。
        payload = capture_simulation(split[3])
        save_checkpoint(payload, checkpoint)

        resume = build(atoms, evaluator, args, initialize=False)
        # Only the artifact identity is supplied; the configuration is derived from
        # this driver by the strict entry, so the source's dictionary cannot stand in
        # for the target's actual settings.
        # 只提供 artifact 身份；配置由严格入口从这个 driver 派生，因此源字典不能代替目标的
        # 实际设置。
        artifact = ({"model_fingerprint": args.model_fingerprint}
                    if args.model_fingerprint else None)
        # No operators are passed: the strict entry resolves them from the driver
        # itself, so it cannot be called in a way that silently skips a noise stream.
        # 不传算子：严格入口从 driver 自身解析，因此不可能出现"静默跳过噪声流"的调用方式。
        clock = restore_simulation_checkpoint(
            load_checkpoint(checkpoint), resume[3], signature=artifact,
        )
        report["restored_clock"] = clock
        resume[3].run(args.resume_steps)
        resumed_values = snapshot(*resume)

        gaps, failures = compare_trajectories(resumed_values, reference_values,
                                              tolerances)
        report["gaps"] = gaps
        report["failures"] = failures
        if failures:
            status = 1

        # A driver whose *actual* timestep differs must be refused.  Changing the
        # supplied dictionary would only prove that a dictionary comparison works.
        # **真实**步长不同的 driver 必须被拒绝。改传入的字典只能证明字典比较器在工作。
        wrong = build(atoms, evaluator, args, initialize=False)
        wrong[3].dt = args.dt_fs * 0.001 * 2.0
        try:
            restore_simulation_checkpoint(
                load_checkpoint(checkpoint), wrong[3], signature=artifact,
            )
        except ValueError as error:
            report["different_driver_refused"] = str(error)
        else:
            report["failures"].append("a driver with a different dt was accepted")
            status = 1
    except Exception as error:      # noqa: BLE001 - report, then exit non-zero
        # A crash is not a pass: printing the report from a ``finally`` made a run
        # that died on a constructor argument still report status "pass".
        # 崩溃不是通过：从 ``finally`` 里打印报告，会让一个死在构造参数上的运行仍报 "pass"。
        report["failures"].append(f"{type(error).__name__}: {error}")
        report["status"] = "error"
        status = 1
    finally:
        if args.workdir is None:
            shutil.rmtree(workdir, ignore_errors=True)

    report.setdefault("status", "pass" if status == 0 else "fail")
    print(json.dumps(report, indent=2, default=str))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
