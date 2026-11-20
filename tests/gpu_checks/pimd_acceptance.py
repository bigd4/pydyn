"""Run the pre-registered acceptance protocol (GPU only).
执行预注册的验收协议（仅 GPU）。

The protocol is fixed before the run, in ``PYDYN_PIMD_ACCEPTANCE_PROTOCOL.md``:
targets, error budgets, equilibration and sampling lengths, block length and the
pass criteria.  This script only carries it out and reports.  Changing a threshold
because a run missed it is exactly what the roadmap forbids.

协议在运行前就固定在 ``PYDYN_PIMD_ACCEPTANCE_PROTOCOL.md``：目标、误差预算、平衡与采样
长度、块长与通过判据。本脚本只负责执行与报告。因为某次运行没达标就改阈值，正是路线禁止的。

Usage::

    python tests/gpu_checks/pimd_acceptance.py --model-file ... --structure ... \\
        --ensemble nvt --beads 8 --dt-fs 0.125 --outdir ...
"""

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from _criteria import judge
except ImportError:  # pragma: no cover - only when imported as a module
    from tests.gpu_checks._criteria import judge




def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo, *args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=repo, text=True
        ).strip()
    except Exception:
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--ensemble", choices=("nvt", "npt"), default="nvt")
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--pressure-gpa", type=float, default=0.5)
    parser.add_argument("--dt-fs", type=float, default=0.125)
    parser.add_argument("--equil-ps", type=float, default=10.0)
    parser.add_argument("--sample-ps", type=float, default=40.0)
    parser.add_argument("--block-ps", type=float, default=2.0)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if (outdir / "finished").exists() or (outdir / "summary.json").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    import cupy as cp
    import numpy as np
    import torch
    from ase.io import read

    from pydyn import (
        ForceEvaluator, OptimizedMiaoForceModel, SimulationContext, State,
        TargetStress, VerletCudaNeighborList,
    )
    from pydyn.constants import Constants
    from pydyn.dynamics import (
        BeadForceEvaluator, PIMDNPT, PIMDNVT, RingPolymerInitializer,
        ScalarRecorder, Simulation,
    )
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import RingPolymerExtension

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp.random.seed(args.seed)

    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    neighbor = VerletCudaNeighborList(
        atoms.get_global_number_of_atoms(), 64, float(model.cutoff), skin=args.skin
    )
    provider = OptimizedMiaoForceModel(
        neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
    )
    evaluator = ForceEvaluator.from_model(provider)

    state = State().from_atoms(atoms)
    extension = RingPolymerExtension(
        P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
    )
    state.register_extension(extension)
    context = SimulationContext(
        target_temp=args.temperature,
        constraints=[],
        target_stress=(
            TargetStress.constant(
                {"x": args.pressure_gpa, "y": args.pressure_gpa,
                 "z": args.pressure_gpa}, unit="GPa"
            )
            if args.ensemble == "npt" else None
        ),
    )
    bead_evaluator = BeadForceEvaluator(
        evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)
    )
    if args.ensemble == "nvt":
        ensemble = PIMDNVT(bead_evaluator, seed=args.seed)
    else:
        ensemble = PIMDNPT(
            bead_evaluator, pressure=args.pressure_gpa, seed=args.seed
        )

    simulation = Simulation(
        state, context, args.dt_fs * 0.001,
        [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
        ensemble,
    )

    dt = args.dt_fs * 0.001
    equil_steps = int(round(args.equil_ps / dt))
    sample_steps = int(round(args.sample_ps / dt))

    repo = Path(args.repo) if args.repo else Path(__file__).resolve().parents[2]
    identity = {
        "git_rev": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": len(_git(repo, "status", "--porcelain").splitlines()),
        "model_sha256": _sha256(args.model_file),
        "structure_sha256": _sha256(args.structure),
        "criteria_sha256": _sha256(Path(__file__).resolve().parent / "_metrics.py"),
        "protocol": "PYDYN_PIMD_ACCEPTANCE_PROTOCOL.md",
        "ensemble": args.ensemble,
        "beads": args.beads,
        "dt_ps": dt,
        "temperature": args.temperature,
        "pressure_gpa": args.pressure_gpa,
        "equil_ps": args.equil_ps,
        "sample_ps": args.sample_ps,
        "block_ps": args.block_ps,
        "seed": args.seed,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "cupy": cp.__version__,
            "torch": torch.__version__,
        },
    }

    simulation.run(equil_steps)

    # ``potential_energy`` is a primary target in the protocol with a 1% budget,
    # so it has to be recorded; the first version left it out and the acceptance
    # then reported "not_recorded" for a target it was supposed to judge.
    # ``potential_energy`` 在协议里是有 1% 预算的主观测量，必须记录；第一版漏掉了它，验收于是
    # 对一个本该判定的目标报 "not_recorded"。
    recorder = ScalarRecorder(
        fields=("K_cv", "K_prim", "p_cv", "volume", "potential_energy"),
        interval=1,
    )
    for offset in range(sample_steps):
        simulation.step()
        estimators = ensemble.get_estimators(state, context)
        packet = bead_evaluator.compute(state, context)
        recorder.record(
            step=simulation.step_count,
            time=simulation.time,
            values={
                "K_cv": float(estimators["K_cv"]),
                "K_prim": float(estimators["K_prim"]),
                "p_cv": float(estimators["p_cv"]),
                "volume": float(state.volume),
                "potential_energy": float(cp.sum(packet.energy)) / args.beads,
            },
        )
        if offset % 1000 == 0:
            energies = packet.energy
            if not bool(cp.isfinite(energies).all()):
                raise SystemExit(f"non-finite energy at step {offset}")
        # Flush periodically: a job cancelled at 90% would otherwise leave nothing,
        # and the whole point of recording is that a run can be re-judged later.
        # 定期落盘：否则跑到 90% 被取消就什么都不留，而记录的目的正是让运行以后可复判。
        if offset and offset % 20000 == 0:
            recorder.flush(outdir / "series", identity)

    recorder.save(outdir / "series", identity)

    series = recorder.series()
    blocks = max(2, int(round(args.sample_ps / args.block_ps)))
    verdicts, overall, scope = judge(
        series, args.ensemble, args.pressure_gpa, args.block_ps,
        declared_sample_ps=args.sample_ps, complete=True,
    )

    # Both of these were dropped when the judging moved into the shared function,
    # leaving the report referencing names that no longer existed -- a NameError at
    # the reporting step, after the sampling had already succeeded.
    # 判定搬进共享函数时把这两个的赋值一起删掉了，报告于是引用了不存在的名字——采样已经成功，
    # 却在汇总阶段抛 NameError。
    final_packet = bead_evaluator.compute(state, context)
    potential = float(cp.sum(final_packet.energy)) / args.beads
    target = 1.5 * int(state.N) * Constants.kB * args.temperature

    report = {
        "identity": identity,
        "equil_steps": equil_steps,
        "sample_steps": sample_steps,
        "blocks": blocks,
        "K_cv_over_target": verdicts["K_cv"]["mean"] / target,
        "potential_energy_final": potential,
        "verdicts": verdicts,
        "overall": overall,
        "scope": scope,
    }
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if overall != "pass":
        print(f"ACCEPTANCE {overall.upper()}")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("ACCEPTANCE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
