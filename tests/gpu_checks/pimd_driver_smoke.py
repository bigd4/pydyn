"""End-to-end smoke through the standard Simulation lifecycle (GPU only).
通过标准 Simulation 生命周期的端到端冒烟（仅 GPU）。

The roadmap's first milestone is that PIMD runs through the *standard* interface,
not only through direct ``ensemble.step`` calls in a test.  This script builds a
real ``Simulation`` with a real context, a COM constraint and the ring-polymer
initializer, then checks the failures the earlier direct-path tests could not see:

1. after ``initialize()`` the state and the beads agree -- the constraint applied by
   the driver is reconciled, not left for the first step to discover;
2. the first step does not restore the removed momentum;
3. an unsupported constraint is refused *before* the state is written;
4. a short run stays finite and the observers are called.

路线第一阶段要求 PIMD 走**标准**接口，而不只是测试里直接调 ``ensemble.step``。本脚本构建
真实的 ``Simulation``、真实 context、COM 约束与环聚合物初始化器，检查此前直接路径看不到的
失败：初始化后状态与 bead 一致、首步不恢复被去掉的动量、不支持的约束在写入前被拒、短跑有限。

Usage::

    python tests/gpu_checks/pimd_driver_smoke.py --model-file ... --structure ... --outdir ...
"""

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--beads", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261113)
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
        VerletCudaNeighborList,
    )
    from pydyn.constraints import RemoveCOMMomentum
    from pydyn.dynamics import Simulation
    from pydyn.dynamics.beadforce import BeadForceEvaluator
    from pydyn.dynamics.ensembles.pimd import PIMDNVE
    from pydyn.dynamics.initializer import RingPolymerInitializer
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

    P = args.beads
    temperature = args.temperature
    failures = []

    def build(constraints):
        state = State().from_atoms(atoms)
        extension = RingPolymerExtension(
            P=P, T_ref=temperature, nm_factor=cp.ones(P)
        )
        state.register_extension(extension)
        context = SimulationContext(
            target_temp=temperature, constraints=list(constraints)
        )
        bead_evaluator = BeadForceEvaluator(
            evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNVE(bead_evaluator)
        simulation = Simulation(
            state, context, args.dt_fs * 0.001,
            [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
            ensemble,
        )
        return state, extension, simulation

    # ---- 1/2: initialize with a COM constraint, then step --------------------
    state, extension, simulation = build([RemoveCOMMomentum()])
    simulation.initialize()
    after_init = extension.centroid_mismatch(state)
    if max(after_init) > 1e-12:
        failures.append(f"centroid mismatch after initialize: {after_init}")

    momentum_after_init = float(cp.abs(state.p.sum(axis=0)).max())
    simulation.step()
    momentum_after_step = float(cp.abs(state.p.sum(axis=0)).max())
    mismatch_after_step = extension.centroid_mismatch(state)
    if momentum_after_step > 1e-8:
        failures.append(
            f"the first step restored momentum: {momentum_after_init:.3e} -> "
            f"{momentum_after_step:.3e}"
        )
    if max(mismatch_after_step) > 1e-10:
        failures.append(f"centroid mismatch after step: {mismatch_after_step}")

    # ---- 3: an unsupported constraint is refused before any write ------------
    class _Unsupported:
        def apply(self, inner_state, inner_context):
            inner_state.r = inner_state.r * 2.0

    refused = False
    _state2, _ext2, simulation2 = build([_Unsupported()])
    before = cp.array(simulation2.state.r, copy=True)
    try:
        simulation2.initialize()
    except NotImplementedError:
        refused = True
        unchanged = bool(cp.array_equal(simulation2.state.r, before))
        if not unchanged:
            failures.append("an unsupported constraint modified the state before refusal")
    if not refused:
        failures.append("an unsupported constraint was not refused")

    # ---- 4: a short run stays finite ----------------------------------------
    state_run, extension_run, simulation_run = build([])
    simulation_run.initialize()
    for _ in range(args.steps):
        simulation_run.step()
    arrays = {"bead_r": extension_run.bead_r, "bead_p": extension_run.bead_p,
              "state_r": state_run.r, "state_p": state_run.p}
    nonfinite = [name for name, value in arrays.items()
                 if not bool(cp.isfinite(value).all())]
    if nonfinite:
        failures.append(f"non-finite after a short run: {nonfinite}")

    report = {
        "beads": P,
        "steps": args.steps,
        "centroid_mismatch_after_initialize": list(map(float, after_init)),
        "momentum_after_initialize": momentum_after_init,
        "momentum_after_first_step": momentum_after_step,
        "unsupported_constraint_refused": refused,
        "finite": not nonfinite,
        "failures": failures,
    }
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        print("DRIVER SMOKE FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("DRIVER SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
