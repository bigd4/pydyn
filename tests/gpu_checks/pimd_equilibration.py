"""Track the kinetic estimators along one trajectory (GPU, compute node).
沿一条轨迹跟踪动能估计量（GPU，计算节点）。

The estimator comparison needs a precondition nobody had checked: that the
trajectory has reached a plateau.  This script runs a single NVT trajectory and
reports block means of ``K_cv`` and ``K_prim`` as a function of simulated time, so
"is it converged" becomes a question about the table rather than an assumption.

估计量比较有一个从未被检查的前提：轨迹已进入平台。本脚本跑单条 NVT 轨迹，按模拟时间给出
``K_cv`` 与 ``K_prim`` 的分块均值，使"是否收敛"成为表格上的问题而不是假设。
"""

import argparse
import json
import math
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--beads", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--total-ps", type=float, default=40.0)
    parser.add_argument("--block-ps", type=float, default=2.0)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261112)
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
    from pydyn.constants import Constants
    from pydyn.dynamics.beadforce import BeadForceEvaluator
    from pydyn.dynamics.ensembles.pimd import PIMDNVT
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
    state = State().from_atoms(atoms)
    extension = RingPolymerExtension(P=P, T_ref=temperature, nm_factor=cp.ones(P))
    state.register_extension(extension)
    context = SimulationContext(target_temp=temperature, constraints=[])
    RingPolymerInitializer(rng=cp.random.default_rng(args.seed)).initialize(
        state, context
    )
    bead_evaluator = BeadForceEvaluator(
        evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)
    )
    ensemble = PIMDNVT(
        bead_evaluator, rng=cp.random.default_rng(args.seed)
    )

    dt = args.dt_fs * 0.001
    steps = int(round(args.total_ps / dt))
    block = max(1, int(round(args.block_ps / dt)))
    target = 1.5 * int(state.N) * Constants.kB * temperature

    # Every step is accumulated; the block value is the mean of the block, not the
    # sample at its end.  End-point sampling is not a cheaper version of the same
    # statistic: a series that is zero everywhere but non-zero at the block ends
    # looks identical at the ends and has a completely different mean.
    # 每一步都累积；块值是块内均值，不是块末样本。端点抽样不是同一统计量的廉价版本：一个
    # "处处为零、只在块末非零"的序列在端点上完全看不出区别，均值却完全不同。
    table = []
    current = {"K_cv": [], "K_prim": []}
    started = time.perf_counter()
    for index in range(1, steps + 1):
        ensemble.step(state, context, dt)
        estimators = ensemble.get_estimators(state, context)
        values = [float(estimators[k]) for k in ("K_cv", "K_prim")]
        if not all(math.isfinite(v) for v in values):
            raise SystemExit(f"non-finite estimator at step {index}")
        current["K_cv"].append(values[0])
        current["K_prim"].append(values[1])
        if index % block == 0:
            cv = float(np.mean(current["K_cv"]))
            prim = float(np.mean(current["K_prim"]))
            table.append({
                "ps": index * dt,
                "samples": len(current["K_cv"]),
                "K_cv": cv,
                "K_prim": prim,
                "K_cv_within_block_sd": float(np.std(current["K_cv"], ddof=1))
                if len(current["K_cv"]) > 1 else 0.0,
                "gap": prim - cv,
            })
            current = {"K_cv": [], "K_prim": []}
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    # The trailing partial block is not a block mean, so it is reported as
    # discarded rather than silently folded in or dropped without trace.  A run
    # shorter than one block produces no table at all, which must be an error
    # rather than an empty "ok".
    # 末尾不完整块不是块均值，因此作为"丢弃样本"如实报告，既不静默并入也不无声丢弃。总时长不足
    # 一个块时应报错，而不是给出一个空的 "ok"。
    discarded = len(current["K_cv"])
    if not table:
        raise SystemExit(
            f"total-ps {args.total_ps} is shorter than one block "
            f"({args.block_ps} ps); no block statistics to report"
        )

    report = {
        "beads": P,
        "dt_ps": dt,
        "total_ps": args.total_ps,
        "block_ps": args.block_ps,
        "seconds": elapsed,
        "ms_per_step": 1000.0 * elapsed / steps,
        "target_eV": target,
        "blocks": table,
        "discarded_samples": discarded,
    }
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"  {'t(ps)':>7} {'n':>6} {'K_cv':>10} {'sd(K_cv)':>9} "
          f"{'K_prim':>10} {'gap/target':>11}")
    for row in table:
        print(f"  {row['ps']:7.1f} {row['samples']:6d} {row['K_cv']:10.4f} "
              f"{row['K_cv_within_block_sd']:9.4f} {row['K_prim']:10.4f} "
              f"{row['gap'] / target:11.4f}")
    (outdir / "finished").write_text("ok\n")
    print("EQUILIBRATION TRACK OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
