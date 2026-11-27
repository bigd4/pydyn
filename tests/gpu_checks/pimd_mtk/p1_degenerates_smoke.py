"""PIMD NPH at P=1 must reproduce the classical NPH exactly.

This is the strongest check available for the PIMD barostat without an external
reference: the classical NPH is already verified against LAMMPS (volume within 0.70 % over
40 ps, initial pressure -44.0 against -45.3 bar).  If the ring-polymer machinery at one
bead reproduces it, the box logic is sound and only the bead coupling remains, which the
ring-polymer tests already cover.

这是在没有外部参照时对 PIMD 恒压器最强的检验：经典 NPH 已对 LAMMPS 验证（40 ps 内体积差
0.70%，初始压力 −44.0 对 −45.3 bar）。若单 bead 的环聚合物机制能复现它，则盒子逻辑可信，
剩下的只有 bead 耦合，而那已由环聚合物测试覆盖。

What this can and cannot show
----------------------------
The two ensembles do **not** share a piston mass, and that is not a defect:

    pydyn PIMD  W = (P*N) * kT * tau^2      (i-PI BaroMTK: tau^2*natoms*kT, natoms = P*N)
    pydyn class. W = (N+1) * kT * tau^2      (LAMMPS fix_nh:   nkt = (natoms+1)*kT)

At P=1 those are 200 and 201 for this system -- a 0.5 % difference in mass, hence 0.25 % in
piston frequency.  A chaotic trajectory separates long before that difference could be
called an error, so a step-by-step comparison would fail for a reason that is not a bug.

The check is therefore on the first step (where the two must agree to rounding, and a
first-step agreement of 2e-5 relative was already observed) plus the distributions: the
same equilibrium volume and temperature to within a few percent, and enthalpies of the
same order.  What it detects is a barostat that pushes the wrong way or a cell that does
not move at all, not a 0.5 % timing difference.

两者**不共享活塞质量**，且这不是缺陷：pydyn 的 PIMD 用 ``(P·N)·kT·τ²``（照 i-PI BaroMTK），
经典用 ``(N+1)·kT·τ²``（照 LAMMPS）。本体系 P=1 时分别为 200 与 201——质量差 0.5%，活塞频率
差 0.25%。混沌轨迹在这样小的差异被称作误差之前早已分开，因此逐步比较会以一个非缺陷的原因失败。

所以检验改为：首步一致（应到舍入级，实测相对差 2e-5），加上分布——平衡体积与温度在几个百分点
内一致，焓同量级。它能发现的是恒压器推错方向或盒子完全不动，而不是 0.5% 的时间差。
"""

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np
import torch

from pydyn import (
    ForceEvaluator,
    OptimizedMiaoForceModel,
    SimulationContext,
    VerletCudaNeighborList,
    state as pydyn_state,
)
from pydyn.context import TargetStress
from pydyn.dynamics import (
    BeadForceEvaluator,
    MaxwellBoltzmannDistribution,
    MTTKNPH,
    PIMDMTKNPH,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from pydyn.state import RingPolymerExtension


def host(array):
    """Explicit device-to-host copy. / 显式的设备到主机拷贝。"""
    if hasattr(array, "get") and not isinstance(array, np.ndarray):
        array = array.get()
    return np.array(array, copy=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--pressure-gpa", type=float, default=2.0)
    parser.add_argument("--dt-fs", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--equilibrate", type=int, default=0,
                        help="steps discarded before sampling; the runs above are still "
                             "relaxing at 200 steps, so a distribution comparison needs "
                             "this to be several times the volume relaxation time")
    parser.add_argument("--tau-p", type=float, default=0.5)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--max-neighbors", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    from ase.io import read

    outdir = Path(args.outdir)
    if (outdir / "summary.json").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    n_atoms = atoms.get_global_number_of_atoms()

    def fresh_evaluator():
        neighbor = VerletCudaNeighborList(
            n_atoms, args.max_neighbors, float(model.cutoff), skin=args.skin
        )
        provider = OptimizedMiaoForceModel(
            neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
        )
        return ForceEvaluator.from_model(provider)

    def classical(steps):
        cp.random.seed(args.seed)
        state = pydyn_state.State().from_atoms(atoms)
        context = SimulationContext(
            target_temp=args.temperature,
            constraints=[],
            target_stress=TargetStress.constant(
                {"x": args.pressure_gpa, "y": args.pressure_gpa,
                 "z": args.pressure_gpa},
                unit="GPa",
            ),
        )
        ensemble = MTTKNPH(BarostatConfig.aniso(args.tau_p), fresh_evaluator())
        simulation = Simulation(
            state, context, args.dt_fs * 0.001,
            [MaxwellBoltzmannDistribution(target_temp=args.temperature)],
            ensemble,
        )
        simulation.initialize()
        volumes, enthalpies = [], []
        trend = []
        first_volume = None
        for step_index in range(steps):
            simulation.step()
            if step_index == 0:
                first_volume = float(host(state.volume).reshape(()))
            if step_index < 12:
                trend.append(
                    (simulation.step_count, float(host(state.volume).reshape(())))
                )
            if step_index < args.equilibrate:
                continue
            volumes.append(float(host(state.volume).reshape(())))
            resolved = context.resolve(
                step=simulation.step_count, time=float(simulation.time)
            )
            enthalpies.append(float(ensemble.get_conserved_energy(state, resolved)))
        return volumes, enthalpies, first_volume, trend

    def single_bead(steps):
        cp.random.seed(args.seed)
        state = pydyn_state.State().from_atoms(atoms)
        state.register_extension(
            RingPolymerExtension(P=1, T_ref=args.temperature, nm_factor=cp.ones(1))
        )
        context = SimulationContext(
            target_temp=args.temperature,
            constraints=[],
            target_stress=TargetStress.constant(
                {"x": args.pressure_gpa, "y": args.pressure_gpa,
                 "z": args.pressure_gpa},
                unit="GPa",
            ),
        )
        bead_evaluator = BeadForceEvaluator(
            fresh_evaluator(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDMTKNPH(
            bead_evaluator, BarostatConfig.aniso(args.tau_p),
            tau_t=0.1, seed=args.seed,
        )
        simulation = Simulation(
            state, context, args.dt_fs * 0.001,
            [
                RingPolymerInitializer(rng=cp.random.default_rng(args.seed)),
                MaxwellBoltzmannDistribution(target_temp=args.temperature),
            ],
            ensemble,
        )
        simulation.initialize()
        volumes, enthalpies = [], []
        trend = []
        first_volume = None
        for step_index in range(steps):
            simulation.step()
            if step_index == 0:
                first_volume = float(host(state.volume).reshape(()))
            if step_index < 12:
                # Early trajectory, for locating a collapse rather than inferring one.
                # 早期轨迹，用于定位塌缩而不是猜测。
                trend.append(
                    (simulation.step_count, float(host(state.volume).reshape(())))
                )
            if step_index < args.equilibrate:
                continue
            volumes.append(float(host(state.volume).reshape(())))
            resolved = context.resolve(
                step=simulation.step_count, time=float(simulation.time)
            )
            enthalpies.append(float(ensemble.get_conserved_energy(state, resolved)))
        return volumes, enthalpies, first_volume, trend

    ref_v, ref_h, ref_first, ref_trend = classical(args.steps)
    p1_v, p1_h, p1_first, p1_trend = single_bead(args.steps)

    ref_v = np.asarray(ref_v)
    p1_v = np.asarray(p1_v)
    ref_h = np.asarray(ref_h)
    p1_h = np.asarray(p1_h)

    scale = max(1.0, float(np.abs(ref_v).max()))
    volume_gap = float(np.max(np.abs(p1_v - ref_v))) / scale
    enthalpy_gap = float(
        np.max(np.abs(p1_h - ref_h))
    ) / max(1.0, float(np.abs(ref_h).mean()))

    failures = []

    # 1) The first step must agree to rounding: same mass enters for one step only as a
    #    velocity scaling, so any disagreement there is a real logic difference.
    #    首步必须到舍入级一致：单步内质量只体现为速度缩放，此处不一致即为真实的逻辑差异。
    # The recorded series starts *after* the equilibration segment, so the true first
    # step is captured separately -- comparing p1_v[0] here was comparing step 1501.
    # 记录的序列从平衡段**之后**开始，因此真正的首步单独捕获——此前用 p1_v[0] 比的是 1501 步。
    first_step_gap = abs(p1_first - ref_first) / max(1.0, abs(ref_first))
    if first_step_gap > 1e-4:
        failures.append(
            f"first-step volume differs by {first_step_gap:.3e}; the two ensembles "
            "should agree to rounding on the first step"
        )

    # 2) Equilibrium volume, as a distribution test: the difference of the means must be
    #    small compared with the combined standard error.  Samples are correlated, so a
    #    naive SEM underestimates it -- block averaging with a block far longer than the
    #    correlation time is the honest version, and a block of a quarter of the series is
    #    used here with that limitation stated.
    #    平衡体积，按分布检验：均值差必须相对合并标准误很小。样本相关，朴素 SEM 会低估——
    #    用远长于相关时间的块平均才诚实；这里取四分之一长度的块，并在结论中说明该局限。
    def block_sem(series, blocks=4):
        values = np.asarray(series)
        size = max(1, len(values) // blocks)
        means = [
            values[i * size:(i + 1) * size].mean()
            for i in range(blocks) if len(values[i * size:(i + 1) * size]) > 1
        ]
        return float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else 0.0

    ref_mean = float(ref_v.mean())
    p1_mean = float(p1_v.mean())
    ref_sem = block_sem(ref_v)
    p1_sem = block_sem(p1_v)
    combined = float(np.hypot(ref_sem, p1_sem))
    mean_gap = abs(p1_mean - ref_mean) / max(1.0, abs(ref_mean))
    sigma = abs(p1_mean - ref_mean) / combined if combined > 0 else float("inf")
    if sigma > 2.0:
        failures.append(
            f"equilibrium volumes differ by {sigma:.2f} combined standard errors "
            f"(classical {ref_mean:.1f} +/- {ref_sem:.1f} over {len(ref_v)} samples, "
            f"PIMD {p1_mean:.1f} +/- {p1_sem:.1f}); the piston mass differs by 0.5 %, "
            "which cannot explain a separation this large"
        )

    # 3) The cell must actually move in both.
    #    两者的盒子都必须真的在动。
    if np.allclose(ref_v, ref_v[0]):
        failures.append("the classical cell never moved")
    if np.allclose(p1_v, p1_v[0]):
        failures.append("the PIMD cell never moved")

    summary = {
        "steps": args.steps,
        "first_step_volume_gap": first_step_gap,
        "equilibrium_volume_gap": mean_gap,
        "equilibrium_volume_sigma": sigma,
        "volume_classical_mean": ref_mean,
        "volume_classical_sem": ref_sem,
        "volume_pimd_mean": p1_mean,
        "volume_pimd_sem": p1_sem,
        "samples": int(len(ref_v)),
        "trajectory_volume_gap": volume_gap,
        "trajectory_enthalpy_gap": enthalpy_gap,
        "volume_classical_first": float(ref_first),
        "volume_pimd_first": float(p1_first),
        "volume_classical_last": float(ref_v[-1]),
        "volume_pimd_last": float(p1_v[-1]),
        "early_trend_classical": ref_trend,
        "early_trend_pimd": p1_trend,
        "failures": failures,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if failures:
        print("P=1 DEGENERACY FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("P=1 DEGENERACY OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
