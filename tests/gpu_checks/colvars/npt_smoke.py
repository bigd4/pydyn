"""Check centroid-bias NPT rejection and the supported fixed-box run on a GPU.

The fixed-box NVT trajectories exercise the CV, pressure diagnostic and near-zero
bias force/virial comparison at identical geometry using the supplied force model.
"""

import argparse
import json
import os
from pathlib import Path


def host(array):
    """Bring a CuPy or NumPy array to the host, explicitly.

    ``np.asarray`` on a CuPy array raises rather than copying -- device transfer is
    refused by design -- and that mistake has cost five device jobs in this work.  Every
    conversion in this file goes through here so there is one place to get it right.

    把 CuPy 或 NumPy 数组显式取回主机。对 CuPy 数组调用 ``np.asarray`` 会抛错（设备传输被
    刻意禁止），这个错误在本工作中已浪费五个设备作业。本文件所有转换都经由这里，只在一处
    保证正确。
    """
    if hasattr(array, "get") and not isinstance(array, np.ndarray):
        array = array.get()
    return np.array(array, copy=True)

import cupy as cp
import numpy as np
import torch
from ase.io import read

from pydyn import (
    ForceEvaluator,
    OptimizedMiaoForceModel,
    RingPolymerExtension,
    SimulationContext,
    State,
    VerletCudaNeighborList,
)
from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.centroid import CentroidBiasBeadEvaluator
from pydyn.bias.colvars import CoordinationRestraint, MolecularCount
from pydyn.dynamics import (
    BeadForceEvaluator,
    PIMDNPT,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
from tests.gpu_checks.hotpp_consistency import EagerOrdinary


def directed_pairs(positions, cell, cutoff):
    """Directed minimum-image pairs from one geometry. / 由单个几何生成有向最小镜像对表。"""
    pos = host(positions).astype(np.float64)
    cell = host(cell).astype(np.float64)
    inverse = np.linalg.inv(cell)
    delta = pos[:, None, :] - pos[None, :, :]
    fractional = delta @ inverse
    fractional -= np.rint(fractional)
    delta = fractional @ cell
    distance2 = np.einsum("ija,ija->ij", delta, delta)
    np.fill_diagonal(distance2, np.inf)
    return torch.as_tensor(
        np.argwhere(distance2 < cutoff * cutoff), dtype=torch.long
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--force-backend", choices=("optimized", "eager"), default="optimized")
    parser.add_argument("--structure", required=True)
    parser.add_argument("--beads", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1400.0)
    parser.add_argument("--pressure-gpa", type=float, default=200.0)
    parser.add_argument("--dt-fs", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--sigma", type=float, default=8.0)
    parser.add_argument("--target-offset", type=float, default=-2.0)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--max-neighbors", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dmax", type=float, default=1.1)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if (outdir / "summary.json").exists() or (outdir / "job_finished").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    if args.force_backend == "eager":
        # The near-zero-bias check compares independent FP32 model evaluations.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    n_atoms = atoms.get_global_number_of_atoms()

    def fresh_evaluator():
        """Per-run provider, so no force packet leaks between runs."""
        neighbor = VerletCudaNeighborList(
            n_atoms, args.max_neighbors, float(model.cutoff), skin=args.skin
        )
        if args.force_backend == "eager":
            provider = EagerOrdinary(neighbor, model)
        else:
            provider = OptimizedMiaoForceModel(
                neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
            )
        return ForceEvaluator.from_model(provider)

    def run(kappa):
        cp.random.seed(args.seed)
        state = State().from_atoms(atoms)
        extension = RingPolymerExtension(
            P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
        )
        state.register_extension(extension)
        context = SimulationContext(target_temp=args.temperature, constraints=[])
        inner = BeadForceEvaluator(fresh_evaluator(),
                                   (FORCES, POTENTIAL_ENERGY, VIRIAL))

        def pairs_provider(positions, cell):
            return directed_pairs(cp.asnumpy(positions), cp.asnumpy(cell), args.dmax)

        if kappa is None:
            evaluator = inner
            restraint = None
        else:
            cv = MolecularCount(
                n_atoms, LessThanCubic(0.8, args.dmax), normalize=False
            )
            initial = cp.asnumpy(cp.asarray(state.r))
            base_pairs = directed_pairs(initial, cp.asnumpy(state.box), args.dmax)
            base = float(cv(
                torch.as_tensor(initial, dtype=torch.float64),
                torch.as_tensor(cp.asnumpy(state.box), dtype=torch.float64),
                base_pairs,
            ))
            target = base + args.target_offset
            if kappa == 0.0:
                restraint = CoordinationRestraint(cv, target=target, kappa=1e-300)
            else:
                restraint = CoordinationRestraint.from_sigma(
                    cv, target=target, sigma=args.sigma,
                    temperature=args.temperature,
                )
            evaluator = CentroidBiasBeadEvaluator(
                inner, restraint, pairs_provider=pairs_provider
            )

        def make_simulation(ensemble):
            return Simulation(
                state, context, args.dt_fs * 0.001,
                [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
                ensemble,
            )

        if restraint is not None:
            try:
                probe = make_simulation(PIMDNPT(
                    evaluator, pressure=args.pressure_gpa, tau_p=0.5, tau_t=0.1,
                    seed=args.seed,
                ))
                probe.initialize()
            except ValueError as error:
                if "bias" not in str(error).lower():
                    raise
                if extension.bead_r is not None or extension.bead_p is not None:
                    raise AssertionError("rejected BZP initialized the beads") from error
            else:
                raise AssertionError("BZP accepted a fixed-box centroid bias")
        ensemble = PIMDNVT(evaluator, tau=0.1, seed=args.seed)
        simulation = make_simulation(ensemble)
        initial_cv = None
        if restraint is not None:
            pairs = pairs_provider(cp.asarray(state.r), state.box)
            initial_cv = float(restraint.evaluate(
                cp.asnumpy(cp.asarray(state.r)), cp.asnumpy(state.box), pairs
            )["cv"])
        simulation.run(args.steps)

        packet = evaluator.compute(state, context)
        packet_plain = inner.compute(state, context)
        centroid = cp.asarray(extension.bead_r).mean(axis=0)
        pairs = pairs_provider(centroid, state.box)
        final_cv = None
        bias_energy = None
        if restraint is not None:
            result = restraint.evaluate(
                cp.asnumpy(centroid), cp.asnumpy(state.box), pairs
            )
            final_cv = result["cv"]
            bias_energy = result["energy"]
            observed = ensemble.get_estimators(state, context)
            np.testing.assert_allclose(observed["PE"], cp.asnumpy(packet_plain.energy).mean(),
                                       rtol=1e-6, atol=1e-9)
            np.testing.assert_allclose(observed["U_bias"], bias_energy, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(observed["CV"], final_cv, rtol=1e-10, atol=1e-12)

        return {
            "dtypes": {
                "state.r": str(cp.asarray(state.r).dtype),
                "bead_r": str(cp.asarray(extension.bead_r).dtype),
                "box": str(cp.asarray(state.box).dtype),
                "forces": str(cp.asarray(packet.forces).dtype),
                "virial": str(cp.asarray(packet.virial).dtype),
            },
            "initial_cv": initial_cv,
            "final_cv": final_cv,
            "bias_energy": bias_energy,
            "volume": float(host(state.volume).reshape(())),
            "pressure_gpa": float(host(ensemble.get_pressure(state, context)).reshape(())),
            "centroid_norm": float(cp.linalg.norm(centroid)),
            "packet_forces": cp.asnumpy(packet.forces),
            "packet_energy": cp.asnumpy(packet.energy),
            "packet_virial": cp.asnumpy(packet.virial),
            "plain_forces": cp.asnumpy(packet_plain.forces),
            "plain_energy": cp.asnumpy(packet_plain.energy),
            "plain_virial": cp.asnumpy(packet_plain.virial),
            "geometry": (
                cp.asnumpy(cp.asarray(extension.bead_r)).copy(),
                cp.asnumpy(cp.asarray(extension.bead_p)).copy(),
                cp.asnumpy(cp.asarray(state.box)).copy(),
                cp.asnumpy(cp.asarray(state.r)).copy(),
            ),
        }

    def run_at_kappa(geometry, kappa):
        """Evaluate the packet on a frozen geometry; no dynamics, no divergence.

        在冻结几何上求值：不推进动力学，因此不会出现轨迹分歧。
        """
        bead_r, bead_p, box, centroid = geometry
        cp.random.seed(args.seed)
        state = State().from_atoms(atoms)
        extension = RingPolymerExtension(
            P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
        )
        state.register_extension(extension)
        extension.bead_r = cp.asarray(bead_r)
        extension.bead_p = cp.asarray(bead_p)
        state.r = cp.asarray(centroid)
        state.box = cp.asarray(box)
        context = SimulationContext(target_temp=args.temperature, constraints=[])
        inner = BeadForceEvaluator(fresh_evaluator(),
                                   (FORCES, POTENTIAL_ENERGY, VIRIAL))

        def pairs_provider(positions, cell):
            return directed_pairs(cp.asnumpy(positions), cp.asnumpy(cell), args.dmax)

        cv = MolecularCount(n_atoms, LessThanCubic(0.8, args.dmax), normalize=False)
        # target=0 with a denormal kappa: the point is to run the wrapper so its zero
        # contribution is exercised, not to model any real restraint.
        # target=0 配次正规 kappa：目的是让包装层运行以便检验其零贡献，不是模拟真实约束。
        restraint = CoordinationRestraint(cv, target=0.0, kappa=kappa)
        evaluator = CentroidBiasBeadEvaluator(
            inner, restraint, pairs_provider=pairs_provider
        )
        packet = evaluator.compute(state, context)
        return {
            "forces": cp.asnumpy(packet.forces),
            "virial": cp.asnumpy(packet.virial),
        }

    bare = run(None)
    biased = run(1.0)

    # Compare at ONE geometry, not after separate runs.  Two runs diverge at rounding
    # level almost immediately, so packets taken after 60 steps differ for reasons that
    # have nothing to do with the bias -- the same trap as comparing trajectories.
    # 在同一构型上比较，而不是各自跑完之后。两次运行几乎立刻在舍入层面分开，因此跑 60 步后
    # 取得的力包差异与偏置无关——与此前比较轨迹掉进的是同一个坑。
    zero = run_at_kappa(bare["geometry"], 1e-300)

    failures = []
    for name, value in biased["dtypes"].items():
        if value != "float64":
            failures.append(f"{name} is {value}, expected float64")

    # kappa = 1e-300 is NOT "no bias": the wrapper still runs, still calls the pairs
    # provider, still enters the gradient graph, and its contribution is a denormal rather
    # than an exact zero.  The honest comparison for "adds nothing" is an unpacked
    # evaluator, which the CPU suite covers.  What this smoke can require is that a
    # denormal kappa does not move the forces beyond rounding.
    # kappa=1e-300 不等于"没有偏置"：包装层仍在运行、仍调 provider、仍进梯度图，贡献是次正规
    # 数而非精确零。"什么都没加"的诚实对照是不包装（CPU 套件已覆盖）。本冒烟只能要求：
    # 次正规 kappa 不把力改变到舍入之上。
    zero_gap = {
        "forces": float(np.max(np.abs(zero["forces"] - bare["packet_forces"]))),
        "virial": float(np.max(np.abs(zero["virial"] - bare["packet_virial"]))),
    }
    force_scale = float(np.max(np.abs(bare["packet_forces"])))
    virial_scale = float(np.max(np.abs(bare["packet_virial"])))
    scale = max(1.0, force_scale)
    # Absolute gaps are meaningless without the magnitude they are relative to: 3e-06 is
    # noise on a force of 1e+03 and a catastrophe on a force of 1e-06.
    # 绝对差离开了所比较的量级就没有意义：3e-06 在 1e+03 的力上是噪声，在 1e-06 上是灾难。
    # The tolerance is set by the model, not by float64.  The device measured a relative
    # gap of 3.0e-07 on both forces and virial -- the same value for quantities whose
    # magnitudes differ by 250x, which is the signature of a precision floor rather than
    # noise, and it sits at the float32 epsilon of the network's internal arithmetic.
    # The arrays are float64; the forces they carry are not.  Demanding 1e-12 here was
    # asking the model to be more precise than it is.
    # 容差由模型而非 float64 决定。设备上力与维里的相对差都是 3.0e-07——两个量级相差 250 倍
    # 却给出同一个相对值，这是精度底而非噪声的特征，且落在网络内部 float32 的 eps 上。
    # 数组是 float64，它们承载的力不是。在这里要求 1e-12 等于要求模型比它本身更精确。
    model_precision = 1e-6
    for name, magnitude in (("forces", force_scale), ("virial", virial_scale)):
        relative_gap = zero_gap[name] / max(magnitude, 1e-300)
        if not np.isfinite(relative_gap) or relative_gap > model_precision:
            failures.append(
                f"a denormal kappa changed {name} by {relative_gap:.3e} relative, "
                f"at a model-precision floor of {model_precision:.0e}"
            )

    if biased["bias_energy"] is None or biased["bias_energy"] <= 0.0:
        failures.append("the bias energy is not positive")
    if biased["final_cv"] is None:
        failures.append("the CV was not reported")
    elif biased["final_cv"] < 0.0:
        failures.append(f"the CV went negative: {biased['final_cv']}")
    # A large drift is reported, not failed: whether the window's target sits inside the
    # model's reachable CV range is a physics question for the caller, and failing on it
    # here would make the smoke turn green only for parameters that happen to be well
    # matched -- which is exactly the kind of accidental pass worth avoiding.
    # 大幅漂移只报告不判失败：target 是否落在模型可达的 CV 范围内属于调用方的物理判断；
    # 在这里判失败会让冒烟测试只在参数恰好匹配时才通过——正是应当避免的偶然通过。

    if not np.isfinite(biased["pressure_gpa"]):
        failures.append("the pressure is not finite")
    if not (0.0 < biased["volume"] < 1e6):
        failures.append(f"the volume is unreasonable: {biased['volume']}")

    drift = None
    if biased["initial_cv"] is not None and biased["final_cv"] is not None:
        drift = biased["final_cv"] - biased["initial_cv"]
    summary = {
        "ensemble": "fixed-box NVT",
        "force_backend": args.force_backend,
        "deterministic_torch": torch.are_deterministic_algorithms_enabled(),
        "biased_bzp_rejected": True,
        "cv_drift": drift,
        "beads": args.beads,
        "steps": args.steps,
        "dtypes": biased["dtypes"],
        "initial_cv": biased["initial_cv"],
        "final_cv": biased["final_cv"],
        "bias_energy_ev": biased["bias_energy"],
        "volume": biased["volume"],
        "pressure_gpa": biased["pressure_gpa"],
        "bare_pressure_gpa": bare["pressure_gpa"],
        "force_scale": force_scale,
        "virial_scale": virial_scale,
        "denormal_kappa_gap": zero_gap,
        "denormal_kappa_gap_relative": {
            "forces": zero_gap["forces"] / max(force_scale, 1e-300),
            "virial": zero_gap["virial"] / max(virial_scale, 1e-300),
        },
        "denormal_kappa_relative": zero_gap["forces"] / scale,
        "failures": failures,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if failures:
        print("CENTROID BIAS SMOKE FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("CENTROID BIAS SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
