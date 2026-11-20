"""GPU smoke test for the path-integral MD path (compute node only).
路径积分 MD 路径的 GPU 冒烟测试（只能在计算节点跑）。

This is the first real-device check of the whole PIMD stack: CuPy arrays, a real
HotPP provider reached through the generic ``ForceEvaluator`` route, bead-owned
force packets, and the integration loop.  It is deliberately a *smoke* test --
it answers "does it run and conserve energy", not "are the ensemble averages
correct"; the latter needs longer runs and is a separate acceptance step.

这是整个 PIMD 栈第一次在真实设备上检查：CuPy 数组、经 generic ``ForceEvaluator`` 路由的
真实 HotPP provider、归力包所有的力数据，以及积分循环。它刻意只是**冒烟**——回答"能不能跑、
能量守不守恒"，不回答"集合平均对不对"；后者需要更长的运行，是另一个验收步骤。

Checks / 检查项:

1. every sampled array stays finite, checked every ``--sample-every`` steps;
2. the extended Hamiltonian drifts by less than ``--max-drift``;
3. the bead force packet is evaluated exactly ``P`` times per step.  The reuse is
   **between** steps -- the last kick of one step and the first kick of the next
   see the same geometry -- while the two kicks inside a step are separated by
   the free propagation and do not share;
4. the conserved energy recomputed **independently** in bead space agrees with
   the ensemble's own value, so the reported number is not self-certified;
5. wall time per step, measured with an explicit ``torch.cuda.synchronize()``.

The last point matters: the design review asked for an independent bead-space
recomputation rather than trusting ``get_conserved_energy`` alone.

Usage / 用法::

    python tests/gpu_checks/pimd_smoke.py \
        --model-file /path/to/hhe-best.pt \
        --structure examples/dynamics/ti-hotpp-ufm-window/hydrogen216.lammps-data \
        --beads 8 --dt-fs 0.5 --steps 200 --outdir /path/to/out

The script writes ``finished`` on success and exits non-zero otherwise.
"""

import argparse
import json
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True,
                        help="eager HotPP checkpoint (kept outside git)")
    parser.add_argument("--structure", required=True,
                        help="starting structure readable by ASE")
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--max-drift", type=float, default=5e-3,
                        help="allowed relative drift of the extended Hamiltonian")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--sample-every", type=int, default=10,
                        help="record energy and finiteness every N steps")
    parser.add_argument("--samples", type=int, default=0,
                        help="extra sampled estimators to report (0 = skip)")
    args = parser.parse_args()

    if args.beads < 1 or args.steps < 1 or args.dt_fs <= 0:
        parser.error("require beads >= 1, steps >= 1 and dt-fs > 0")

    outdir = Path(args.outdir)
    # A reused directory can leave an old ``finished`` marker behind, so a later
    # failing run would still look complete to anything collecting results by
    # that marker.  Refuse to reuse instead of deleting someone else's output.
    # 复用目录会留下旧的 ``finished``：之后失败的运行在按标记收集结果的流程里仍显示完成。
    # 因此拒绝复用，而不是删掉别人的输出。
    if (outdir / "finished").exists() or (outdir / "summary.json").exists():
        parser.error(
            f"{outdir} already holds a run; use a fresh --outdir"
        )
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
    from pydyn.dynamics.ensembles.pimd import PIMDNVE
    from pydyn.dynamics.initializer import RingPolymerInitializer
    from pydyn.dynamics.ringpolymer import (
        bead_to_mode,
        build_mode_matrix,
        spring_energy,
    )
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import RingPolymerExtension

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp.random.seed(args.seed)

    # ---- system and provider ------------------------------------------------
    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    state = State().from_atoms(read(args.structure))
    neighbor = VerletCudaNeighborList(
        state.N, 64, float(model.cutoff), skin=args.skin
    )
    provider = OptimizedMiaoForceModel(
        neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
    )
    evaluator = ForceEvaluator.from_model(provider)

    # ---- ring polymer -------------------------------------------------------
    P = args.beads
    extension = RingPolymerExtension(
        P=P, T_ref=args.temperature, nm_factor=cp.ones(P)
    )
    state.register_extension(extension)
    context = SimulationContext(target_temp=args.temperature, constraints=[])
    RingPolymerInitializer(rng=cp.random.default_rng(args.seed)).initialize(
        state, context
    )

    bead_evaluator = BeadForceEvaluator(
        evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)
    )
    ensemble = PIMDNVE(bead_evaluator)

    # ---- integration --------------------------------------------------------
    dt = args.dt_fs * 0.001

    # t = 0 must be recorded: sampling only after the first step hides the
    # initial jump, and a one-step run would report zero drift by construction.
    # t = 0 必须记录：只在第一步之后采样会掩盖初始跃迁，单步运行会构造性给出零漂移。
    energies = [(0, ensemble.get_conserved_energy(state, context))]
    nonfinite_samples = []
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        ensemble.step(state, context, dt)
        if step % args.sample_every == 0 or step == args.steps:
            energies.append(
                (step, ensemble.get_conserved_energy(state, context))
            )
            for name, value in (
                ("bead_r", extension.bead_r),
                ("bead_p", extension.bead_p),
                ("state_p", state.p),
            ):
                if not bool(cp.isfinite(value).all()):
                    nonfinite_samples.append([step, name])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    # ---- independent bead-space recomputation -------------------------------
    # The spring term is evaluated from the ring *differences* rather than from
    # the mode decomposition:
    #
    #     V_spring = 1/2 * (P/(beta*hbar))^2 * sum_i m_i sum_b (x_b - x_{b+1})^2
    #
    # That is algebraically the same as sum_k 1/2 m omega_k^2 q_k^2 but takes a
    # completely different route, so it catches mistakes in the transform, the
    # lambda pairing or the spring prefactor.  Reusing the mode helper here would
    # only prove that two code paths agree with each other.
    #
    # 弹簧项改用环邻接差分而不是模分解求值：与 sum_k 1/2 m omega^2 q^2 代数等价但路径
    # 完全不同，能抓出模变换、lambda 配对或弹簧前缀的错误。复用模空间的 helper 只能证明
    # 两条代码路径互相一致。
    temperature = args.temperature
    packet = bead_evaluator.compute(state, context)
    kinetic = (
        0.5 * cp.sum(extension.bead_p**2 / state.m[None, :, None])
        * Constants.mv2_to_e
    )
    potential = cp.sum(packet.energy)

    beta = 1.0 / (Constants.kB * temperature)
    prefactor = (P / (beta * Constants.hbar)) ** 2
    difference = extension.bead_r - cp.roll(extension.bead_r, -1, axis=0)
    springs_difference = (
        0.5
        * prefactor
        * cp.sum(state.m[None, :, None] * difference**2)
        * Constants.mv2_to_e
    )
    # Keep the mode-space value too, so a disagreement between the two algebraic
    # routes is visible in the report instead of being hidden by one number.
    # 同时保留模空间的值，使两条代数路径的不一致出现在报告里而不是被一个数字掩盖。
    springs_modes = spring_energy(
        bead_to_mode(extension.bead_r, build_mode_matrix(P, xp=cp)),
        P, temperature, state.m, xp=cp,
    )
    independent = float(kinetic + potential + springs_difference)
    reported = float(ensemble.get_conserved_energy(state, context))

    # ---- checks -------------------------------------------------------------
    arrays = {
        "bead_r": extension.bead_r,
        "bead_p": extension.bead_p,
        "state_r": state.r,
        "state_p": state.p,
        "forces": packet.forces,
        "energy": packet.energy,
        "virial": packet.virial,
    }
    nonfinite = [name for name, value in arrays.items()
                 if not bool(cp.isfinite(value).all())]

    initial = energies[0][1]
    last = energies[-1][1]
    drift = abs(last - initial) / max(abs(initial), 1e-12)
    # The split's energy error oscillates, so endpoint agreement alone does not
    # show stability; report the worst excursion as well.
    # 分裂的能量误差会振荡，端点接近不足以说明稳定；同时报告最差偏离。
    max_rel_dev = max(
        abs(value - initial) for _, value in energies
    ) / max(abs(initial), 1e-12)

    expected_evaluations = (args.steps + 1) * P
    summary = {
        "model_file": str(args.model_file),
        "structure": str(args.structure),
        "beads": P,
        "dt_ps": dt,
        "steps": args.steps,
        "temperature": temperature,
        "seconds": elapsed,
        "ms_per_step": 1000.0 * elapsed / args.steps,
        "energy_initial": initial,
        "energy_last": last,
        "relative_drift": drift,
        "max_relative_deviation": max_rel_dev,
        "energy_samples": [list(item) for item in energies],
        "conserved_independent": independent,
        "conserved_reported": reported,
        "conserved_abs_diff": abs(independent - reported),
        "spring_difference": float(springs_difference),
        "spring_modes": float(springs_modes),
        "spring_route_diff": abs(
            float(springs_difference) - float(springs_modes)
        ),
        "provider_calls": int(bead_evaluator.evaluations),
        "provider_calls_expected": expected_evaluations,
        "nonfinite": nonfinite,
        "nonfinite_samples": nonfinite_samples,
    }

    failures = []
    if nonfinite:
        failures.append(f"non-finite arrays: {nonfinite}")
    if len(energies) < 2 or energies[0][0] != 0:
        failures.append("energy record must contain t=0 and a later sample")
    if nonfinite_samples:
        failures.append(f"non-finite arrays at {nonfinite_samples}")
    if max_rel_dev > args.max_drift:
        failures.append(
            f"relative energy drift {drift:.3e} exceeds {args.max_drift:.1e}"
        )
    if abs(float(springs_difference) - float(springs_modes)) > 1e-8 * max(
        abs(float(springs_modes)), 1.0
    ):
        failures.append(
            "the two algebraic routes for the spring energy disagree: "
            f"{float(springs_difference)!r} vs {float(springs_modes)!r}"
        )
    if abs(independent - reported) > 1e-8 * max(abs(independent), 1.0):
        failures.append(
            "independent conserved energy disagrees with the ensemble value: "
            f"{independent!r} vs {reported!r}"
        )
    # Both kicks of a step share one evaluation, so the count is (steps+1)*P.
    if int(bead_evaluator.evaluations) != expected_evaluations:
        failures.append(
            f"force evaluations {bead_evaluator.evaluations} != "
            f"{expected_evaluations}"
        )

    summary["failures"] = failures
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))

    if failures:
        print("SMOKE FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
