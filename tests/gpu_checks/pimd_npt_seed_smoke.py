"""Does the public seed control the NPT noise, independent of the global stream?
公开 seed 是否控制 NPT 噪声，且与全局流无关？

The review caught the NPT ensemble ignoring its ``seed`` argument entirely: both the
particle thermostat and the piston fell back to the global stream, so changing the
global seed changed the trajectory even with ``seed=`` fixed.  A second pass then
found the opposite defect -- one seed feeding both operators, correlating them.

This checks both properties on the device: same seed reproduces, and a different
global stream does not perturb it.

审阅发现 NPT 完全忽略 ``seed`` 参数：恒温器与活塞都落到全局流上，改全局种子会改变轨迹。
随后又发现相反方向的缺陷——同一个 seed 喂两个算子使它们相关。本脚本在设备上验这两条：
同 seed 可复现，且不同全局流不扰动它。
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
    parser.add_argument("--pressure-gpa", type=float, default=0.5)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--stat-equil", type=int, default=4000,
                        help="steps before sampling the piston statistics")
    parser.add_argument("--stat-samples", type=int, default=8000,
                        help="steps sampled for the piston statistics")
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=424242)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if (outdir / "finished").exists() or (outdir / "summary.json").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    import cupy as cp
    import torch
    import numpy as np
    from ase.io import read

    from pydyn import (
        ForceEvaluator, OptimizedMiaoForceModel, SimulationContext, State,
        TargetStress, VerletCudaNeighborList,
    )
    from pydyn.dynamics import (
        BeadForceEvaluator, PIMDNPT, RingPolymerInitializer, Simulation,
    )
    from pydyn.constants import Constants
    from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL
    from pydyn.state import RingPolymerExtension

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

    def run(global_seed):
        """Run the same configuration under a chosen global noise state."""
        cp.random.seed(global_seed)
        state = State().from_atoms(atoms)
        extension = RingPolymerExtension(
            P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
        )
        state.register_extension(extension)
        context = SimulationContext(
            target_temp=args.temperature,
            constraints=[],
            target_stress=TargetStress.constant(
                {"x": args.pressure_gpa, "y": args.pressure_gpa,
                 "z": args.pressure_gpa}, unit="GPa"
            ),
        )
        evaluator_bead = BeadForceEvaluator(
            evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(
            evaluator_bead, pressure=args.pressure_gpa, seed=args.seed
        )
        simulation = Simulation(
            state, context, args.dt_fs * 0.001,
            [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
            ensemble,
        )
        simulation.run(args.steps)
        return (
            cp.array(extension.bead_r, copy=True),
            cp.array(extension.bead_p, copy=True),
            float(ensemble.barostat.velocity),
        )

    # ---- joint statistics: each thermostat must sit at its own target --------
    # Independence of the streams is proven at the RNG level on the CPU; what only
    # the device can show is that both operators actually reach their stationary
    # variances in a real NPT run.
    # 流的独立性已在 CPU 上由 RNG 层面证明；只有设备能显示的是两个算子在一次真实 NPT 运行里
    # 是否各自达到稳态方差。
    def statistics():
        cp.random.seed(7)
        state = State().from_atoms(atoms)
        extension = RingPolymerExtension(
            P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
        )
        state.register_extension(extension)
        context = SimulationContext(
            target_temp=args.temperature,
            constraints=[],
            target_stress=TargetStress.constant(
                {"x": args.pressure_gpa, "y": args.pressure_gpa,
                 "z": args.pressure_gpa}, unit="GPa"
            ),
        )
        evaluator_bead = BeadForceEvaluator(
            evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)
        )
        ensemble = PIMDNPT(
            evaluator_bead, pressure=args.pressure_gpa, seed=args.seed
        )
        simulation = Simulation(
            state, context, args.dt_fs * 0.001,
            [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
            ensemble,
        )
        simulation.run(args.stat_equil)
        velocities, kinetic = [], []
        for _ in range(args.stat_samples):
            simulation.step()
            velocities.append(float(ensemble.barostat.velocity))
            kinetic.append(float(ensemble.get_estimators(state, context)["K_cv"]))
        return ensemble, np.array(velocities), np.array(kinetic)

    ensemble_stats, velocities, kinetic = statistics()
    mass = float(ensemble_stats.barostat.mass)
    target_variance = (
        Constants.kB * (args.beads * args.temperature) * Constants.e_to_mv2 / mass
    )
    measured_variance = float(np.var(velocities, ddof=1))
    ratio = measured_variance / target_variance
    kinetic_target = 1.5 * int(atoms.get_global_number_of_atoms()) * Constants.kB * args.temperature
    kinetic_ratio = float(kinetic.mean()) / kinetic_target

    first = run(1)
    second = run(999)          # different global stream, same public seed
    gaps = [
        float(cp.max(cp.abs(first[index] - second[index])))
        / max(float(cp.max(cp.abs(first[index]))), 1e-30)
        for index in (0, 1)
    ]
    piston_scale = max(abs(first[2]), abs(second[2]), 1e-30)
    piston_gap = abs(first[2] - second[2]) / piston_scale

    failures = []
    if gaps[0] > 1e-6:
        failures.append(f"positions depend on the global stream: {gaps[0]:.2e}")
    if gaps[1] > 1e-6:
        failures.append(f"momenta depend on the global stream: {gaps[1]:.2e}")
    if piston_gap > 1e-6:
        failures.append(
            f"the piston velocity depends on the global stream: relative "
            f"{piston_gap:.2e}"
        )

    # ``T_sample / tau_p`` is a *heuristic* for how many independent samples exist,
    # not a measurement: the volume and acoustic modes that couple to the piston can
    # decorrelate more slowly.  It is used only to decide whether a variance ratio is
    # worth asserting at all, and it is reported under a name that says so.
    # ``T_sample / tau_p`` 只是独立样本数的**启发式**估计，不是实测：与活塞耦合的体积与声学
    # 模式可能退相关更慢。它只用来决定方差比值是否值得断言，并在报告里以说明这一点的名字出现。
    independent = (args.stat_samples * args.dt_fs * 1e-3) / max(
        float(getattr(ensemble_stats.barostat, "tau_p", 0.5)), 1e-12
    )
    variance_status = "reported_only"
    if independent >= 20.0:
        variance_status = "pass" if 0.5 < ratio < 2.0 else "insufficient"
        if variance_status != "pass":
            failures.append(
                f"the piston velocity variance is {ratio:.2f} times its target over "
                f"{independent:.0f} independent samples"
            )
    else:
        variance_status = "insufficient_samples"
    # A magnitude guard, not a stationarity test.  ``K_cv`` is the centroid-virial
    # kinetic estimator; asserting it lands in a broad band says the run did not
    # blow up.  It is NOT the particle thermostat's momentum variance, and this
    # check therefore cannot claim that both thermostats reached their stationary
    # variances -- certifying that needs the mode momentum covariance or a controlled
    # analytic model.
    # 这是量级护栏，不是稳态检验。``K_cv`` 是质心-维里动能估计量；断言它落在宽区间只说明运行
    # 没有崩掉。它**不是**粒子热浴的动量方差，因此本检查不能声称"两个热浴都达到了稳态方差"——
    # 那需要模动量协方差或受控解析模型。
    if not (0.5 < kinetic_ratio < 5.0):
        failures.append(
            f"K_cv / (1.5 N k_B T) = {kinetic_ratio:.2f} is outside a plausible "
            "magnitude range"
        )

    report = {
        "piston_variance": measured_variance,
        "piston_variance_target": target_variance,
        "piston_variance_ratio": ratio,
        "piston_independent_samples_heuristic": independent,
        "piston_variance_status": variance_status,
        "K_cv_over_target_magnitude_only": kinetic_ratio,
        "beads": args.beads,
        "steps": args.steps,
        "position_gap_relative": gaps[0],
        "momentum_gap_relative": gaps[1],
        "piston_velocity_gap": piston_gap,
        "failures": failures,
    }
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if failures:
        print("NPT SEED SMOKE FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("NPT SEED SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
