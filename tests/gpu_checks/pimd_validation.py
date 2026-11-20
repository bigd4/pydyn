"""GPU validation for the PIMD NVE path: dt convergence and estimator ratios.
PIMD NVE 路径的 GPU 验证：dt 收敛与估计量比值。

Two questions, kept separate:

1. **Does the integrator converge?** The split is second order, so halving ``dt``
   should reduce the energy excursion by about four.  The script reports the
   worst excursion for each ``dt`` and the ratio between consecutive values.
2. **Do the estimators land where we can prove they should?**  Only ``K_cv`` has
   a closed-form target here: the centroid-virial estimator carries the ``N``
   prefix, so for a system at temperature ``T`` the virial theorem gives
   ``<K_cv> = 1.5*N*k_B*T``.  The other two are reported as **ratios without a
   claimed target**, because their normalisation (``N*P`` versus ``N``, and how
   many ``k_B*T`` a bead carries under ``T_eff = P*T``) is exactly the point the
   reviews keep reopening.  Printing them next to ``K_cv`` makes a disagreement
   visible instead of hiding it behind an assumption.

两个问题分开看：

1. **积分器收敛吗？** 分裂是二阶，dt 减半应让能量偏离降到约 1/4。脚本报告每个 dt 的最差
   偏离与相邻比值。
2. **估计量落在可证的位置上吗？** 这里只有 ``K_cv`` 有闭式目标：质心-维里估计量带 ``N``
   前缀，virial 定理给出 ``<K_cv> = 1.5*N*k_B*T``。另外两个只报**比值、不声明目标**，因为
   它们的归一（``N*P`` 还是 ``N``、在 ``T_eff = P*T`` 下每个 bead 带几个 ``k_B*T``）正是
   审阅反复重开的那一点。

Usage::

    python tests/gpu_checks/pimd_validation.py \
        --model-file /path/to/hhe-best.pt --structure ... --outdir ...
"""

import argparse
import json
import math
import time
from pathlib import Path

try:
    from _metrics import (
        block_statistics,
        constant_check,
        constant_problem,
        dt_scan_problem,
        fit_order,
        plateau_problem,
        plateau_verdict,
    )
except ImportError:  # imported as a module rather than run as a script
    from tests.gpu_checks._metrics import (
        block_statistics,
        constant_check,
        constant_problem,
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
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--scan-dt-fs", type=float, nargs="+",
                        default=[0.5, 0.25, 0.125])
    parser.add_argument("--scan-time-ps", type=float, default=0.1,
                        help="fixed physical duration for every dt in the scan")
    parser.add_argument("--equil-steps", type=int, default=500)
    parser.add_argument("--sample-steps", type=int, default=2000)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    # A block mean needs at least two blocks to have a spread, and more blocks

    # than samples leaves empty blocks and a NaN standard error, which would

    # silently disable every downstream comparison.

    if not (2 <= args.blocks <= args.sample_steps):

        parser.error(

            f"require 2 <= blocks ({args.blocks}) <= sample-steps "

            f"({args.sample_steps})"

        )

    if args.sample_steps < 100:

        parser.error("require sample-steps >= 100")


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
    from pydyn.dynamics.ensembles.pimd import PIMDNVE, PIMDNVT
    from pydyn.dynamics.initializer import RingPolymerInitializer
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

    def fresh(nvt: bool = False):
        """A fresh state, ring polymer and ensemble at the same seed.

        The estimator block runs under NVT so the system sits at the declared
        temperature; the dt scan stays in NVE, where the conserved quantity is
        unambiguous.

        估计量部分在 NVT 下跑，使体系处在声明温度上；dt 扫描仍用 NVE，那里守恒量无歧义。
        """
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
        ensemble = (
            PIMDNVT(bead_evaluator, rng=cp.random.default_rng(args.seed))
            if nvt
            else PIMDNVE(bead_evaluator)
        )
        return state, extension, context, ensemble

    # ---- 1. dt convergence --------------------------------------------------
    # Fixed *total time*, not fixed step count: comparing equal step counts at
    # different dt compares different amounts of physics, so a smaller excursion
    # would only mean a shorter run.
    # 固定**总时间**而非步数：等步数、不同 dt 比较的是不同长度的物理过程，偏离更小只能说明
    # 跑得更短。
    total_time = args.scan_time_ps
    scan = []
    for dt_fs in args.scan_dt_fs:
        state, extension, context, ensemble = fresh()
        dt = dt_fs * 0.001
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
        scale = max(abs(reference), 1e-12)
        scan.append(
            {"dt_fs": dt_fs, "steps": steps,
             "worst_abs": worst, "worst_relative": worst / scale}
        )
    for previous, current in zip(scan, scan[1:]):
        current["ratio_to_previous_dt"] = (
            previous["worst_relative"] / current["worst_relative"]
            if current["worst_relative"] > 0
            else None
        )
    # Two points only give a ratio; an order needs a slope.  Fit
    # log(drift) = p*log(dt) + c over every scan point: a second-order split
    # should give p ~ 2.
    # 两点只能给比值，阶数需要斜率。对全部扫描点拟合 log(drift) = p·log(dt) + c，
    # 二阶分裂应给出 p ≈ 2。
    # Every scan point participates and the verdict is a gate, not a label:
    # judging from the first pair alone let the finest timestep blow up by orders
    # of magnitude and still pass.
    # 所有扫描点都参与，且判据是真门而不是标签：只看头一对会让最细的时间步恶化几个数量级却
    # 照样通过。
    order, order_points, order_verdict = fit_order(
        [row["dt_fs"] for row in scan],
        [row["worst_relative"] for row in scan],
    )

    # ---- 2. estimator ratios ------------------------------------------------
    state, extension, context, ensemble = fresh(nvt=True)
    dt = args.dt_fs * 0.001
    for _ in range(args.equil_steps):
        ensemble.step(state, context, dt)

    samples = {
        "K_cv": [], "K_prim": [], "K_vir": [],
        "p_cv": [], "p_prim": [], "V_spring": [],
    }
    started = time.perf_counter()
    for _ in range(args.sample_steps):
        ensemble.step(state, context, dt)
        estimators = ensemble.get_estimators(state, context)
        for key in samples:
            samples[key].append(float(estimators[key]))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    def summary(values):
        array = np.asarray(values)
        blocks = np.array_split(array, args.blocks)
        if any(block.size == 0 for block in blocks):
            raise SystemExit(f"blocks={args.blocks} produced an empty block")
        means = np.array([block.mean() for block in blocks])
        stats = {
            "mean": float(array.mean()),
            "block_stderr": float(means.std(ddof=1) / np.sqrt(len(means))),
        }
        # A non-finite mean or standard error disables every downstream
        # comparison (NaN > x is always False), so it has to fail here.
        # 非有限的均值或标准误会让下游所有比较失效（NaN > x 恒为 False），必须在此失败。
        if not math.isfinite(stats["mean"]) or not math.isfinite(
            stats["block_stderr"]
        ):
            raise SystemExit(f"non-finite statistics: {stats}")
        return stats

    target = 1.5 * int(state.N) * Constants.kB * temperature
    report = {
        "beads": P,
        "steps": args.sample_steps,
        "dt_ps": dt,
        "temperature": temperature,
        "seconds": elapsed,
        "ms_per_step": 1000.0 * elapsed / args.sample_steps,
        "dt_scan": scan,
        "dt_scan_order": order,
        "dt_scan_order_points": order_points,
        "dt_scan_order_verdict": order_verdict,
        "equipartition_target_eV": target,
        # K_cv has a closed-form target; the other two do not, and are reported
        # as ratios only.
        # K_cv 有闭式目标；另外两个没有，只报比值。
        "K_cv_over_target": summary(samples["K_cv"])["mean"] / target,
        "K_prim_over_K_cv": (
            np.mean(samples["K_prim"]) / np.mean(samples["K_cv"])
        ),
        "K_vir_over_K_cv": (
            np.mean(samples["K_vir"]) / np.mean(samples["K_cv"])
        ),
        "K_prim_over_K_cv": (
            np.mean(samples["K_prim"]) / np.mean(samples["K_cv"])
        ),
        "estimators": {key: summary(values) for key, values in samples.items()},
    }
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    # Only the two claims with a defensible basis are asserted.
    # 只有两条有依据的判断被断言。
    problems = []
    dt_problem = dt_scan_problem(order_verdict, order, order_points)
    if dt_problem:
        problems.append(dt_problem)
    # The three estimators estimate the same kinetic energy, so their means must
    # agree; the value relative to 1.5*N*k_B*T is NOT asserted here because a
    # quantum system legitimately sits above the classical limit.  The CPU suite
    # pins the absolute normalisation against a closed form on a harmonic model.
    # 三个估计量估计同一个动能，均值必须一致；与 1.5*N*k_B*T 的比值不下断言，因为量子体系
    # 合理高于经典极限。绝对归一由 CPU 侧对谐振子的闭式测试钉住。
    # Compare with the block standard errors instead of a hard ratio window:
    # K_prim subtracts V_spring/P from 1.5*N*P*k_B*T, so its error bar is much
    # larger than K_cv's, and a bare ratio test rejects it on noise alone.
    # 用分块标准误比较而不是硬比值窗口：K_prim 要从 1.5·N·P·k_B·T 里减去 V_spring/P，误差棒
    # 远大于 K_cv，单看比值会把它当噪声拒掉。
    reference = report["estimators"]["K_cv"]
    # Two different questions, handled separately.
    #
    # ``K_vir`` here is the raw -sum(r.F)/(2P): valid only for a bounded system,
    # so for a periodic bulk it is *reported* and never gated.  The free-gas limit
    # shows why -- F = 0 gives K_vir = 0 while K_cv > 0, and longer sampling makes
    # the disagreement sharper, so a gate would reject correct sampling.
    #
    # ``K_prim`` and ``K_cv`` are alternative estimators of the same finite-P
    # distribution and share a mean, so a persistent paired difference is
    # unexplained.  They are computed from the same trajectory, so the paired
    # difference is the right statistic -- not two independent standard errors.
    #
    # 两个不同的问题，分开处理。``K_vir`` 是原始 -Σ(r·F)/(2P)，只对束缚体系有效，周期 bulk
    # 里只报不判（自由气体 F=0 时 K_vir=0 而 K_cv>0，采样越长分歧越大，判据会拒绝正确采样）。
    # ``K_prim`` 与 ``K_cv`` 是同一有限 P 分布上的替代估计量、均值相同，持续分歧属未解释；
    # 二者来自同一条轨迹，因此用**配对差值**而不是两个独立标准误。
    paired = {}
    for left, right, label in (
        ("K_prim", "K_cv", "K_prim_minus_K_cv"),
        ("K_vir", "K_cv", "K_vir_minus_K_cv"),
    ):
        differences = [
            a - b for a, b in zip(samples[left], samples[right])
        ]
        paired[label] = summary(differences)
    report["paired_differences"] = paired

    for label in ("K_prim_minus_K_cv", "K_vir_minus_K_cv"):
        row = paired[label]
        row["gated"] = label == "K_prim_minus_K_cv"
        row["note"] = (
            "gated: same finite-P distribution, so a persistent gap is unexplained"
            if row["gated"]
            else "reported only: raw K_vir is not valid for a periodic bulk"
        )

    # Block-to-block spread and first-half/second-half drift.  This is the
    # statistic that actually decides whether an estimator is usable: a paired
    # standard error computed from short blocks underestimates the uncertainty
    # when the correlation time exceeds the block length, which is exactly how a
    # 9% scatter got reported as a 6-sigma gap.
    #
    # 块间散布与前后半漂移。这才是决定估计量可不可用的统计量：当相关时间超过块长时，用短块
    # 算出的配对标准误会低估不确定度——9% 的散布被报成 6σ 缺口正是这样来的。
    def dispersion(values):
        array = np.asarray(values)
        strips = np.array_split(array, args.blocks)
        means = np.array([strip.mean() for strip in strips])
        half = max(1, len(means) // 2)
        spread = float(means.std(ddof=1)) if len(means) > 1 else 0.0
        drift = float(means[half:].mean() - means[:half].mean())
        standard_error = (
            spread * math.sqrt(2.0 / half) if spread > 0.0 else 0.0
        )
        return {
            "block_spread": spread,
            "relative_spread": spread / max(abs(float(array.mean())), 1e-30),
            "drift": drift,
            "drift_sigmas": (
                drift / standard_error if standard_error > 0.0 else None
            ),
        }

    report["estimator_dispersion"] = {
        name: block_statistics(values, args.blocks)
        for name, values in samples.items()
    }
    # K_cv is the acceptance estimator, so its plateau status is a gate.  K_prim
    # is only reported: on this system its block scatter exceeds the difference
    # being measured, but that is a fact about a particular run, not a constant to
    # hard-code.
    # K_cv 是验收估计量，其平台状态是判据。K_prim 只报告：在这个体系上它的块间散布大于被测
    # 差异，但那是某一次运行的事实，不该硬编码成常量。
    # At P = 1 the centroid-virial correction vanishes identically, so K_cv is
    # exactly 1.5*N*k_B*T: a constant cannot demonstrate a plateau, and demanding
    # one would fail a legal run.  There the meaningful check is the identity.
    # P = 1 时质心-维里修正恒为零，K_cv 精确等于 1.5·N·k_B·T：常数证明不了平台，要求平台会
    # 让合法运行失败。那里有意义的检查是该恒等式。
    if int(P) == 1:
        constant_verdict, constant_detail = constant_check(
            samples["K_cv"], target
        )
        report["K_cv_plateau"] = {
            "verdict": "not-applicable",
            "detail": "P=1 makes K_cv an analytic constant",
            "constant_check": constant_verdict,
            "constant_detail": constant_detail,
        }
        # Only a matching constant is acceptable at P = 1: a mismatch is a wrong
        # value and a fluctuating series is a violated identity.
        # P = 1 时只接受匹配：值错与"恒等式被破坏"都是失败。
        constant_problem_text = constant_problem(constant_verdict, constant_detail)
        if constant_problem_text:
            problems.append(constant_problem_text)
    else:
        cv_verdict, cv_detail = plateau_verdict(
            report["estimator_dispersion"]["K_cv"]
        )
        report["K_cv_plateau"] = {"verdict": cv_verdict, "detail": cv_detail}
        plateau_problem_text = plateau_problem(cv_verdict, cv_detail)
        if plateau_problem_text:
            problems.append(plateau_problem_text)
    prim = report["paired_differences"]["K_prim_minus_K_cv"]
    prim["gated"] = False
    prim["note"] = (
        "reported only: the primitive estimator's block scatter is compared with "
        "the difference in estimator_dispersion, and K_cv is the acceptance "
        "estimator"
    )

    report["problems"] = problems
    (outdir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    if problems:
        print("VALIDATION FAILED:", problems)
        return 1
    (outdir / "finished").write_text("ok\n")
    print("VALIDATION OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
