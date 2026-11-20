"""Path-integral MD through the standard Simulation interface.
通过标准 Simulation 接口运行路径积分分子动力学。

Three ensembles are available: ``nve``, ``nvt`` (PILE-L Langevin) and ``npt``
(isotropic BZP).  Everything below uses the public API only -- no private helpers,
no manual centroid bookkeeping and no test fixtures.

提供三种系综：``nve``、``nvt``（PILE-L Langevin）与 ``npt``（各向同性 BZP）。
以下全部使用公开 API——不涉及私有函数、不手工同步质心、不依赖测试夹具。

**Units** are PyDyn's: Angstrom, atomic mass units, picoseconds, electronvolts.
``--dt-fs`` is given in femtoseconds and converted internally.

**单位**沿用 PyDyn：Å、amu、ps、eV。``--dt-fs`` 以 fs 给出，内部换算。

**Supported range** — anything outside this is not covered by the tests:

- coupling is ``rpmd`` only (``RingPolymerExtension`` rejects others);
- ``npt`` is isotropic; anisotropic and triclinic cells are not implemented;
- any ``P >= 1`` is accepted, including odd values;
- constraints: only ``RemoveCOMMomentum``-style mode-0 momentum projections, and a
  configuration carrying anything else is refused before the state is written.

**支持范围**——超出以下范围的情形未被测试覆盖：仅 ``rpmd`` 耦合；``npt`` 只支持各向同性；
``P >= 1``（含奇数值）；约束仅支持模 0 动量投影，其余配置在写入状态前即被拒绝。

**Choosing a timestep** is the user's call, deliberately: the engine reports no
recommended dt and applies no threshold.  The relevant scale is the fastest ring
mode, ``omega_max = 2*P/(beta*hbar)``, so raising ``P`` at fixed ``dt`` degrades the
integration.  In measured runs on the H-He HotPP model, ``K_cv`` moved by 1.86%
between ``omega_max*dt = 0.31`` and ``0.08`` while the energy drift scan still
looked second order -- energy conservation passing is not proof that an observable
is converged.

**步长由用户决定**：引擎不推荐 dt、也不设阈值。相关尺度是最快环模
``omega_max = 2P/(beta*hbar)``，因此固定 dt 增大 P 会降低积分精度。实测该 HotPP 模型上
``omega_max*dt`` 从 0.31 降到 0.08 时 ``K_cv`` 变化 1.86%，而能量漂移扫描仍呈二阶——
能量守恒通过不代表观测量已收敛。

Example / 示例::

    python examples/dynamics/pimd-nvt-npt/run.py --structure water.xyz --model model.pt \\
        --ensemble nvt --beads 8 --temperature 300 --dt-fs 0.5 --steps 2000
"""

import argparse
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
from pydyn.constants import Constants
from pydyn.dynamics import (
    BeadForceEvaluator,
    PIMDNPT,
    PIMDNVE,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


def build_ensemble(kind, evaluator, args):
    """Return the ensemble for ``kind`` through the public classes.
    用公开类返回 ``kind`` 对应的系综。
    """
    properties = (FORCES, POTENTIAL_ENERGY, VIRIAL)
    bead_evaluator = BeadForceEvaluator(evaluator, properties)
    if kind == "nve":
        return PIMDNVE(bead_evaluator)
    if kind == "nvt":
        return PIMDNVT(
            # seed= (not rng=) so this example matches the resumable path: a seeded
            # operator records (seed, stream, draws) and can be restored; an opaque
            # generator cannot, and capture_simulation would refuse it.
            # 用 seed= 而非 rng=，使示例与可续跑路径一致：带种子的算子记录
            # (seed, stream, draws)，可恢复；不透明生成器不行，capture_simulation 会拒绝它。
            bead_evaluator, tau=args.tau, seed=args.seed
        )
    return PIMDNPT(
        bead_evaluator,
        pressure=args.pressure_gpa,
        tau_p=args.tau_p,
        tau_t=args.tau,
        # Same reason as the NVT branch: both NPT noise streams must be seeded for a
        # checkpoint to be restorable.
        # 与 NVT 分支同理：NPT 的两条噪声流都必须带种子，检查点才可恢复。
        seed=args.seed,
    )


#: Recording a scalar series alongside the run, so the numbers can be re-judged later
#: without re-running anything.  The estimator names are the keys of
#: ``ensemble.get_estimators(...)``; ``K_cv`` and ``PE`` are the physical quantities and
#: ``p_cv`` is the pressure.
#: 边跑边记录标量序列，日后不必重跑就能复判。字段名取自 ``get_estimators(...)`` 的键；
#: ``K_cv`` 与 ``PE`` 是物理量，``p_cv`` 是压力。
#:
#:     recorder = ScalarRecorder(fields=("K_cv", "potential_energy", "p_cv"))
#:
#:     def sample(simulation):
#:         values = ensemble.get_estimators(simulation.state, simulation.context)
#:         # The estimator calls it ``PE``; the recorder calls it ``potential_energy``.
#:         # 估计量里叫 ``PE``，记录器里叫 ``potential_energy``。
#:         recorder.record(simulation.step_count, simulation.time,
#:                         {"K_cv": values["K_cv"],
#:                          "potential_energy": values["PE"],
#:                          "p_cv": values["p_cv"]})
#:
#:     simulation.attach(sample, interval=100)        # every 100 steps
#:     simulation.run(steps)
#:     recorder.flush(outdir / "series", identity)    # may be called repeatedly
#:     recorder.save(outdir / "series", identity)     # once, at the end
#:
#: ``flush`` may be called repeatedly by the same run, so a job that is cancelled
#: midway still leaves a readable prefix; only ``save`` writes the completion marker.
#: Each resumed stage writes a new directory -- this is a recording, not an appendable
#: database.
#: ``flush`` 可由同一运行重复调用，因此中途取消的作业仍留下可读的前缀；只有 ``save`` 写完成
#: 标记。每次续跑开新的目录——这是记录，不是可追加的数据库。
#:
#: A driver that carries an observer is **not** usable with the checkpoint API: the
#: observer's own history is not captured, so ``restore_simulation_checkpoint`` refuses
#: it.  Record in a separate run, or accept that a recorded run is not resumable.
#: 带 observer 的 driver **不能**用于检查点 API：observer 自身的历史不被采集，恢复会拒绝。
#: 要么把记录放在独立运行里，要么接受"被记录的运行不可续跑"。


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True,
                        help="starting structure readable by ASE / 初始结构")
    parser.add_argument("--model-file", required=True,
                        help="eager HotPP checkpoint / HotPP 权重")
    parser.add_argument("--ensemble", choices=("nve", "nvt", "npt"),
                        default="nvt")
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--pressure-gpa", type=float, default=0.0)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--tau", type=float, default=0.1,
                        help="centroid thermostat time in ps / 质心恒温时间")
    parser.add_argument("--tau-p", type=float, default=0.5,
                        help="barostat time in ps / 恒压器时间")
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.beads < 1 or args.steps < 1 or args.dt_fs <= 0.0:
        parser.error("require beads >= 1, steps >= 1 and dt-fs > 0")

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
    ensemble = build_ensemble(args.ensemble, evaluator, args)

    simulation = Simulation(
        state, context, args.dt_fs * 0.001,
        [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
        ensemble,
    )
    simulation.run(args.steps)

    estimators = ensemble.get_estimators(state, context)
    target = 1.5 * int(state.N) * Constants.kB * args.temperature
    print(f"ensemble         : {args.ensemble}")
    print(f"beads            : {args.beads}")
    print(f"dt (fs)          : {args.dt_fs}")
    # omega_max = 2*P/(beta*hbar); reported as a fact about this run, never as a
    # recommended value.  omega_max = 2·P/(βℏ)；作为本次运行的事实报告，不作为推荐值。
    omega_max = 2.0 * args.beads * Constants.kB * args.temperature / Constants.hbar
    print(f"omega_max*dt     : {omega_max * args.dt_fs * 1e-3:.4f}   (dimensionless)")
    print(f"K_cv (eV)        : {float(estimators['K_cv']):.6f}   "
          f"(1.5*N*k_B*T = {target:.6f})")
    # K_prim is the primitive estimator: unbiased but high variance, and it can go
    # negative when the ring spreads wider than the free-ring expectation, which a
    # real anharmonic potential readily does.  K_cv is the recommended output.
    # K_prim 是原始估计量：无偏但方差大，且当环铺得比自由环期望更宽时可以取负值——真实的
    # 非谐势很容易如此。推荐输出是 K_cv。
    print(f"K_prim (eV)      : {float(estimators['K_prim']):.6f}   "
          f"(primitive; high variance, may be negative -- prefer K_cv)")
    print(f"p_cv (GPa)       : {float(estimators['p_cv']):.6f}")
    print(f"V_spring (eV)    : {float(estimators['V_spring']):.6f}")
    print(f"volume (A^3)     : {float(state.volume):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
