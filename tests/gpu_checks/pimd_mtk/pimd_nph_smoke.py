"""Device check for PIMD NPH: does the extended enthalpy stay put?

For a ring polymer the conserved quantity is the extended Hamiltonian of the ring plus
the barostat terms.  There is no particle thermostat, so nothing removes energy and the
only acceptable behaviour is a bounded uncertainty with no systematic drift.

环聚合物的守恒量是环的扩展哈密顿量加恒压器项。没有粒子恒温器，因此没有东西带走能量，唯一
可接受的行为是有界涨落且无系统性漂移。

The judgement is on the systematic part (first half against second half).  A range over a
few hundred samples is routinely 4-5 standard deviations, so using it as "drift" reads
ordinary sampling noise as an energy leak -- a mistake already made once on the classical
side.
判据针对系统性部分（前半对后半）。几百个样本的极差常是 4-5 个标准差，拿它当"漂移"会把正常
采样噪声读成能量泄漏——经典侧已经犯过一次。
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
    parser.add_argument("--beads", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--pressure-gpa", type=float, default=2.0)
    parser.add_argument("--dt-fs", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=400)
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

    def run(steps):
        cp.random.seed(args.seed)
        state = pydyn_state.State().from_atoms(atoms)
        state.register_extension(
            RingPolymerExtension(
                P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
            )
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
        neighbor = VerletCudaNeighborList(
            n_atoms, args.max_neighbors, float(model.cutoff), skin=args.skin
        )
        provider = OptimizedMiaoForceModel(
            neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
        )
        # The ring-polymer ensemble requires a bead evaluator that declares the potential
        # energy: it needs PE to define the conserved quantity.  A plain ForceEvaluator
        # carries no such declaration, so PIMD refuses it -- correctly.
        # 环聚合物系综要求 bead 求值器声明势能：守恒量需要 PE。普通 ForceEvaluator 没有该
        # 声明，PIMD 因此拒绝——这是对的。
        # The evaluator adapts the provider (it supplies validate_properties); wrapping
        # the raw provider instead fails because providers expose only a private
        # ``_validate_properties``.
        # 求值器负责适配 provider（它提供 validate_properties）；直接包原始 provider 会失败，
        # 因为 provider 只有私有的 ``_validate_properties``。
        bead_evaluator = BeadForceEvaluator(
            ForceEvaluator.from_model(provider),
            (FORCES, POTENTIAL_ENERGY, VIRIAL),
        )
        ensemble = PIMDMTKNPH(
            bead_evaluator,
            BarostatConfig.aniso(args.tau_p),
            tau_t=0.1,
            seed=args.seed,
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

        # Pressure and volume at the starting configuration: they separate "the barostat
        # is wrong" from "the starting cell is far from equilibrium", which the drift
        # alone cannot distinguish.
        # 初始构型的压力与体积：用以区分"恒压器错了"与"初始盒子离平衡太远"，单看漂移无法分辨。
        initial_pressure_gpa = float(ensemble.get_pressure(state, context))
        initial_volume = float(host(state.volume).reshape(()))

        enthalpies = []
        volumes = []
        for _ in range(steps):
            simulation.step()
            resolved = context.resolve(
                step=simulation.step_count, time=float(simulation.time)
            )
            value = ensemble.get_conserved_energy(state, resolved)
            if value is None:
                raise SystemExit(
                    "the conserved enthalpy is None; a static target stress is required"
                )
            enthalpies.append(float(value))
            volumes.append(float(host(state.volume).reshape(())))

        return {
            "initial_pressure_gpa": initial_pressure_gpa,
            "initial_volume": initial_volume,
            "enthalpies": enthalpies,
            "volumes": volumes,
            "has_thermostat_extension": state.has_extension("nh_thermostat"),
        }

    result = run(args.steps)
    values = np.asarray(result["enthalpies"])
    volumes = np.asarray(result["volumes"])
    half = max(1, len(values) // 2)
    scale = max(1.0, abs(float(values.mean())))
    systematic = abs(float(values[half:].mean() - values[:half].mean())) / scale
    spread = float(values.std(ddof=1)) / scale

    failures = []
    if systematic > 5e-3:
        failures.append(
            f"systematic enthalpy drift {systematic:.3e} relative "
            f"(first half {values[:half].mean():.6f}, second {values[half:].mean():.6f})"
        )
    if not np.all(np.isfinite(values)):
        failures.append("non-finite enthalpy")
    if np.allclose(volumes, volumes[0]):
        failures.append("the cell never moved")

    summary = {
        "initial_pressure_gpa": result["initial_pressure_gpa"],
        "initial_volume": result["initial_volume"],
        "steps": args.steps,
        "beads": args.beads,
        "enthalpy_systematic_drift_relative": systematic,
        "enthalpy_spread_relative": spread,
        "enthalpy_range": float(values.max() - values.min()),
        "cell_moved": bool(not np.allclose(volumes, volumes[0])),
        "volume_first": float(volumes[0]),
        "volume_last": float(volumes[-1]),
        "failures": failures,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if failures:
        print("PIMD NPH SMOKE FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("PIMD NPH SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
