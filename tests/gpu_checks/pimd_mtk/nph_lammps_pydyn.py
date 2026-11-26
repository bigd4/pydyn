"""pydyn side of the NPH-versus-LAMMPS comparison.

Runs the same 200-atom argon system with the same LJ parameters as the LAMMPS input, and
writes the conserved enthalpy, temperature, volume and pressure so the two runs can be
compared on their distributions.

与 LAMMPS 输入相同的 200 原子氩体系、相同 LJ 参数，输出守恒焓、温度、体积与压力，供两次运行
按分布对照。
"""

import argparse
import json
from pathlib import Path

import numpy as np

from pydyn import ForceEvaluator, SimulationContext, state as pydyn_state
from pydyn.context import TargetStress
from pydyn.dynamics import MaxwellBoltzmannDistribution, MTTKNPH, Simulation
from pydyn.dynamics.ensembles.barostat import BarostatConfig

from .lj_provider import LennardJones


def host(array):
    """Explicit device-to-host copy. / 显式的设备到主机拷贝。"""
    if hasattr(array, "get") and not isinstance(array, np.ndarray):
        array = array.get()
    return np.asarray(array)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True, help="LAMMPS data file")
    parser.add_argument("--temperature", type=float, default=113.15)
    parser.add_argument("--pressure-gpa", type=float, default=0.01)
    parser.add_argument("--dt-ps", type=float, default=0.002)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--tau-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=49284)
    parser.add_argument("--sample-every", type=int, default=100)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    from ase.io import read

    outdir = Path(args.outdir)
    if (outdir / "pydyn.json").exists():
        parser.error(f"{outdir} already holds a pydyn run")
    outdir.mkdir(parents=True, exist_ok=True)

    atoms = read(args.structure, format="lammps-data")
    # No ``use_backend("numpy")`` here: the classical MTK path runs through CuPy by
    # design (its barostat operators call cp directly), so forcing the NumPy backend makes
    # a gufunc reject the state arrays.  The provider adapts to whichever backend the
    # state uses; the state itself must be on the one the ensemble expects.
    # 此处不加 ``use_backend("numpy")``：经典 MTK 路径按设计走 CuPy（其恒压器算子直接调 cp），
    # 强制 NumPy 后端会让 gufunc 拒绝状态数组。provider 会适配状态所用的后端；而状态本身必须
    # 在系综期望的那个后端上。
    if True:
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
        ensemble = MTTKNPH(
            BarostatConfig.iso(args.tau_p),
            ForceEvaluator.from_model(LennardJones()),
        )
        # LAMMPS side runs ``velocity create 113.15``; without the matching initializer
        # here the run starts from zero momenta, so the two comparisons begin from
        # different states and the pressure starts at zero instead of the target.
        # LAMMPS 侧执行了 ``velocity create 113.15``；此处若不配对应的初始化器，运行会从零
        # 动量起步，两次对照便从不同状态出发，压力也从中零开始而非目标值。
        initializer = [MaxwellBoltzmannDistribution(target_temp=args.temperature)]
        simulation = Simulation(state, context, args.dt_ps, initializer, ensemble)
        simulation.initialize()

        # Report the pressure at the initial configuration.  Volume and kinetic energy
        # already match LAMMPS there, so a disagreement isolates the virial term.
        # 报告初始构型的压力。体积与动能在该构型上已与 LAMMPS 一致，因此不一致只能来自维里项。
        initial_pressure = float(host(ensemble.get_pressure(state, context)))
        print(f"initial pressure : {initial_pressure:.4f} GPa "
              f"({initial_pressure * 10000:.1f} bar)")
        print(f"initial volume   : {float(host(state.volume).reshape(())):.1f} A^3")

        rows = []
        for step in range(1, args.steps + 1):
            simulation.step()
            if step > 12 and step % args.sample_every:
                continue
            resolved = context.resolve(step=simulation.step_count,
                                       time=float(simulation.time))
            enthalpy = ensemble.get_conserved_energy(state, resolved)
            volume = float(host(state.volume).reshape(()))
            bar = state.get_extension("mttk_barostat", required=True)
            rows.append(
                {
                    "box_p": [float(host(bar.box_p)[i]) for i in range(len(bar.components))],
                    "kinetic_energy": float(host(state.kinetic_energy).reshape(())),
                    "step": simulation.step_count,
                    "time_ps": float(simulation.time),
                    "enthalpy_ev": float(enthalpy),
                    "volume_a3": volume,
                }
            )

        values = np.asarray([r["enthalpy_ev"] for r in rows])
        half = max(1, len(values) // 2)
        # Same reading as the LAMMPS side: the systematic part is the half-window mean
        # difference; the range is dominated by sampling noise and is reported, not judged.
        # 与 LAMMPS 侧相同的读法：系统性部分是前后半均值差；极差被采样噪声主导，只报告不判定。
        systematic = abs(float(values[half:].mean() - values[:half].mean()))
        scale = max(1.0, abs(float(values.mean())))
        console = {
            "steps": args.steps,
            "enthalpy_systematic_drift": systematic,
            "enthalpy_systematic_drift_relative": systematic / scale,
            "enthalpy_spread_relative": float(values.std(ddof=1)) / scale,
            "dt_ps": args.dt_ps,
            "temperature_target": args.temperature,
            "pressure_gpa": args.pressure_gpa,
            "samples": len(rows),
            "enthalpy_first": rows[0]["enthalpy_ev"],
            "enthalpy_last": rows[-1]["enthalpy_ev"],
            "enthalpy_range": float(values.max() - values.min()),
            "volume_mean": float(np.mean([r["volume_a3"] for r in rows])),
            "volume_std": float(np.std([r["volume_a3"] for r in rows], ddof=1)),
        }
        (outdir / "pydyn.json").write_text(json.dumps(console, indent=2) + "\n")
        (outdir / "pydyn_series.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(console, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
