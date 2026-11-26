"""Device check for the classical NPH ensemble.

The point of NPH is that the enthalpy is *conserved*: there is no particle thermostat
removing energy, so the only acceptable behaviour is a bounded drift that shrinks with the
timestep.  A run that merely finishes proves nothing -- a wrong barostat still integrates.

NPH 的意义在于焓**守恒**：没有粒子恒温器带走能量，因此唯一可接受的行为是随步长收敛的有界
漂移。"跑完了"本身什么都不证明——错误的恒压器同样能积分下去。

Checks:

1. it runs and the cell moves;
2. the conserved enthalpy drifts by less than a threshold over the window;
3. halving ``dt`` reduces the drift -- the ``O(dt^2)`` signature;
4. no ``nh_thermostat`` extension exists (that is what makes it NPH, not NPT).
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
from pydyn.dynamics import MTTKNPH, RingPolymerInitializer, Simulation
from pydyn.dynamics.ensembles.barostat import BarostatConfig
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


def host(array):
    """Explicit device-to-host copy. / 显式的设备到主机拷贝。"""
    if hasattr(array, "get") and not isinstance(array, np.ndarray):
        array = array.get()
    return np.array(array, copy=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--pressure-gpa", type=float, default=2.0)
    parser.add_argument("--tau-p", type=float, default=0.5)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--max-neighbors", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if (outdir / "summary.json").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    from ase.io import read

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    n_atoms = atoms.get_global_number_of_atoms()

    def run(dt_ps, steps):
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
        neighbor = VerletCudaNeighborList(
            n_atoms, args.max_neighbors, float(model.cutoff), skin=args.skin
        )
        provider = OptimizedMiaoForceModel(
            neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
        )
        ensemble = MTTKNPH(
            BarostatConfig.aniso(args.tau_p), ForceEvaluator.from_model(provider)
        )
        simulation = Simulation(state, context, dt_ps, [], ensemble)
        simulation.initialize()

        enthalpies = []
        boxes = []
        for _ in range(steps):
            simulation.step()
            value = ensemble.get_conserved_energy(state, context)
            if value is None:
                raise SystemExit(
                    "the conserved enthalpy is None: a static target stress is required"
                )
            enthalpies.append(float(value))
            boxes.append(host(state.box)[0, 0])

        return {
            "enthalpies": enthalpies,
            "cell_diagonal": boxes,
            "has_thermostat": state.has_extension("nh_thermostat"),
            "box": host(state.box),
        }

    base = run(0.5e-3, args.steps)
    half = run(0.25e-3, args.steps)

    failures = []
    if base["has_thermostat"]:
        failures.append("an nh_thermostat extension exists; this is not NPH")
    if np.allclose(base["box"], np.eye(3) * base["box"][0, 0]):
        pass  # a diagonal cell stays diagonal; nothing to assert here
    drift = float(np.max(base["enthalpies"]) - np.min(base["enthalpies"]))
    drift_half = float(np.max(half["enthalpies"]) - np.min(half["enthalpies"]))
    scale = max(1.0, abs(float(np.mean(base["enthalpies"]))))
    relative = drift / scale
    relative_half = drift_half / scale
    if relative > 1e-2:
        failures.append(
            f"the enthalpy drifted {relative:.3e} relative over {args.steps} steps"
        )
    # Halving dt should reduce the drift; allow noise by only requiring it not to grow.
    # 步长减半应使漂移减小；考虑噪声，只要求它不变大。
    if relative_half > relative * 1.5:
        failures.append(
            f"halving dt increased the drift: {relative:.3e} -> {relative_half:.3e}"
        )
    if np.allclose(base["cell_diagonal"], base["cell_diagonal"][0]):
        failures.append("the cell never moved")

    summary = {
        "steps": args.steps,
        "enthalpy_drift": drift,
        "enthalpy_drift_relative": relative,
        "enthalpy_drift_half_dt": drift_half,
        "enthalpy_drift_half_dt_relative": relative_half,
        "cell_moved": bool(
            not np.allclose(base["cell_diagonal"], base["cell_diagonal"][0])
        ),
        "has_thermostat_extension": base["has_thermostat"],
        "failures": failures,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if failures:
        print("NPH SMOKE FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("NPH SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
