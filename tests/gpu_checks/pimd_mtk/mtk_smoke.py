"""Device smoke for the anisotropic (MTK) PIMD barostat.

Everything here needs a GPU: the classical MTK barostat operator is CuPy-only, so the
piston cannot even be constructed on a CPU node.

本脚本全部需要 GPU：经典 MTK 活塞算子只支持 CuPy，在没有 GPU 的节点上连构造都不行。

Checks, in the order the plan sets:

1. it runs, and the cell actually moves;
2. ``components=("z",)`` leaves the x and y cell rows **bitwise** unchanged while z moves;
3. ``components=("x","y","z")`` moves all three independently;
4. the piston masses carry the ``P*N`` factor the reference implementation requires.
"""

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from ase import Atoms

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
    PIMDMTKNPT,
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


def _atoms(path):
    """Load the structure from disk.

    The CPU test double (``HarmonicProvider``) is NumPy-only and cannot serve a CuPy
    state, so the device smoke drives a real force model.  That is also the only version
    of this check worth running: a stand-in potential would not exercise the real force
    path, and the piston mass and cell flow would be tested against invented forces.

    CPU 测试替身（``HarmonicProvider``）只支持 NumPy，无法服务 CuPy 状态，因此设备冒烟使用
    真实力模型。这也是唯一值得跑的版本：替身势不会走真实力路径，活塞质量与盒子流动会是在假力上
    被检验。
    """
    from ase.io import read

    return read(path)


def run(evaluator_factory, structure, config, pressure, steps, seed=7, target_map=None):
    state = pydyn_state.State().from_atoms(_atoms(structure))
    extension = RingPolymerExtension(P=4, T_ref=300.0, nm_factor=cp.ones(4))
    state.register_extension(extension)
    if target_map is None:
        target_map = {c: pressure for c in config.components}
    context = SimulationContext(
        target_temp=300.0,
        constraints=[],
        target_stress=TargetStress.constant(target_map, unit="GPa"),
    )
    evaluator = BeadForceEvaluator(
        evaluator_factory(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
    )
    ensemble = PIMDMTKNPT(evaluator, config, tau_t=0.1, seed=seed)
    simulation = Simulation(
        state, context, 5e-4,
        [RingPolymerInitializer(rng=cp.random.default_rng(seed))],
        ensemble,
    )
    simulation.initialize()
    simulation.run(steps)
    barostat = state.get_extension("mttk_barostat", required=True)
    return {
        "diag": {
            "box_p_type": type(barostat.box_p).__name__,
            "box_p_repr": repr(barostat.box_p)[:80],
            "W_repr": repr(barostat.W)[:80],
            "op_list_len": len(ensemble.op_list),
            "op_names": [type(op).__name__ for op, _ in ensemble.op_list],
        },
        "box_p": host(barostat.box_p),
        "rate": host(barostat.box_p / barostat.W),
        "xi": host(barostat.xi),
        "p_xi": host(barostat.p_xi),
        "temperature": float(context.target_temp),
        "step_count": simulation.step_count,
        "box": host(state.box),
        "bead_r": host(extension.bead_r),
        "W": host(barostat.W),
        "component_taus": list(config.component_taus),
        "p_steps": int(extension.P),
        "n_atoms": int(state.m.shape[0]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--max-neighbors", type=int, default=128)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if (outdir / "summary.json").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = _atoms(args.structure)
    n_atoms = atoms.get_global_number_of_atoms()

    def fresh_evaluator():
        neighbor = VerletCudaNeighborList(
            n_atoms, args.max_neighbors, float(model.cutoff), skin=args.skin
        )
        provider = OptimizedMiaoForceModel(
            neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
        )
        return ForceEvaluator.from_model(provider)

    initial = np.asarray(atoms.cell, dtype=float).copy()
    failures = []

    # 1) runs, and the cell moves
    full = run(fresh_evaluator, args.structure, BarostatConfig.aniso(0.5),
               pressure=2.0, steps=args.steps)
    if full["step_count"] != args.steps:
        failures.append(f"ran {full['step_count']} of {args.steps} steps")
    if not np.all(np.isfinite(full["bead_r"])):
        failures.append("non-finite bead positions")
    if np.allclose(full["box"], initial):
        failures.append("the cell did not move at all")
    moved = [not np.allclose(full["box"][axis], initial[axis]) for axis in range(3)]
    if not any(moved):
        failures.append("no cell axis moved")

    # 2) z only: the other two rows must be bitwise unchanged
    z_only = run(fresh_evaluator, args.structure, BarostatConfig(("z",), "none", 0.5),
                 pressure=2.0, steps=args.steps)
    frozen = {
        "x": bool(np.array_equal(z_only["box"][0], initial[0])),
        "y": bool(np.array_equal(z_only["box"][1], initial[1])),
    }
    if not (frozen["x"] and frozen["y"]):
        failures.append(f"z-only barostat moved an inactive axis: {frozen}")
    if np.allclose(z_only["box"][2], initial[2]):
        failures.append("z-only barostat did not move z")

    # 3) full aniso: all three independently
    if not all(moved):
        failures.append(f"aniso barostat left an axis frozen: {moved}")

    # 4) piston mass carries the bead factor
    expected = [
        tau * tau * (full["p_steps"] * full["n_atoms"]) * 8.617333262e-5 * 300.0
        for tau in full["component_taus"]
    ]
    mass_ratio = float(np.max(host(full["W"]) / np.asarray(expected)))
    if abs(mass_ratio - 1.0) > 1e-6:
        failures.append(
            f"piston mass does not carry the P*N factor: ratio {mass_ratio:.6g}"
        )

    # 5) xy coupled: x and y move together while z stays bitwise frozen
    xy_coupled = run(
        fresh_evaluator, args.structure, BarostatConfig(("x", "y"), "xy", 0.5),
        pressure=2.0, steps=args.steps,
    )
    if not np.array_equal(xy_coupled["box"][:, 2], initial[:, 2]):
        failures.append("xy-coupled barostat modified z column")
    if np.allclose(xy_coupled["box"][0, 0], initial[0, 0]):
        failures.append("xy-coupled barostat did not move x")

    # 6) pure xy shear: off-diagonal box entries move while z stays bitwise frozen
    xy_shear = run(
        fresh_evaluator, args.structure, BarostatConfig(("xy",), "none", 0.5),
        pressure=5.0, steps=args.steps,
    )
    if not np.array_equal(xy_shear["box"][:, 2], initial[:, 2]):
        failures.append("xy-shear barostat modified z column")
    if abs(float(xy_shear["box"][0, 1])) <= 1e-7:
        failures.append(f"xy-shear barostat did not shear box: {xy_shear['box']}")

    # 7) full triclinic: all 6 components active and shearing
    tri = run(
        fresh_evaluator, args.structure, BarostatConfig.tri(0.5),
        pressure=0.0, steps=args.steps,
        target_map={"x": 2.0, "y": 2.0, "z": 2.0, "xy": 3.0, "xz": -2.0, "yz": 1.5},
    )
    if not np.all(np.isfinite(tri["bead_r"])):
        failures.append("triclinic run produced non-finite bead positions")
    if np.allclose(tri["box"] - np.diag(np.diag(tri["box"])), 0.0):
        failures.append("triclinic barostat produced zero off-diagonal shear")

    summary = {
        "steps": args.steps,
        "diag": full["diag"],
        "box_p": full["box_p"].tolist(),
        "rate": full["rate"].tolist(),
        "xi": full["xi"].tolist(),
        "box_initial": initial.tolist(),
        "box_final_aniso": full["box"].tolist(),
        "box_final_z_only": z_only["box"].tolist(),
        "axis_moved_aniso": moved,
        "inactive_axis_bitwise_frozen": frozen,
        "piston_mass_ratio": mass_ratio,
        "xy_coupled_z_bitwise_frozen": bool(np.array_equal(xy_coupled["box"][:, 2], initial[:, 2])),
        "xy_shear_01": float(xy_shear["box"][0, 1]),
        "xy_shear_z_bitwise_frozen": bool(np.array_equal(xy_shear["box"][:, 2], initial[:, 2])),
        "tri_box_p": tri["box_p"].tolist(),
        "failures": failures,
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if failures:
        print("PIMD MTK SMOKE FAILED")
        return 1
    (outdir / "finished").write_text("ok\n")
    print("PIMD MTK SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
