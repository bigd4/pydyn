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

from pydyn import SimulationContext, state as pydyn_state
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
from tests.test_pimd_ops import HarmonicProvider


def host(array):
    """Explicit device-to-host copy. / 显式的设备到主机拷贝。"""
    if hasattr(array, "get") and not isinstance(array, np.ndarray):
        array = array.get()
    return np.array(array, copy=True)


def _atoms():
    return Atoms(
        "H8",
        positions=[
            [0.0, 0.0, 0.0], [1.55, 0.0, 0.0], [0.0, 1.55, 0.0], [0.0, 0.0, 1.55],
            [3.1, 1.55, 0.0], [1.55, 3.1, 0.0], [0.0, 1.55, 3.1], [3.1, 0.0, 1.55],
        ],
        cell=np.eye(3) * 9.0,
        pbc=True,
    )


def run(config, pressure, steps, seed=7):
    state = pydyn_state.State().from_atoms(_atoms())
    extension = RingPolymerExtension(P=4, T_ref=300.0, nm_factor=cp.ones(4))
    state.register_extension(extension)
    context = SimulationContext(
        target_temp=300.0,
        constraints=[],
        target_stress=TargetStress.constant(
            {"x": pressure, "y": pressure, "z": pressure}, unit="GPa"
        ),
    )
    evaluator = BeadForceEvaluator(
        HarmonicProvider(), (FORCES, POTENTIAL_ENERGY, VIRIAL)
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
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    if (outdir / "summary.json").exists():
        parser.error(f"{outdir} already holds a run; use a fresh --outdir")
    outdir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    initial = np.eye(3) * 9.0
    failures = []

    # 1) runs, and the cell moves
    full = run(BarostatConfig.aniso(0.5), pressure=2.0, steps=args.steps)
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
    z_only = run(BarostatConfig(("z",), "none", 0.5), pressure=2.0, steps=args.steps)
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

    summary = {
        "steps": args.steps,
        "box_initial": initial.tolist(),
        "box_final_aniso": full["box"].tolist(),
        "box_final_z_only": z_only["box"].tolist(),
        "axis_moved_aniso": moved,
        "inactive_axis_bitwise_frozen": frozen,
        "piston_mass_ratio": mass_ratio,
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
