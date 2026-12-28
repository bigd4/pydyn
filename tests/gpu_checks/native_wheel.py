"""Check installed CUDA routes outside the checkout after native_wheel.py verify.

Exercise public GPU operations and compare prepared and checked trajectories.
在源码树外运行已安装的扩展，对照预备执行与逐算子执行的轨迹。
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import sysconfig

import cupy as cp
import numpy as np
from ase import Atoms
from ase.build import bulk

import pydyn
from pydyn import State, SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT, Simulation, VelocityVerlet
from pydyn.forces import EMTForceModel, ForceEvaluator, NEPForceModel
from pydyn.neighbors import CudaNeighborList, SharedNeighborList


def compare(make, backend):
    reference, trial = make(), make()
    reference.prepare(backend="checked")
    report = trial.prepare(backend=backend)
    for _ in range(2):
        reference.run(1)
        trial.run(1)
        for left, right in ((trial.state.local.r, reference.state.local.r),
                            (trial.state.local.p, reference.state.local.p),
                            (trial.state.box, reference.state.box)):
            cp.testing.assert_allclose(left, right, atol=1e-10, rtol=0)
    assert trial.step_count == reference.step_count == 2
    print(backend, report["execution_type"], report["optimized"], report["fallbacks"])
    return report


def copper():
    state = State().from_atoms(bulk("Cu", "fcc", a=3.70, cubic=True))
    state.local.p[:] = cp.arange(12).reshape(4, 3) - 5.5
    context = SimulationContext(target_temp=300., constraints=[],
                                target_stress=TargetStress.constant(dict.fromkeys("xyz", 0.)))
    npt = MTTKNPT(0.05, BarostatConfig.iso(0.5), ForceEvaluator.from_model(EMTForceModel()))
    return Simulation(state, context, 0.0005, [], npt)


def silicon(model, library):
    state = State().from_atoms(bulk("Si", "diamond", a=5.43, cubic=True) * (3, 3, 3))
    state.local.p = cp.asarray(np.random.default_rng(123).normal(0., 3., (216, 3)))
    force = NEPForceModel(model, library=library, neighbor_backend="pydyn")
    SharedNeighborList.bind({"nep": force}, skin=0.3)
    return Simulation(state, SimulationContext(target_temp=300., constraints=[]),
                      0.001, [], VelocityVerlet(ForceEvaluator.from_model(force)))


def check_bridge(library):
    manifest = json.loads(library.with_suffix(".json").read_text())
    source = Path(__file__).resolve().parents[2]
    for key, path in {
        "library": library,
        "bridge": source / "pydyn/forces/native/nep_bridge.cu",
        "external_neighbors": source / "pydyn/forces/native/nep_external_neighbors.cuh",
        "device_box": source / "pydyn/forces/native/nep_device_box.cuh",
        "patcher": source / "tools/nep_device_patch.py",
    }.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key + "_sha256"]:
            raise RuntimeError(f"NEP bridge build mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("neighbor", "npt", "device"))
    parser.add_argument("--model", type=Path, help="Si NEP file for resident Verlet")
    parser.add_argument("--library", type=Path, help="Matching external NEP bridge")
    args = parser.parse_args()
    root = Path(sysconfig.get_path("platlib")).resolve() / "pydyn"
    if not sys.flags.isolated or not __debug__ or Path(pydyn.__file__).resolve().parent != root:
        parser.error("Run with python -I against an installed wheel, without -O")
    if bool(args.model) != bool(args.library) or (args.profile == "device" and not args.model):
        parser.error("Provide both --model and --library for the device check")
    print(root, cp.cuda.Device().compute_capability)
    atoms = Atoms("Cu2", positions=[[0.2, 0., 0.], [9.8, 0., 0.]], cell=[10.] * 3, pbc=True)
    state = State().from_atoms(atoms)
    i, j, offsets = CudaNeighborList(2, 8, 2.).find_neighbor(state)
    assert sorted(zip(i.tolist(), j.tolist())) == [(0, 1), (1, 0)]
    cp.testing.assert_allclose(cp.linalg.norm(state.local.r[j] - state.local.r[i] + offsets, axis=1),
                               0.4, rtol=0, atol=2e-6)
    report = compare(copper, "auto")
    if args.profile == "neighbor":
        assert any("CuPy fusion retained" in reason for reason in report["fallbacks"])
    else:
        assert any("Native CUDA NPT" in reason for reason in report["optimized"])
    assert "torch" not in sys.modules
    if args.library:
        check_bridge(args.library)
        report = compare(lambda: silicon(args.model, args.library), "device")
        expected = {"neighbor": "fallback", "npt": "hybrid", "device": "resident"}
        assert report["execution_type"] == expected[args.profile]
    print("PASS", args.profile)


if __name__ == "__main__":
    main()
