"""Validate a trusted eager HotPP model against independent ASE + FP64 truth.

Run separately from tests/: its conftest intentionally mocks Torch.
"""
import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path

import cupy as cp
import numpy as np
import torch
from ase.io import read
from ase.neighborlist import neighbor_list

from pydyn import (
    ForceEvaluator, OptimizedMiaoForceModel, OptimizedVelocityVerlet,
    Simulation, SimulationContext, State, VerletCudaNeighborList,
)
from pydyn.forces.ml import cupy_to_torch
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_input(state, cutoff):
    i, j, shifts = neighbor_list("ijS", state.to_atoms(), cutoff)
    data = {
        "atomic_number": cupy_to_torch(state.atomic_number, dtype=torch.int64),
        "idx_i": torch.as_tensor(i, device="cuda", dtype=torch.int64),
        "idx_j": torch.as_tensor(j, device="cuda", dtype=torch.int64),
        "coordinate": cupy_to_torch(state.r, dtype=torch.float64),
        "offset": torch.as_tensor(shifts @ cp.asnumpy(state.box), device="cuda", dtype=torch.float64),
        "n_atoms": torch.tensor([state.N], device="cuda"),
        "n_edges": torch.tensor([len(i)], device="cuda"),
        "batch": torch.zeros(state.N, device="cuda", dtype=torch.int64),
        "scaling": torch.eye(3, device="cuda", dtype=torch.float64).view(1, 3, 3),
        "n_batch": torch.tensor(1, device="cuda"),
        "n_dim": torch.tensor(3, device="cuda"),
    }
    return data, set(zip(i.tolist(), j.tolist(), map(tuple, shifts.tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ensembles", action="store_true", help="also check standard NVT/NPT")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = torch.load(args.model, map_location="cuda", weights_only=False).eval().requires_grad_(False)
    truth_model = copy.deepcopy(model).double()
    state = State().from_atoms(read(args.structure))
    base_r, base_box = state.r.copy(), state.box.copy()
    neighbor = VerletCudaNeighborList(state.N, 64, float(model.cutoff), skin=1.)
    provider = OptimizedMiaoForceModel(neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL))
    evaluator = ForceEvaluator.from_model(provider)
    context = SimulationContext(target_temp=300., constraints=[])
    conditions = context.resolve(step=0, time=0.)
    # Deterministic, moving short trajectory; this is not a speed benchmark.
    rng = np.random.default_rng(20260910)
    state.p[:] = cp.asarray(rng.normal(0., .05, state.p.shape))
    rows = []
    limits = {"energy_eV_per_atom": 1e-4, "force_max_eV_per_A": 1e-3,
              "virial_max_eV_per_atom": 1e-3}
    frames = ["initial", "reuse", "triclinic_reuse", "rebuild", "wrapped", "nve"]
    if args.ensembles:
        frames += ["nvt", "npt"]
    for frame in frames:
        if frame == "reuse":
            state.r += cp.asarray(rng.normal(0., .005, state.r.shape))
        elif frame == "triclinic_reuse":
            deformation = cp.asarray([[.999, .006, .002], [0., 1.001, .003], [0., 0., 1.]])
            state.r = state.r @ deformation
            state.box = state.box @ deformation
        elif frame == "rebuild":
            state.r[:, 0] += .6
        elif frame == "wrapped":
            state.r = (state.r @ cp.linalg.inv(state.box) % 1.) @ state.box
        elif frame == "nve":
            state.r, state.box = base_r.copy(), base_box.copy()
            simulation = Simulation(state, context, .0001, [], OptimizedVelocityVerlet(evaluator))
            simulation.run(30)
        elif frame in ("nvt", "npt"):
            from pydyn import TargetStress
            from pydyn.ensembles import NVTNoseHoover, MTTKNPT
            from pydyn.ensembles.barostat import BarostatConfig
            context = SimulationContext(target_temp=300., constraints=[],
                target_stress=TargetStress.constant({"x": 0., "y": 0., "z": 0.}, unit="GPa"))
            ensemble = (NVTNoseHoover(t_tau=.1, force_evaluator=evaluator) if frame == "nvt" else
                MTTKNPT(t_tau=.1, barostat=BarostatConfig(("x", "y", "z"), "xyz", p_tau=1.),
                        force_evaluator=evaluator))
            state = State().from_atoms(state.to_atoms())
            simulation = Simulation(state, context, .0001, [], ensemble)
            simulation.run(50)
        data, expected_keys = reference_input(state, provider.cutoff)
        truth = truth_model(data, properties=["energy", "forces", "virial"], create_graph=False)
        provider.compute_fresh(state, conditions)
        result = provider.results
        errors = {
            "energy_eV_per_atom": abs(float(result[POTENTIAL_ENERGY]) - float(truth["energy_p"].detach()[0])) / state.N,
            "force_max_eV_per_A": float(np.max(np.abs(cp.asnumpy(result[FORCES]) - truth["forces_p"].detach().cpu().numpy()))),
            "virial_max_eV_per_atom": float(np.max(np.abs(cp.asnumpy(result[VIRIAL]) - truth["virial_p"].detach().cpu().numpy()[0]))) / state.N,
        }
        i, j, _ = neighbor.find_neighbor(state)
        keys = set(zip(cp.asnumpy(i).tolist(), cp.asnumpy(j).tolist(),
                       map(tuple, cp.asnumpy(neighbor.last_image_shifts).tolist())))
        same = keys == expected_keys and len(keys) == len(i)
        row = dict(frame=frame, errors=errors, independent_edges_equal=same,
                   rebuilds=neighbor.rebuild_count, reuses=neighbor.reuse_count,
                   max_box_change_A=float(cp.max(cp.abs(state.box - base_box))),
                   passed=same and all(np.isfinite(errors[k]) and errors[k] <= v for k, v in limits.items()))
        rows.append(row)
        print(json.dumps(row), flush=True)
    neighbor.list_type = "half"
    try:
        provider.compute_fresh(state, conditions)
    except ValueError as error:
        half_rejected = "full directed" in str(error)
    else:
        half_rejected = False
    sources = {}
    for name in ("pydyn.forces.hotpp_force", "pydyn.forces.evaluator", "pydyn.ensembles.base",
                 "pydyn.ensembles.optimized_verlet", "pydyn.ensembles._cupy_kernels", "pydyn.simulation",
                 "pydyn.neighbors.verlet_cuda_neighbor", "pydyn.neighbors._cell_list",
                 "pydyn.neighbors._image_kernels", "hotpp.inference"):
        path = importlib.import_module(name).__file__
        sources[name] = {"path": path, "sha256": digest(path)}
    report = dict(n_atoms=state.N, model=str(args.model), structure=str(args.structure),
                  model_sha256=digest(args.model), structure_sha256=digest(args.structure),
                  validator_sha256=digest(__file__), sources=sources, rows=rows, limits=limits,
                  half_list_rejected=half_rejected,
                  passed=half_rejected and all(row["passed"] for row in rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
