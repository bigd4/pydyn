"""Inspect HotPP site-energy reduction on CPU for a saved large-cell frame.

This diagnostic reads trusted local model and frame files. It neither changes
the trajectory nor contributes a substitute energy to the validation report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ._large_cell_reference import hotpp_inputs, image_digest
from .benchmark_nve import sha256


def _sums(total, site, n, dtype):
    if total.shape != (1,) or site.shape != (n,):
        raise ValueError("Expected one total and a vector of one site energy per atom")
    if total.dtype != dtype or site.dtype != dtype:
        raise ValueError(f"HotPP did not return both energies in {dtype}")
    if not np.isfinite(total).all() or not np.isfinite(site).all():
        raise ValueError("Nonfinite HotPP energy")
    double = float(np.sum(site, dtype=np.float64))
    return {
        "total_eV": float(total[0]),
        "sequential_sum_eV": float(np.cumsum(site, dtype=dtype)[-1]),
        "numpy_sum_eV": float(np.sum(site, dtype=dtype)),
        "double_sum_eV": double,
        "reduction_eV_atom": (float(total[0]) - double) / n,
    }


def diagnose(frame, model_file):
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    import torch

    torch.set_num_threads(4)
    atoms = Atoms(numbers=frame["z"], positions=frame["r"], cell=frame["box"], pbc=True)
    edges = neighbor_list("ijS", atoms, float(frame["cutoff"]))
    if image_digest(*edges) != frame["images"]:
        raise ValueError("ASE images differ from the recorded frame")
    n = len(atoms)
    result = {"atoms": n, "gpu_total_eV": float(frame["energy"])}
    for name, dtype, precision in (("fp32", torch.float32, np.float32),
                                   ("fp64", torch.float64, np.float64)):
        model = torch.jit.load(str(model_file), map_location="cpu").eval().to(dtype)
        data, _, _ = hotpp_inputs(atoms, edges, dtype=dtype)
        with torch.jit.optimized_execution(False), torch.no_grad():
            values = model(data, ["energy", "site_energy"], False)
        if "site_energy_p" not in values or "energy_p" not in values:
            raise ValueError("This diagnostic requires energy_p and site_energy_p")
        result[name] = _sums(values["energy_p"].numpy(), values["site_energy_p"].numpy(),
                             n, precision)
    fp32, fp64 = result["fp32"], result["fp64"]
    result.update(
        gpu_vs_cpu_fp32_eV_atom=(result["gpu_total_eV"] - fp32["total_eV"]) / n,
        gpu_vs_cpu_fp64_eV_atom=(result["gpu_total_eV"] - fp64["total_eV"]) / n,
        site_fp32_vs_fp64_eV_atom=(fp32["double_sum_eV"] - fp64["double_sum_eV"]) / n,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Existing NVE science directory")
    parser.add_argument("--model", required=True, type=Path, help="Original HotPP TorchScript model")
    parser.add_argument("--step", type=int, default=0, help="Saved control frame")
    args = parser.parse_args()
    plan = json.loads((args.output / "plan.json").read_text())
    if plan["potential"] != "torchscript" or plan["model_sha256"] != sha256(args.model):
        parser.error("Supply the original TorchScript model from collection")
    frame = args.output / f"control-{args.step}.npz"
    if not frame.is_file():
        parser.error("Choose a saved control frame")
    with np.load(frame, allow_pickle=False) as data:
        report = diagnose(dict(data), args.model)
    report.update(step=args.step, frame_sha256=sha256(frame), model_sha256=plan["model_sha256"])
    path = args.output / f"diagnostic-reduction-{args.step}.json"
    text = json.dumps(report, indent=2, allow_nan=False)
    with path.open("x") as stream:
        stream.write(text + "\n")
    print("Recorded", path)


if __name__ == "__main__":
    main()
