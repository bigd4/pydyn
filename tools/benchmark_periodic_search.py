"""Paired PyDyn neighbor rebuild measurements without a force model.

Run from an installed PyDyn environment with PYDYN_WITH_TORCH support.
The two paths share binning, sorting, cutoff arithmetic and the input frame.
Only the periodic row search changes. Zero skin forces a full rebuild.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import cupy as cp
import numpy as np
import torch
from ase.io import read

import pydyn
from pydyn.dynamics import _native_device
from pydyn.dynamics._native_neighbor_kernels import kernel_packet
from pydyn.neighbors import _cell_list, _warp_search


def measure(atoms, radius, repeats, calls):
    if not np.all(atoms.pbc) or len(atoms) == 0 or not math.isfinite(radius) or radius <= 0:
        raise ValueError("A periodic frame and positive finite radius are required")
    box = np.ascontiguousarray(atoms.cell, dtype=np.float64)
    positions = np.ascontiguousarray(atoms.positions, dtype=np.float64)
    heights = 1 / np.linalg.norm(np.linalg.inv(box), axis=0)
    guarded = np.nextafter(radius + 64*np.finfo(float).eps *
                           max(np.max(abs(positions)), np.max(abs(box)), radius, 1.), np.inf)
    if (not np.all(np.isfinite(positions)) or not np.all(np.isfinite(heights))
            or np.linalg.det(box) <= 0 or np.min(heights) <= guarded):
        raise ValueError("Use finite coordinates and a right-handed unit-stencil cell")
    r, h = cp.asarray(positions), cp.asarray(box)
    kernels, owners = kernel_packet()
    if not hasattr(_native_device, "physical_checks_abi"):
        raise RuntimeError("Rebuild the native device extension with periodic row support")
    ordinary = {name: value for name, value in kernels.items() if not name.startswith("search_rows")}
    rr, hh = torch.from_dlpack(r), torch.from_dlpack(h)
    services = [_native_device.NativeNeighbors(rr, hh, radius, 0., radius/4, 1, packet)
                for packet in (ordinary, kernels)]

    def native(index, steps):
        service = services[index]
        before = service.rebuild_count
        for _ in range(steps):
            service.prepare()
        if service.rebuild_count - before != steps:
            raise RuntimeError("Incomplete rebuild window")
        return service.candidates()

    original = _warp_search.supported
    used = False

    def eligible(*args):
        nonlocal used
        used = bool(original(*args))
        return used

    def disabled(*args):
        return False

    def cupy(index, steps):
        _warp_search.supported = (original if used else eligible) if index else disabled
        try:
            for _ in range(steps):
                out = _cell_list.build_candidates(r, h, box, atoms.pbc, radius)
            return out
        finally:
            _warp_search.supported = original

    result = dict(atoms=len(atoms), radius=radius)
    for name, run in (("cupy", cupy), ("resident", native)):
        a, b = run(0, 2), run(1, 2)
        if not used:
            raise ValueError("Frame is not eligible for the dense periodic stencil")
        if name == "cupy":
            for k in (0, 1, 2, 4):
                cp.testing.assert_array_equal(a[k], b[k])
            assert a[3] == b[3]
        else:
            for x, y in zip(a, b):
                assert torch.equal(x, y)
            assert services[0].max_neighbors == services[1].max_neighbors
        del a, b
        times = [[], []]
        for rep in range(repeats):
            for i in (rep % 2, 1 - rep % 2):
                torch.cuda.synchronize()
                start = perf_counter()
                run(i, calls)
                torch.cuda.synchronize()
                times[i].append((perf_counter() - start) * 1000 / calls)
        result[name] = dict(original_ms=times[0], warp_ms=times[1],
                            speedup=mean(times[0])/mean(times[1]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="+", type=Path)
    parser.add_argument("--format", help="ASE structure format")
    parser.add_argument("--radius", type=float, required=True, help="Candidate radius in Angstrom")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--calls", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.repeats, args.calls) < 1:
        parser.error("repeats and calls must be positive")
    root = Path(pydyn.__file__).resolve().parent
    library = Path(_native_device.__file__).resolve()
    if not all(Path(m.__file__).resolve().is_relative_to(root)
               for m in (_native_device, _warp_search, _cell_list)):
        raise RuntimeError("Inconsistent PyDyn imports")
    data = dict(root=str(root), device=torch.cuda.get_device_name(),
                library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(), frames=[])
    for path in args.frames:
        row = measure(read(path, format=args.format), args.radius, args.repeats, args.calls)
        row["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        data["frames"].append(row)
        print(row["atoms"], "CuPy", row["cupy"]["speedup"], "resident", row["resident"]["speedup"])
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
