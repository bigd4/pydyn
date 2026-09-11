# Single-GPU LAMMPS-style Verlet neighbor service

Updated: 2026-09-10. [中文](VERLET_NEIGHBOR_SERVICE_CN.md). Implementation: `VerletCudaNeighborList` in
`pydyn/neighbors/verlet_cuda_neighbor.py`, `_cell_list.py`, `_image_kernels.py`.

## Scope and origin

This replaces the old FP32 CUDA-finder wrapper used by the HotPP skin path with
an independent CuPy/CUDA implementation. It implements the single-device
Verlet-list lifecycle: buffered candidates, displacement checks, scheduled or
forced rebuilds, cell deformation, integer periodic images, dynamically sized
storage, full/half lists and smaller-cutoff views.

Design references are the [LAMMPS neighbor-list developer documentation](https://docs.lammps.org/Developer_par_neigh.html)
and [neigh_modify](https://docs.lammps.org/neigh_modify.html). LAMMPS's neighbor
radius is force cutoff plus skin, with displacement-triggered rebuilding and
configurable eligibility. This implementation adopts those concepts; it is not
a source copy or complete LAMMPS feature replacement. In particular, PyDyn has
no MPI domain decomposition, remote ghost communication, bonded special-neighbor
rules, rRESPA, polydisperse multi-bin collections, or molecule exclusions here.
DPA4C's private DeepMD graph cache remains a separate implementation.

The old `CudaNeighborList` C++ backend retains its GPUMD attribution and API.
It is not the builder or correctness oracle for the strengthened Verlet path.
The older performance reports describe their dated source snapshots; their
FP32 offsets, precision results and speed numbers do not describe this backend.

## API and defaults

```python
from pydyn import VerletCudaNeighborList

neighbors = VerletCudaNeighborList(
    state.N, 64, cutoff=5.0, skin=1.0,
    every=1, delay=0, check=True, safety_check=True,
    cell_policy="deformation", list_type="full",
)
i, j, offset = neighbors.find_neighbor(state)

# Consumers managing the MD clock can supply it explicitly. Multiple queries
# at one step do not age the list when the same explicit step is used.
i, j, offset = neighbors.find_neighbor(state, step=100)

# A smaller-radius view reuses the same master candidates.
i, j, offset = neighbors.find_neighbor(state, step=100, cutoff=3.0)

# For a pair-potential consumer which accumulates both endpoints:
i, j, offset = neighbors.find_neighbor(state, step=100, list_type="half")

neighbors.invalidate("restart")
```

- `cutoff` and `skin` are read-only distances in Angstrom. A new instance is
  required to change them. Every view cutoff must be positive and at most the
  master physical cutoff.
- The default full list contains both `(i,j,S)` and `(j,i,-S)`. It excludes
  `(i,i,0)` only; nonzero periodic self images remain physical neighbors.
- A half view retains `i < j`; for `i == j`, it chooses one lexicographic sign
  of the nonzero image. It contains exactly one member of each reverse pair.
  HotPP requires a full graph and explicitly rejects half-list configuration.
  Other consumers must follow their own full/half contract.
- Returns are independent CuPy arrays: indices `int32`, offsets `float64`, with
  `r[j] - r[i] + offset` defining the edge vector. `last_image_shifts` is the
  integer `int64 (M,3)` image vector for the most recently returned view;
  mathematically `offset = S @ current_cell`.
- `MN` remains accepted for compatibility and initializes the capacity
  high-water statistic. Count/fill CSR allocates the actual edge count; it
  never truncates a row to MN. `capacity` reports the maximum observed candidate
  row size or MN, whichever is larger, not a reserved dense buffer size.
- `rebuild_count`, `reuse_count`, `candidate_edge_count`, `last_edge_count`,
  `last_rebuild_reason`, `rebuild_reasons`, and `safety_rebuild_count` expose
  observable decisions. Counts refer to queries/builds, not force evaluations.

## Scheduling and invalidation

The initial query builds. `skin=0` rebuilds every query through this same FP64
backend; it is no longer a pass-through to the old FP32 C++ finder.

With a positive skin, an eligible query satisfies
`age >= delay and age % every == 0`, measured since the last build. `delay` must
be zero or a multiple of positive `every`. If `check=False`, eligible queries
always rebuild. If `check=True`, the motion/deformation bound decides.

The default `safety_check=True` checks motion on ineligible queries too and
overrides the schedule when needed. This is a deliberate difference from
unchecked LAMMPS intervals: `every > 1` cannot silently miss a fast approaching
pair with this default. `safety_check=False` explicitly permits unchecked
intervals, which can miss interactions, just as an unsuitable LAMMPS schedule
can. It is not recommended for production without an independent motion bound.
No `once=True` mode is offered.

Count, species, PBC and device changes, explicit invalidation, and resetting
the step counter force rebuilding. Atom-count changes resize this service;
they do not imply that an ML model, integrator or all other State arrays support
insertion/deletion. Restart readers can call `invalidate("restart")`; no GPU
cache is serialized into checkpoints. If `step` is omitted, age counts neighbor
queries, including view queries. Existing force providers omit it, so use the
default `every=1, delay=0` unless managing a clock explicitly.

## Correctness of fixed and changing cells

For a fixed cell, build at `Rn = Rc + skin` and rebuild when any atom moves at
least half the skin from the reference coordinates (with a small conservative
FP64 guard). While reusing, every current edge is filtered at strict `r < Rc`.
Both endpoints may move, which explains the factor of two.

With row-vector reference cell `H0` and current cell `H`, define

```text
F = inverse(H0) @ H
u_i = r_i - r_i0 @ F
sigma = smallest singular value of F
lower_bound = sigma * (Rc + skin) - 2 * max_i |u_i|
```

For every omitted reference edge, including every periodic image,
`v = v0 @ F + u_j - u_i`, so its current length is at least `lower_bound`.
Reuse only when this remains strictly above `Rc` plus a rounding guard.
When the remaining margin is zero/negative, rebuild directly; never square a
negative margin into a positive displacement threshold.

This singular-value bound replaces LAMMPS's box-corner motion correction. It is
a conservative geometric criterion suitable for PyDyn's arbitrary row-vector
cells, not an assertion of identical rebuild steps to LAMMPS. Small affine
changes can reuse; large compression or nonaffine motion rebuilds. A rotation
with unchanged distances can reuse. `cell_policy="rebuild"` retains the simpler
option of rebuilding on every box change.

Only integer image topology is cached. Cartesian offsets are regenerated on
every query from the current cell, preventing stale-image errors in NPT.
Coordinates may be wrapped or unwrapped. Wrapping or an image jump can trigger
an extra conservative rebuild; multiple complete crossings are never hidden
by applying MIC to the displacement check. State positions are not modified.

## Builder, precision and limits

The GPU builder wraps only its temporary periodic coordinates, assigns bins
using a number of bins fitted to each full fractional span, and uses reciprocal
cell heights to bound the stencil. Explicit image enumeration works for
orthogonal, skew, mixed-periodic and small periodic cells without assuming a
unique minimum image. This also avoids the old `floor(s * height / rc) % nbin`
problem for unwrapped coordinates when `height / rc` is not an integer.

Atoms are sorted by bin on the GPU; prefix sums create cell ranges. One CUDA
pass counts candidate edges, a second fills exact-sized CSR/COO arrays.
There are no N-by-N distance arrays. The current sorting step is O(N log N);
the local stencil work is density/image dependent. Very sparse cells use
coarser bins to limit empty-bin memory to O(N). Severe skew or very small cells
can still cause expensive image enumeration. More than one million stencil
bins is rejected explicitly, rather than returning an incomplete graph.

Geometry and strict physical-cutoff classification use FP64 with FMA disabled
in the distance kernels. Candidate construction includes an outward rounding
guard, but the physical cutoff is never expanded. This intentionally differs
from the old FP32 boundary convention. The model may still use FP32 internally;
FP64 neighbor geometry does not make HotPP inference FP64. In particular, a
model independently casting enormous unwrapped coordinates and offsets to
FP32 can still lose relative-position precision; reimage/recenter model inputs
when appropriate for that model before long-distance diffusion tests.

Nonempty arrays on the current CUDA device, finite floating coordinates,
integer species, and a finite right-handed full-rank cell are required. Cells
with condition number above 1e12 and fractional coordinate magnitudes at or
above 2**40 are rejected. Nonperiodic systems still need a nondegenerate cell.
CUDA work follows the caller's CuPy stream; only metadata, allocation sizes and
rebuild decisions are transferred to the host.

## Integration and verification

NVT/NPT use the standard integrators. `OptimizedVelocityVerlet` remains limited
to geometry-only NVE without constraints or hooks; a stronger neighbor list
does not remove its old-force reuse restrictions. External geometry edits
still require its `invalidate_forces()` before resuming.

The independent tests in `tests/test_verlet_lammps.py` compare complete
`(i,j,S)` sets with ASE, not another path using the same builder. They include
random motion/affine changes in orthogonal, skew and small cells; full, partial
and no PBC; unwrapped and wrapped coordinates; self images; half/full/cutoff
views; strict FP64 boundaries; opposing motion; negative skin margins;
schedule overrides; metadata invalidation; empty lists; output ownership;
non-default CUDA streams; and analytic E/F/full-virial comparisons.

`tools/validate_fast_hotpp.py` runs actual model validation in a fresh process
against an independent ASE list and the same checkpoint's eager FP64 network.
It records source/model/input hashes and validates reuse, deformation, rebuild,
wrapping and 30-step NVE, with optional 50-step standard NVT and NPT. Acceptance
limits remain 1e-4 eV/atom energy, 1e-3 eV/Angstrom maximum force and
1e-3 eV/atom maximum full-virial component error. These are short regression
trajectories, not long production/convergence or performance measurements.

```bash
python -m pytest tests -q
python tools/validate_fast_hotpp.py --model /absolute/path/eager_model.pt \
  --structure /absolute/path/structure.xyz --ensembles \
  --output /absolute/path/validation.json
```

Validation results and any timing characterization are reported separately in
[the fast branch report](FAST_DEVELOPMENT_REPORT_CN.md). Historical acceleration factors must not
be attributed to this new FP64 implementation.
