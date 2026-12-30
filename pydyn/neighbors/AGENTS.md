# Neighbor search and consumers

Keep the CUDA neighbor sources in the sdist. Verify the
[installed wheel](../../TESTING.md#verify-an-installed-wheel) with a
periodic image pair after build changes. A successful link can still
leave unresolved CUDA device symbols at import.

## Coverage and reuse

- Follow [external and shared neighbor contracts](../../docs/developer_manual.md#external-and-shared-neighbor-contracts)
  and [model checks](../forces/AGENTS.md#model-specific-checks). Check actual
  property routes before public MD entry writes, after observer callbacks and
  at consumption. Include updater `force_requests()` for MC energy even in
  torque-only MD. Validate direction, image mode, radius and capacity per
  consumer. Bind shared lists per trajectory at max requested cutoff plus skin
  before execution. Keep full checks for unknown providers. Only matching
  exact built-in views may reuse current-geometry checks.
- Keep shared-view demand diagnostics opt-in. `NeighborView.edge_demand(state)`
  reads retained master counts from the last rebuild and measures filtered
  rows at current geometry. Distinguish per-row and total limits. A diagnostic
  snapshot never authorizes a later bounded write or replaces consumer
  checks for periodic images and capacity.
- Check external indices before indexing or adding bead offsets. Filter
  wider HotPP packets to directed physical edges before counting or batching.
  Preserve edge order and every image. For SOC apply the strict cutoff to
  validated full lists with current FP64 geometry.
  Keep the NEP FP32 search guard and native radial/angular filtering over
  all candidates. Retain GPUMD search for parity with PyDyn search feeding
  native kernels. Preserve composition. Measure complete MD separately.
- Reuse candidate CSR, signed images and the rebuild-time maximum row bound
  through empty rows and cutoff crossings. Empty legacy external NEP CSR
  needs N+1 zero offsets and capacity one. Skip empty CuPy `bincount`.
  Match geometry exactly and refresh distances when it changes. Build views
  lazily. Reuse master distances and compact each mask once. Borrow equal
  views read-only.
- Keep finite, species, displacement and cell checks. Follow the manual's
  `lammps` corner-motion, Cartesian and affine branches and explicit
  `deformation` option. Keep rebuild windings fixed. Verify the current
  device box exactly before reusing host metadata.
- Check legacy `CudaNeighborList` image coverage before initialization,
  integration and at search. Bridge CuPy to the CUDA default stream before
  search and back after output conversion.

## GPU kernels

Keep scratch, status flags and outputs on the current stream, with per-call
scratch and flags. Keep frozen references and switches in tests and benchmarks.

- Compare all coordinate, cell and species elements exactly, preserving integer
  widths and FP64 semantics (NaN misses, signed zeros match). Check PBC and
  parameters independently. Keep generic comparison for unsupported layouts.
- Preserve FP64 matrix products, finite `abs(fractional) < 2**40`, winding
  floor, subtraction, scaling and clipping order. Use constant bounds for full
  PBC and extrema otherwise. Limit fixed histograms to internal clipped IDs
  with proven allocation bounds. Retain generic validation and fallback for
  arbitrary IDs, unsupported storage or bin ranges. Leave search, skin and
  rebuild rules independent.
- Sort each bin by ascending atom index after any atomic scatter. Use matching
  internal IDs/counts/offsets. Keep stable global sort for oversized bins or
  unsupported index ranges. Preserve scan order and capture prefixes.
- Count every image edge even with bounded prefix capture. Use exact fill for
  overflow rows and two passes for small or over-budget systems. Preserve FP64
  distances and signed int64 winding reconstruction. Sort only fresh owned
  center-contiguous rows in place, retaining every edge, signed int64 image
  order and CSR boundaries until rebuild. Globally sort oversized rows.
- Select minimum-image pairs directly in candidate order at the requested
  cutoff using exact current FP64 image distances. Avoid full views and
  Cartesian offsets just for pairs. Scan active row counts only, excluding
  the error word. Reject bad images, duplicate destinations across chunks
  and active-row overflow before publication or caching. For unmasked pairs
  without canonical rows or supported storage, retain candidate-mask compaction.
