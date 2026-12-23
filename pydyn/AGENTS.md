# Shared PyDyn contracts

## State and model inputs

- Use the [core field declarations](../docs/developer_manual.md#core-state-fields)
  in `_state_fields` for stable IDs, compatible spellings, storage, copies,
  placement, resident bindings, force dependencies and NPZ names. Keep this
  table free of GPU imports and live values. Preserve the existing omission
  of dimensionless units from the NPZ unit map.
- Bind `execution_scope="single_gpu"` before startup or restore, across
  wrappers, later additions, fallback and clearing plans. Require a complete
  system independently of backend. Verify scope on restart. Keep communication
  setup optional. Use `state.local.n_owned` for owned atoms. Exclude ghosts.
  `state.n_global`, `box` and `pbc` belong to State.
- Maintain a stable State handle. Bind a new `LocalAtoms` for a complete
  layout, including staging on a shallow copy and publishing in MD, MC or
  FIRE. Never edit the live owner in preflight or write through `vars(state)`.
  Field replacements keep the owned count. Reacquire views in callbacks and
  after driving, preparation, clearing, restore or rebinding, including an
  ASE reimport before device import or detach. Resolve observer paths live.
- Reject private names, shadowing, retired atom aliases and reserved first
  segments of field IDs and storage paths before binding an extension. Short
  dependency keys and archive names are not State attributes. Support extension
  replacement and harmless removal of an absent extension. Group by identity
  at boundaries, copy and bind each owner once, isolate mutable values and
  register aliases in original slot order.
- Follow [ASE momentum conversion](../docs/developer_manual.md#atomic-momenta-on-ase-import)
  and [cell basis rules](../docs/developer_manual.md#cell-basis-on-structure-import).
  Convert to amu·Å/ps by default, zero missing momenta and invert on frame
  export. Keep `momentum_units="pydyn"` explicit. Apply `transform_cell_basis`
  at import only, preserving `H_new = U @ H_old`, owned FP64 cells and int64
  maps on the source device. Preserve the stored basis thereafter. Volume is
  a nonnegative device scalar for a populated box. Check handedness separately.
- Declare physical reads and writes separately in first-use order. Unknown
  members make that aggregate unknown and stop lookahead. Resolve writes at
  each original operator boundary across all paths. Notify both position
  and cell for unknown writes, neither for an empty set. Verify original
  metadata and methods before lowering. Preserve repeated reductions and
  substeps internally. Treat unknown implementations as opaque.
- For [model inputs](../docs/developer_manual.md#model-inputs-and-result-scope-on-one-gpu),
  rebuild views from current inputs per call. Distinguish owned rows, centers,
  slots, active edges, signed images and derivative rows. Accumulate repeated
  destinations. Validate before publishing owned forces and global energy
  and virial. Preserve flat inputs and specialized native routes.

## Progress and restart

- Follow the [simulation lifecycle](../docs/developer_manual.md#simulation-lifecycle).
  Pass one frozen `StepCandidate` with end step/time and start-clock conditions
  to updates and history hooks. Invalidate after each update. Commit each
  history once before publishing counters. Then run `on_output` and observers.
  Lock partial or output failures even without hooks. Notify error handlers
  once and retain the first exception. In examples clear plans only on success
  and propagate cleanup errors after successful work.
- Check PIMD initialization before seeded wrapping and MC temperature before
  the first sweep. Suggest `RingPolymerInitializer()` for missing beads.
  Allow correction only before possible writes or draws, even at step zero.
  Magnetic MC refreshes site indices on external sync, including in-place
  mask changes. Reuse between syncs. Preserve random streams and attempt
  counts across checkpoint energy refreshes.
- For [component ownership](../docs/developer_manual.md#force-ownership-and-optional-component-restart),
  collect actual routes and pure `force_evaluators()` declarations by identity.
  Validate each route and freeze ownership without inspecting updater internals.
  Keep paired export/import, independent values and aliases. Offline atomic
  frames read only shared arrays and progress without the driver or GPU. Retain
  units and absent masses or momenta. A component companion supplements a frame.
- Use [one driver NPZ](../docs/developer_manual.md#complete-driver-checkpoint-format)
  for full restart, including biased MD. Follow that section's staging and
  identity checks before touching live state. Never load executable code or
  choose classes from the file. Match force routes, model contents, fixed
  weights, owner slots, hook order, scope and clocks. Restore each owner's
  history once, including the pre-deposition packet, MC stream sharing,
  controller progress and next event. Reject missing state. Skip startup
  initializers. Check explicit ring and initializer references independently.
- Read back a temporary archive as a fresh reader without calling live
  loaders. Publish atomically only after required output, callbacks and
  deferred checks at a complete step, iteration or sweep. Recheck changed
  save intervals before batching. Preserve completed progress and the last
  trusted generation on failure. Lock advancement, preparation and saving.
  Keep global cadence and reserve new segments per writer, including late
  writers. Reuse each segment across FIRE runs.
- For [P02](../TESTING.md#p02-driver-npz-checkpoints), restore into a matching
  fresh driver before startup. Before comparing checkpoint identities,
  resolve nested property intersections on the new MD driver without
  replaying startup or evaluating providers. Compare the writer's and reader's
  resolved configuration at their respective boundaries. Save-time identity
  checks must leave active providers untouched. For affected reads compare both
  orders after restore (read first or step first) with uninterrupted execution.
  Test pending and bound [pressure](../TESTING.md#nonhydrostatic-npt-restart)
  separately. Keep current binding behavior until R05.
- Apply the [S08 requirements](../docs/architecture.md#s08-failure-and-restart)
  for startup, pending loads, operation identity and self-describing recovery
  at the assigned stages. For R05 and R06, match fixed real-valued controls
  and controller initial settings by exact numerical value. Restore managed
  values together with controller progress. Track execution changes on the
  original force backend separately from scientific identity.

## Refactoring targets

Use the current manuals to check what has shipped.

- [S04](../docs/architecture.md#s04-force-requests-and-reuse) requires
  independent public snapshots, explicit selection for ambiguous routes
  without a default, weighted totals and unweighted named components.
  A read-only borrow needs a lifetime. Preserve pending packets through
  observation and avoid copying history for stateless models.
- For [dynamic capacity](../TESTING.md#dynamic-edge-capacity), separate
  rebuilds, active edges, row bounds and model capacity. Within capacity
  and unchanged specialization avoid recapture and recompilation. Count
  growth stalls in complete runs. Exclude capacities from science identity.
- For [S09](../docs/architecture.md#s09-distributed-execution-target),
  enable distribution explicitly. Partition before device placement or
  read assigned shards directly. Never stage the whole system on one GPU.
  Track global IDs even when counts match. Order collective queries across
  ranks even on local hits. Return owned rows with IDs.
- For [S11](../docs/architecture.md#s11-automatic-gpu-memory-planning),
  track aliases and outstanding copies, replay and communication. Compare
  with separate buffers. Keep memory modes independent of execution policy.
  Check per-device budgets before writes or replacing a plan, confirm at
  binding and measure startup through save, restart, replanning and teardown.
