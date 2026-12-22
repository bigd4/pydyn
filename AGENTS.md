# Repository Instructions

## Independent PR review

- Follow the [review scope and stopping rule](CONTRIBUTING.md#review-scope-and-stopping-rule).
  Check the actual base and head, the task's acceptance criteria, current
  guarantees and affected callers. Apply future requirements at their assigned
  stage. Pass the same scope and stopping rule to delegated reviewers.
- Apply the [independent review rules](CONTRIBUTING.md#independent-review).
  Changes affecting public API behavior, scientific correctness or shared
  runtime contracts need three different reviewers independent of development.
  Start each agent without inherited conversation. Give reviewers the scope
  and let them choose their own cases. Collect independent initial verdicts
  before sharing earlier findings. Check coverage and record gaps on the PR.
- Block on an unmet current requirement or a regression. Include existing
  defects that defeat the task. Identify the supported trigger, evidence and
  impact. Report missing required evidence separately. Record permitted safe
  limits, unrelated defects and later work separately from blockers.
- After fixes, recheck the findings, the changes since review and affected
  workflows. Once required rounds and checks pass and no blocker remains,
  report that conclusion and stop. Zero findings is a valid outcome.
  Expand only for relevant changes, new evidence or an explicit wider review.

## Sampling branch and portable skills

- Native sampling lives in `pydyn.bias`; use `agents/skills/pydyn-sampling`
  for PyDyn execution and `agents/skills/pygas-workflow` for model/export/analysis
  workflows. GPUMD deployment uses the bundled `gpumd-gpu-sampling-wsl` skill.
- `tools/sync_pygas.py` imports committed pyGAS `main` blobs with a recorded
  commit, source hashes and deterministic namespace relocation. Never copy its
  dirty worktree as the upstream source. Review local adapter changes separately.
- Keep generic upstream `base`, `tools` and `entrypoints` out of the global
  import namespace. `import pydyn.bias` remains lightweight.
- Dynamics hooks expose lifecycle and geometry events. pyGAS owns histories.
  Keep initialization separate. Pass one frozen `StepCandidate` with end step,
  end time, propagation conditions and their start clock to `update(state, candidate)`
  and `after_step(sim, candidate)`. Invalidate after each update and commit every
  history once before publishing either counter. Defer pyGAS logs to `on_output`
  before observers. Lock even hook-free trajectories on partial or output failure.
  Notify each error handler once and preserve the first exception.
- Bias force addition must not mutate borrowed physical force arrays. Use the
  provider invalidation API, including metadata bindings, and retain independent
  neighbor safety contracts, directly or through matching built-in checked views.
  Public runtime probes and unknown providers retain full input checks; only the
  internal checked-view bridge may reuse a current-geometry validation result.
  Runtime, history and providers belong to one trajectory. Sampling lifecycle guards
  compare owned coordinate/cell snapshots exactly on every call, including
  in-place mutations. Fused checks honor the current CuPy stream and keep the
  generic array-equality fallback; step numbers never certify geometry.
  Benchmark geometry-guard changes with candidate pairs on both paths, separate
  from the filtered-versus-candidate pairs comparison.
- Sampling output finite checks may pack contiguous FP64 same-device plain CUDA tensors into at most 1 MiB, or batch scalar flags for other same-device plain CUDA tensors, but must validate every output again at commit, retain serial fallback and report the first invalid field. Virial permutation indices are reusable only within the same device/stream; never cache output validity or mutate borrowed physical/bias tensors.
- Real sampling tests live under `tests/gpu_checks/sampling`; run with that
  directory as `--confcutdir` to avoid shared Torch mocks. The regular suite
  invokes them in an isolated subprocess. Imported upstream tests also require
  real Torch and run separately under `pydyn/bias/upstream_tests`.

- Grouped Torch/CuPy output handoff must retain separate DLPack-owned storage and the existing bias/force aliases and owned reordered virial. Only exact supported tensors on the current shared device use the grouped route. Establish a producer-to-consumer event dependency after all outputs are ready when streams differ; equal streams need none. Unsupported tensors keep generic conversion. Never replace capsules with unmanaged pointers or infer stream readiness from a step number.

- Bias providers compose through `LinearCombinationForceModel` with ordinary
  `ForceEvaluator` routing. Each registered bias is a trajectory-owned lifecycle
  hook, with independent history and one commit per completed step. Invalidation
  rehydrates the saved pre-deposition force packet without evaluating again.
  Resident adapters require exact component identities and supported weights;
  nonunit or multiple-bias arrangements retain checked execution.
- Components declare evaluator ownership through the pure `force_evaluators()`
  interface. Collect actual operator routes and declared owners by identity;
  drivers must not inspect updater internals. Validate properties per operator
  route and freeze ownership/routing in prepared signatures.
- Optional component restart uses paired `state_dict(state, conditions)` and
  `load_state_dict(payload, state, conditions)` methods. Preserve registered slot
  aliases, independently owned nested values, complete chain/reference metadata
  and the committed bias packet. Validate layout/clock before loading; lock after
  partial failure. Never instantiate checkpoint-provided classes or serialize
  execution plans. Component companions supplement atomic frames; complete biased
  MD restart also verifies physical identity and composition routing/weights.

## Complete driver checkpoints

- P02 uses [one driver NPZ](docs/architecture.md#p02-driver-npz-checkpoints)
  for complete restart, including enhanced sampling. Remove the separate
  paired MD and sampling reader and writer. Keep pyGAS history and its
  force packet with declared physical model and controller state. Check
  bias hook order and explicit ring `T_ref` before changing live state.
  Retain current pressure binding behavior until the R05 change.
- Under R04a and R05, preparation and recapture preserve all scientific
  state, including pending loads. In R06, `resume` reconstructs the saved
  program in a new private driver. Optional expectations only check intent.
  Use the owners' live fields, one history per owner and the S08 protocol
  for immutable blocks, publication and output retention.
- For current single-file checkpoints use versioned NPZ, typed arrays and JSON.
  Compare force routes, model contents, scientific configuration and shared slots
  before applying the saved state. Use the existing paired component methods.
  Save stateful physical providers once across all their routes and reject
  checkpoints missing their history. FIRE initializes observers before
  restoring their history. Preserve State identity within one driver,
  stop on partial load and skip startup initializers on restore.
  The file must never choose executable code.
- For R05 and R06 under S03 and S08 compare all operations
  affecting future evolution, including stateless callbacks, by stable identity,
  versioned rule, parameters, phase, order, cadence and sharing. Exclude
  declared read-only output from that comparison. Save private history once
  per owner. Opaque callbacks may run with checks, but unknown effects or
  missing scientific identity preclude a complete checkpoint. Reject the
  request before writing and mismatches before applying saved state.
  Match fixed real-valued controls and controller initial settings by exact value.
- Under S08, keep the original force backend and scientific settings on
  restart. Allow only qualified changes of execution mode, fusion or memory
  planning. Verify actual source and target routes, versioned storage plan
  families and scope, including automatic choices. Rebuild execution
  resources from restored scientific state.
- Require exact fixed weights. Validate and restore controller-managed
  values, clock, progress and the next event together after matching the original
  settings and versioned rule. Check the candidate against reader requirements
  before replacing a file or publishing a shard manifest. On failure stop the
  trajectory and preserve the last trusted generation.
- Read back the completed temporary NPZ and stage its configuration, core and
  driver progress before replacement. Never run live owner load methods to
  validate a save. Defer observer-requested component manifests
  until required output and deferred force checks succeed. A failed save
  disables stepping, preparation and further saves. Notify each registered
  error handler once, retaining the first exception across cleanup.
- Use the driver NPZ for complete biased MD restarts. Preserve the committed
  history and pre-deposition packet for each bias, declared physical model
  history and controller progress. Check bias identities in hook order before
  writing live state. Keep sampling output in new segments.
- Stage MD condition clocks, applied targets and piston state before publication
  and restore. Keep a requested pressure change pending until its normal binding
  boundary. Check explicit ring and initializer references independently
  against the saved `T_ref` before applying any state.
- For NPZ, match exact built-in extension owners by all
  named slots, aliases, type and state contract. Keep descriptor and payload
  aligned through staging and restore. Preserve operator, hook, updater and
  unknown-owner order. Stage unaliased generated chains and pistons on a
  private State as a fresh reader would.
- Check built-in MTK masses against the saved chain reference temperature
  and, for bead pistons, the independent ring inertia binding. Never infer
  either from a later bath. Keep new-piston temperature guards.
- Match embedded MC sampler and attempt-stream sharing before loading history.
- Match built-in pointwise programs by ordered stores, operations and exact
  constants. Keep compiled kernels and device resources out of checkpoints.
- Preserve the first exception in frontend examples. Clear the execution
  plan only on success. Cleanup errors still propagate after successful work.
- Check PIMD initializer presence before seeded wrapping and standalone MC
  temperature before the first sweep. Diagnose missing bead initialization
  with `RingPolymerInitializer()`. Allow correction only at safe preflights.
  Keep the failure lock after possible writes or draws even at zero.
- Keep atomic frame extraction independent of the driver, ensemble, force model
  and GPU runtime. Read only the shared core arrays and step. Preserve physical
  units and missing momenta or masses when exposing velocities or converting to ASE.
- Publish periodic checkpoints after a completed MD step, optimization iteration
  or MC sweep, including its required output, state-changing callbacks and
  deferred force checks. In MD, give updaters and hooks the candidate clock
  and resolved conditions with their own clock. Advance public progress once
  after all required commits succeed, before observation. Lock on partial
  failure and preserve that completed count and the last trusted generation.
  End the current batch when an observer changes the checkpoint interval.
  Apply the new cadence at this boundary before planning another native chunk.
  Replace the destination atomically. Restored built-in output uses new segments
  and the original global sampling cadence. Reserve one segment per writer,
  including outputs registered after restore, before opening or writing it.
  Reopen the same segment across FIRE runs. Keep specialized exports
  distinct from a complete R06 restart.
- Verify continuation using a real file and a fresh interpreter against a
  continuous trajectory. Check the first continued step, the predefined
  short-window endpoint and the next control, random or deposition event
  where applicable. Check pending and already bound pressure changes separately.

## Repository hygiene and documentation

- Support Python 3.10 and later. Keep packaging metadata and installation guidance consistent with this minimum; use syntax and runtime APIs available on Python 3.10.

- Keep only portable project skills in the repository; personal environment setup skills and machine-specific paths stay outside the project.

- Keep generated output, logs, model weights/checkpoints, private-model artifacts, and machine-specific validation evidence untracked.
- The entire `benchmarks/` tree and GPUMD's `neighbor.out` diagnostics are ignored; keep reusable validation code under `tests/` or `tools/`.
- Use the [architecture specification](docs/architecture.md) for cross-module refactoring contracts. Cite affected section IDs in the tracking issue and PR. Keep the [Chinese specification](docs/architecture_zh.md) aligned when contracts change.
- For P07 and distributed work, use `state.local` for owned atom fields and `state.local.n_owned` on one or more GPUs. Keep `state.n_global` and `state.box` global. Exclude model ghost slots from owned counts and avoid top-level atom aliases. Bind scope before initialization or restore. Preserve it through fallback and plan clearing. Keep single-GPU execution independent of communication setup.
- Drivers bind `execution_scope="single_gpu"` independently of the optimization
  backend. All components, including wrapped or later additions, must work
  on one complete system. Save and verify the scope in the driver NPZ.
  Keep reduction marks internal, preserving repeated source occurrences and
  substeps. Check events at the actual execution boundaries. Treat unknown
  implementations as opaque.
- Keep retired top-level State field names unavailable for assignment and extension registration. Resolve observer paths on the live owner. Short operator and force dependency keys and NPZ field names do not imply State attributes. Keep the driver's State handle stable. Reacquire fields and slices in each callback and after driving, preparation, clearing, restore or rebinding. Track atoms by ID across migration even at equal row counts.
- Reserve the namespaces derived from dotted core field IDs and storage paths.
  Reject extension names with a reserved first segment before binding the slot
  or attribute. A cache dependency must have one unambiguous owner.
- Declare direct State reads and writes with the physical IDs in
  `pydyn._state_fields`. Resolve compatible spellings through the same table.
  Aggregate `reads` and `modifies` separately in first-use order. A single
  unknown member makes that aggregate unknown and stops force lookahead.
  Keep actual operator requests separate from evaluator ownership. Verify
  original effect metadata as well as methods before native lowering.
- Resolve operator writes through the shared field mapping before notifying
  geometry hooks in ordinary, prepared and hybrid execution. Notify position
  and cell changes at the original operator boundary. Unknown writes cover
  both fields, while an explicit empty set triggers no notification.
- For single-GPU `ModelInput`, keep owned rows, centers, slots, active edges,
  signed images and derivative rows distinct. Resolve repeated derivative
  destinations by accumulation. Publish only independent owned forces and
  global energy and virial after validation. Rebuild the view from current
  inputs on each evaluation. Native providers keep their specialized paths.
- Bind a new LocalAtoms container for each complete State layout, including checkpoint staging on a shallow copy and publication in MD, MC and FIRE. Never update atom fields via vars(state) or mutate the live local owner during preflight. Field replacement within a layout keeps its owned count. Keep box and pbc on State.
- Keep the core State descriptions in `pydyn._state_fields` free of GPU imports and live values. Resolve fields on the current owner. Keep stable IDs distinct from access paths, derive NPZ field names and geometry dependencies from the declarations, and preserve the dimensionless-field omission in the current NPZ unit map. Group extension slots by object identity at boundaries only.
- Derive core copies, restore checks and device placement, resident bindings and force dependencies from those descriptions. Copy each distinct extension once by identity, register its aliases in the original slot order and isolate mutable storage from the source. Bind each extension's arrays once. After a same-layout ASE import, reacquire the current local owner before device import or detach. Preserve flat model inputs and conservative unknown dependencies.
- Enable distributed execution explicitly at launch or through job configuration. Partition a single structure before GPU placement or read prepartitioned input directly. Preserve global IDs across both routes. For same-layout restart read assigned shards from the published manifest. Never stage the full distributed system on one GPU.
- For R01–R06, preserve one ordered physical program and one trajectory commit policy across execution paths. Separate model definitions, trajectory bindings and individual results. Keep observable reads, control changes and output distinct. Use declared field ownership and logical event identity for migration and recovery. Check production paths against independent numerical references.
- Under S04, ordinary evaluation preserves committed scientific history. Commit or discard candidate history at its declared event. Keep logging, warmup and rejected trials from replacing needed packets. Leave stateless models free of history copies.
- Public `sim.get_forces()`, `get_potential_energy()` and `get_virial()` read independent snapshots at initialized MD boundaries and after commit. Select actual dynamics requests by evaluator identity, using a unique route, `default_force_route` or explicit `route`. Preserve property routing and return weighted totals or an unweighted named `component`. Check history owners through `validate_result_read` before evaluation and reuse the applicable pre-deposition packet even after invalidation. Public zero-copy access requires an explicit read-only borrow with a defined lifetime. Keep writer and history snapshots independent. Order distributed queries that may evaluate collectively on all ranks, even on local hits. Return owned rows with global IDs.
- For R07, separate result validity from permission to overwrite storage. Track actual aliases and all outstanding uses, including asynchronous copies, graph replay and communication. Preserve borrowed results and independent history. Qualify storage changes against the same physical program with separate buffers.
- For dynamic model graphs under S05–S06, separate candidate rebuilds, active edges, row bounds and model capacity. With all other bindings and specialization conditions unchanged, in-capacity changes must trigger no recompilation or recapture. Follow the [capacity checks](TESTING.md#dynamic-edge-capacity) for affected workflows. Count growth stalls in complete-run timings and keep runtime capacities out of scientific identity.
- Keep the S11 memory modes independent of execution policy. Within every GPU's planning budget, `auto` (default) favors measured complete-step speed, `performance` favors overlap and `memory` favors lower peak usage. Replan only at safe boundaries. Report the actual plan and qualify restart transitions on the original force backend.
- Screen known memory and strict execution constraints before initialization, restore writes or replacing a working plan. Confirm at binding. Demonstrate capacity through startup, save, fresh-process restart, replanning and teardown under the same per-GPU budget.
- The approved public [roadmap](docs/roadmap.md) records project direction and dependencies. Track live work in GitHub issues and PRs. The manuals remain authoritative for implemented behavior.
- Keep internal reports, handoffs, review notes, and planning artifacts untracked, including `docs/superpowers/`.
- Document user-facing behavior in the user manuals and implementation contracts in the developer manuals; consult relevant sections as needed. Separate maintained design documents require the project owner's explicit approval.
- Record confirmed, reusable repository conventions and design invariants in the relevant `AGENTS.md` within the same change; replace superseded rules and omit temporary discussion or proposals.

## Testing

- Benchmark reference switches must use plain callables that do not retain arguments; recording mocks can keep historical device arrays alive and distort memory/allocation timings.
- Revision benchmarks must verify the imported package root. Restoring source files with older timestamps can leave incremental-build binaries stale; use a fresh build directory or force recompilation before recording source/library provenance. Reuse untracked compiled extensions across checkouts only after checking their corresponding sources match, and record library hashes. Measure combined gains directly; do not add percentages from separate optimization rounds. Report component gains separately from complete-step measurements; median shifts within between-run variation are not confirmed throughput improvements.

- TI example windows record raw component energies, path direction and input/model
  fingerprints. Analysis checks each sampled Hamiltonian and cadence before
  integrating. Distinct window seeds and two quadratures do not establish
  equilibration, independence or convergence. Real HotPP TI validation remains
  isolated under tests/gpu_checks and uses external, untracked weights.

- Real HotPP integration checks run as standalone scripts under
  `tests/gpu_checks/`: the shared pytest fixtures mock Torch. Compare identical
  weights and retain an independent ASE-neighbor/FP64 reference for E/F/virial.

- Keep the P05/P06 Flash checks opt-in, pinned and separate from fast
  and TorchScript. Verify the actual fused route, reference weights and
  radial mode on one structure. Include numerical options in disk restart
  identity. Keep graph capture counts and current capacity out of it.

- Keep reproducible tests under `tests/` for public behavior, scientific definitions, and meaningful regressions.
- Batch related edits and [choose tests by risk](CONTRIBUTING.md#choose-tests-by-risk) for every PR, including roadmap work. Cover affected callers and existing behavior with a new feature disabled.
- For a PR that will land independently, use the highest applicable level.
  - **Documentation, comments or templates only.** Check content, links, structure and diff. Skip code tests.
  - **Local.** With known callers and unchanged surrounding contracts, test the public entry point and closest regression.
  - **Shared behavior within one subsystem.** Test the affected subsystem and its callers.
  - **Broad or uncertain.** If shared behavior changes across subsystems or callers are uncertain, run `python -m pytest tests/ -q` once on the candidate before formal review.
- For related code PRs delivered together, run focused checks per PR and one full suite on the final combined tree before merging the group into `main`. Record input commits and tree ID. An exploratory interaction check in round three does not require another full run.
- Keep all required independent review rounds at every test level. After fixes, recheck the findings and affected workflows. Repeat a full run only for broader regression risk. Reuse passing checks while relevant code, tests and environment still match.
- Record the risk level, affected workflows, tested revision, commands, results, skips and blockers in the PR. Explain reused evidence and flag incomplete runs.
- The isolated real-Torch sampling subprocess includes native spin checks; allow up to 3600 seconds for it to finish before treating a timeout as an infrastructure failure.
- Follow the [five stages](CONTRIBUTING.md#coordinate-across-sessions) by dependency. Before freezing the shared program, exercise real NEP and HotPP separately against corrected references on one large cell. Apply [roadmap acceptance](TESTING.md#roadmap-acceptance) per affected combination. Predefine limits for exact events, short-window numerical comparisons, long-run science and complete production costs. Review changed limits independently. Record each P18 decision separately.

## Pull requests

- For roadmap tasks, follow [CONTRIBUTING.md](CONTRIBUTING.md). Use a separate worktree and branch per PR. Assign implementation and independent review to different people or agents. Record the current revision, dependencies, checks and next action on the linked issue and PR so a new session can resume the task.
- Coordinate GPU reservations across tasks. Reserve all participating devices together and separate profiling from throughput runs. Report single-trajectory, multi-system and component results separately.
- Place validation where a supported operation introduces or can change an input. Reuse that check while its assumptions hold. A repeated check in an integration loop or a GPU-to-host synchronization needs a concrete failure it prevents in that workflow.
- When an edge case might block a merge, identify the simulation or extension workflow (or explicit API guarantee), how the failure is reached, and its effect. Include foreseeable input mistakes. Deliberately assembling inconsistent internal state without such a use case or guarantee is insufficient grounds for a blocker.
- Use GitHub (`bigd4/pydyn`) for new branches and pull requests. GitLab preserves historical merge requests and discussions.
- Agents may create branches, commits, pushes, and pull requests for requested work. Complete relevant verification and fixes, update the pull request, then hand off for review.
- Do not merge, enable automatic merging, or push directly to `main`; the project owner performs the merge.

## Force cache invariants

- Keep ForceEvaluator on the requesting side. Reject it and its subclasses
  as linear-combination components or registry models at construction and
  registration, including default replacement. Never unwrap a default model
  implicitly. Preserve recursive model grouping, ordinary Python providers,
  independent operator routes and dedicated evaluator adapters.

- Bind a stateless force definition once per trajectory. Factories create
  fresh providers, workspaces and neighbor services. Preserve repeated
  definition references within a binding by identity and return the ordinary
  evaluator and providers for backend selection. Limit internal diagnostic
  borrows to one actual provider on the calling device and stream. Copy
  retained values before the next call, input change, invalidation or scope
  exit. A fallback consumes the acquired forces once.

- Check neighbor coverage on the actual property routes before integration
  writes at public MD entries and after observer callbacks. Recheck the bound
  view at consumption. Its direction, image mode and radius must meet each
  model's needs independently of the master radius and skin. Preserve the
  NEP rounding guard. Filter wider HotPP inputs to directed physical edges
  before counting or batching, retaining each periodic image. Check external
  packet indices before device indexing or adding bead offsets. Updaters
  declare their property routes via `force_requests()`. Include MC energy
  providers even when MD only requests torques. Check current image coverage
  for the legacy CUDA list before initialization and integration. Revalidate
  at search when the cell may have changed.

- Candidate rows and images may persist until rebuild, while distances and exact geometry validity must be refreshed against current coordinates and cell. Native NEP applies its physical cutoffs to the whole candidate graph, including skin and larger shared requests. Preserve every image edge, row capacity and current-stream ownership.

- Resolve nested property intersections on registration, initialization,
  preparation, external full invalidation and before comparing a fresh MD
  driver's checkpoint identity. Probe candidates and check
  history without changing declarations or evaluating providers. Include
  retained energy and zero-weight terms. Freeze both registries of the legacy
  bias adapter. When optional outputs can change the physical provider set,
  exclude just that evaluator/model pair from request coalescing and omit
  its variable dependencies from the plan signature. Preserve write barriers
  and the actual cache dependencies for partial invalidation.

- Linear force composition owns scaled totals and unscaled component snapshots.
  Copy each child's borrowed arrays before invoking the next. Weight updates are
  atomic between completed steps and belong in cache parameter keys; coefficient
  changes invalidate wrapper and child result packets. Invalidation, failures, fresh
  calls and batch boundaries still reach all children. Extra component energy
  is opt-in; unknown providers retain checked execution.

- UFM pair parameters are immutable and explicit by unordered atomic-number
  pair. Include its optional energy shift in cache keys; shifting energy must
  not change force or virial. Preserve distinct image edges and full validation
  for unknown half-neighbor providers. Only exact built-in checked views may
  reuse current-geometry packet checks.

- Shared neighbors are explicit and trajectory-local. Collect component cutoffs
  before execution, build at max cutoff plus skin, and preserve full/half and
  periodic-image semantics during filtering. Never deduplicate distinct images
  by atom pair. Identical views are borrowed read-only arrays; enforce consumer
  geometry/capacity contracts directly or through exact built-in checked views,
  with exact geometry invalidation. Unknown providers retain full checks. External
  NEP uses PyDyn search and native descriptor/force kernels; keep the GPUMD
  search route for compatibility and parity checks. Sharing search is not a
  claim of faster total MD or a change to force composition.
  Shared CSR capacity is bounded by the master candidate maximum from rebuild;
  retain this bound through cutoff crossings and empty rows. Reuse master
  distances and compact masks once. Trusted built-in CSR access must not remove
  validation from arbitrary external providers or exact geometry matching.
  Candidate count/fill output is contiguous by center. Row-local canonical sorting may mutate only fresh owned search arrays; retain signed int64 image ordering, every edge, global-sort fallback for oversized rows, and CSR boundaries until rebuild. The frozen global sort belongs to test/benchmark tooling only.
  Candidate CSR/images may persist until rebuild; native NEP must apply its own
  radial/angular cutoffs to the entire graph, including skin and larger requests.
  Minimum-image sampling pairs filter candidate edges directly at the request
  cutoff, preserve rebuild-time ordering and exact FP64 distance arithmetic,
  and check images/duplicates/active-row capacity before caching. Do not create
  full filtered views or Cartesian offsets solely for pairs; refresh distances
  after geometry changes even when topology is reused. The frozen filtered-pair
  reference belongs to test/benchmark tooling only, never production routing.
  Empty legacy external CSR graphs use N+1 zero row offsets and capacity one; avoid CuPy bincount on an empty index array.
  Materialize filtered views lazily. Fused snapshot equality remains exact and
  falls back for unsupported storage. Fused neighbor status must retain finite,
  species, displacement and cell checks. Default cell_policy='lammps' uses the
  corner-motion skin rule on large fully periodic cells; nonperiodic cells use
  Cartesian displacement. Keep the affine fallback for small/multiple-image or
  mixed-PBC cells, and the explicit 'deformation' option. Atom windings are fixed
  at rebuild; never hide whole-cell motion by rewrapping during safety checks.
  Reuse host cell metadata only after exact device comparison of the current box.

- The legacy `CudaNeighborList` extension launches on the CUDA default stream.
  Bridge nondefault CuPy streams before coordinate search and after output
  conversion so force providers see the same complete neighbor topology.

- Search may capture a bounded prefix per row during the count pass, but the count must include every image edge. Preserve original scan order, FP64 distance arithmetic and signed int64 winding reconstruction. Rows exceeding capture capacity must use the exact fill search without truncation or deduplication. Scratch is per-call/current-stream owned and bounded; small systems and sizes beyond the scratch budget retain two-pass search. Frozen two-pass references belong to tests/benchmarks only.

- Cell-bin preparation may fuse checked FP64 winding and bin/ID arithmetic, but retain matrix-product arithmetic, the strict finite and |fractional| < 2**40 guard, floor/subtract/scale/clip order, signed integer images, and current-stream status ownership. Fixed-length histogram counting is allowed only for internally generated, clipped IDs with a proven allocation bound; arbitrary IDs retain generic validation. Fully periodic bounds are constants; mixed/nonperiodic bounds still use coordinate extrema. Unsupported storage or bin ranges retain the generic path. Search, skin and rebuild rules remain independent.

- Exact geometry status reductions use per-call, current-stream-owned flags. Preserve numeric FP64 equality (NaN misses and signed-zero equality), every coordinate/cell/species element, integer widths, generic-storage fallback, and independent PBC/parameter checks. Frozen mask reductions belong only to test/benchmark tooling.

- Bin-local atom ordering may use atomic scatter only as an intermediate permutation. Restore ascending atom index in each bin before search, exactly matching stable global argsort and capture prefixes. Inputs must be the internal producer's matching IDs/counts/offsets; scratch and outputs are current-stream owned. Oversized bins or unsupported index ranges retain global sort.

- Row-local sampling compaction preserves candidate order and exact FP64 image-distance arithmetic. Count only active neighbors; check duplicate destinations across chunks, images and capacity before publishing/cache insertion. Scan row counts only, keep the error word outside the scan, and retain current-stream scratch ownership. Missing canonical rows/unsupported storage fall back to candidate-mask compaction; frozen reference switches stay in test tooling.

- Native NEP force arrays borrow engine storage; copy them before retaining
  historical results. Result invalidation must also clear its fixed-cell
  metadata binding. The backend uses the legacy default CUDA stream only.
  Ordinary NEP calls cache the full native E/F/virial packet against exact geometry;
  independently compared species/cell/PBC snapshots survive result invalidation.
  Engine replacement must reset metadata. NPT cell-only updates must not rebuild
  species mappings. Fresh calls must clear old snapshots and publish only when
  explicitly enabled. Bias additions must never overwrite cached physical forces.
  Device-box builds keep geometry and expanded-cell matrices on GPU; the host
  reads only integer allocation/dispatch status. Preserve host-library fallback,
  reject unknown snapshot patch layouts, and invalidate neighbor lists on cell
  changes. Failed device updates must discard metadata snapshots before retry.

- Distinguish unknown dependencies or mutations (`None`) from explicitly empty sets. Default force caching requires complete state/context dependencies and parameter keys, with exact input equality.
- Use `CACHE_ALIASES` for both creating and matching input snapshots. Store
  each core field once per snapshot, keep extension paths exact and preserve
  separate snapshots for a composition and its children.
- Full result invalidation must reach every provider, including providers with no State dependencies. Cache snapshots must preserve container types and independently copy nested mutable inputs.
- Result invalidation must not replace independent neighbor-list safety checks. Optimized integrators must own saved forces and receive external state-mutation notifications.
- Keep force-property grouping, request lookahead and invalidation keyed by evaluator and provider identity. Preserve explicit routes, first-use order and unhashable providers. Retain owners while using their IDs. MC local energy differences require one actual provider for all requested terms.
- Property planning may expand requests only within explicitly declared read-before-write operators and provider input lifetimes; preserve operation order, time coefficients, and opaque predictor evaluations.

## Path-integral molecular dynamics

- Treat unwrapped bead arrays as primary. Publish their means to State after
  propagation and preserve internal modes when applying centroid constraints.
  Use physical bead masses, the orthonormal centroid normalization, and one
  full Cayley rotation per step between physical half kicks.
- With `RemoveCOMMomentum`, subtract one `kB*T/V` from `p_prim` for the
  whole system at every bead count. Use the actual centroid momenta in
  `stress_cv` and preserve the one-bead classical mechanical pressure in `p_cv`.
- Enforce per-bead neighbor validity on scalar and batch routes even with
  scheduled safety checks disabled. Keep distinct periodic image edges and
  own each bead's results/graph buffers before a provider can reuse them.
- Fixed-cell centroid umbrella adds `P*V` to the ring and `-grad(V)` to each
  bead. Own the merged packet and preserve the physical bead evaluator's routes
  and cache. Build coordination pairs on the current centroid and retain FP64
  through minimum-image selection and subtraction. Read `PE`, `U_bias` and
  `CV` from the evaluated frame for logging, with exact coordinate/cell/PBC
  checks and no force request. Reject centroid bias in PIMD MTK pressure runs
  before initialization or propagation. Keep the generic bias layer Torch-free.
- Derive separate trajectory-seeded streams for built-in ring initializers and
  PILE-L operators. Bind PILE-L from the actual operator sequence before the
  first integration, once per operator identity. Preserve explicit component
  seeds and random sources. On CUDA the default initializer uses the global
  stream; each unseeded PILE-L operator seeds its checkpointable generator
  from that stream. Explicit NumPy PILE generators draw on the host.
- In PIMD MTK NPT and NPH, bind each piston inertia to `P*N*kB*T_ref*tau_i**2`
  using the global atom count for N. Validate the populated bead layout
  against P and `state.local.n_owned`. Preserve
  that binding on in-memory copies and bath target changes. On restart, use
  the saved ring reference for an implicit initializer and validate an explicit
  reference against it. During initialization check the resolved
  bead sampling temperature against a bound piston before drawing noise.
  Reject a piston from the other mass convention before any initializer can
  change particle, spin or bead momenta.
- Drive the cell with the public centroid-virial stress numerator, the MTK
  correction on active normals and the shared external-work gradient or
  scheduled target. Couple affine flow only to the centroids. Use the shared
  MTK handedness and periodic-subspace checks for normal and shear components.
- PIMD MTK NPH retains the Nosé–Hoover piston chain and omits PILE-L particle
  thermostating. Report `H_RP/P` plus the piston kinetic energy, piston chain
  energy and reference-cell work for a static temperature and static controlled
  stress components. Schedules on inactive components leave that work binding intact.

## Dynamics package boundaries

- Defer automatic cyclic garbage collection while Python submits a CUDA graph
  capture; old CUDA resource destructors must run outside capture. Restore
  the caller's GC setting on success, begin/end errors and body failures.

- Optional execution integrations register immutable exact-class adapters from
  their own package. Core provider/hook probes must not import optional packages.
  Freeze registrations in prepared signatures; unknown overrides retain checked
  Python execution. Resident reference fallbacks preserve owned storage and
  consume acquired force packets once. Partial native/hybrid failures require
  fresh restoration; native counters advance only after commit validation.

- Preparation is instance-local. Until the S06 policy is implemented, keep preparation explicit. Under S06, automatic and explicit preparation share a plan. Only P18-qualified defaults may be selected automatically. Preserve live state views under automatic selection, honor checked execution and reject unsupported strict resident requests before advancement.
- Freeze operator structure and routing, but keep numeric arrays and thermodynamic targets live. Revalidate at public run/direct-step entry and after opaque callbacks; preserve request scopes, operation order, geometry notifications, failure locking and checkpoint restoration without plans. Trust built-in operators only against definition-time method identities; class and instance overrides must remain checked boundaries before subsequent work.
- When binding prepared step hooks, omit only the original empty `SimulationHook` methods. Keep their identities in the structural signature and retain checks after opaque callbacks.
- Ordinary operator dispatch and explicit `auto` and `checked` preparation
  share the private ordered program. Preserve each occurrence, actual
  evaluator, coefficient, effects and geometry boundary. Use the resolved
  substep's constraints. Keep reduction marks private and opaque steps intact.
  Under `checked`, skip request lookahead (also in a delegated
  `Ensemble.step`), generated dispatch, lowering, fusion and graph capture.
  Retain the selected force backend, provider checks and callback validation.
- Plain provider eligibility must work without importing the optional sampling or Torch stack. Plain ensembles may omit force_evaluator; device eligibility and opaque-boundary invalidation must preserve this contract. Device routes are identity-deduplicated from op_list; the ensemble evaluator only supplements compatibility checks and invalidation. Hybrid nodes retain their own evaluators. Resident binding requires exactly one actual operator evaluator and reports missing/multiple routes before allocation; preserve these reasons in hybrid preparation reports. Freeze the optional compatibility route in prepared signatures. Native resident execution owns its buffers, warms up independent data, and reports resident, hybrid and fallback coverage separately. Unknown operators remain checked Python boundaries; graph submissions are not kernel counts or throughput evidence.

- Resident NEP eligibility and plan validation compare the effective neighbor
  rebuild schedule. The first Python query may allocate the default shared
  Verlet list without a configuration change. Keep checks on schedule and
  binding edits, including after callbacks. Count diagnostic evaluations
  separately and preserve the committed sampling packet.

- Generated prepared call sequences bind only internally generated numeric names, never user source text. Preserve request context entry/exit, exception unwinding, opaque validation and callback order; empty requests need no context manager. Bound request-method changes invalidate plans. Keep a bounded interpreted fallback and frozen interpreter/fragment references in tooling. Precompute only static kernel arguments; retain current-array and returned-force checks before launch.
- Prepared NPT momentum/position fusion is restricted to the exact built-in normal-only sequence and supported FP64 storage/providers/hooks. Preserve ordered arithmetic, original time coefficients, units, MTK correction, current stream and owned outputs. Fallback after obtaining a force packet must consume that packet without a second force evaluation. Compare generic, plan-only and fused complete steps independently; keep fusion-disable switches in tooling.

- Native prepared affine executors validate current arrays before allocation/launch, own outputs, preserve separate geometry publication and request scopes, and use the current CuPy stream. Fuse coefficient preparation only with identical ordered FP64 arithmetic and disabled FMA. Missing optional binaries retain CuPy; installed broken binaries raise. Keep actual launch counters separate from checkpoint/scientific state and benchmark native selection against the preceding CuPy route.

- Fused chain kernels preserve fourth-order weights, subloops, dummy endpoints,
  operator order and device-owned checkpoint state. Keep the reference recurrence
  for unsupported layouts and numerical regression; do not drop validation or
  replace integration substeps for speed. Honor the current CuPy stream.

- Atomic NHC kinetic preparation may fuse power/division but must retain CuPy power rounding (use pow(p, 2.0) with CuPy default compilation flags, not p*p), the CuPy sum and post-sum unit conversion. Recompute from current momenta for every fourth-order substep; do not substitute carried or analytically rescaled kinetic energy across substeps. Custom thermostat implementations and unsupported storage retain their original dispatch.

- Diagonal NPT affine flow may bypass the eigensolve only for built-in normal-only barostat configurations and supported FP64 arrays. Derive this from component semantics, never a tolerance on current rates. Preserve the spectral fallback for shear/custom configurations, the zero-rate limit, MTK correction, stream ordering and owned outputs; compare full trajectories and deposited-history restarts at existing tolerances.

- Direct normal-only NPT coefficients are per-call temporaries. Preserve normal-rate summation order, the active-axis MTK denominator, projection of the trace correction onto the controlled normals, source unit/division order, and owned outputs. Retain matrix preparation for unsupported storage/configuration and compare against both matrix and spectral references.

- Fused box-momentum drives retain full/shear component extraction, ordered active-normal MTK summation, coupling order, and multiply-before-add updates. Reuse existing kinetic virial, static external-work gradient and dynamic volume calculations; do not replace the external-work model with instantaneous target pressure. Custom configurations, overrides and unsupported storage retain the component reference.

- Static external-work gradient fusion retains the original CuPy pivoted LU, determinant sign/log/exp and singular status, tensor work model, current-stream ordering and owned output. Read mutable pressure/sigma each call; zero pressure is not a shortcut. Unknown LU interfaces/layouts, explicit linalg error checking and unsupported work/storage must fall back to the original expression. Keep frozen reference routing in test/benchmark tooling only.

- Dynamics drivers, velocity and canonical-spin momentum initializers, and
  ensemble/operator implementations live under `pydyn.dynamics`.
- Use `pydyn.dynamics` public exports or its implementation submodules for
  dynamics imports. Do not restore `pydyn.simulation`, `pydyn.initializer`,
  `pydyn.ensembles`, or top-level dynamics class aliases.
- Keep State and its extensions, contexts, force evaluation, observers, and
  structural protocols shared. Preserve lightweight package and plugin imports.
- Keep dynamics, Monte Carlo, and minimization driver semantics distinct;
  compose embedded MC updates through the updater protocol.
- Refresh magnetic MC site indices on external sampler synchronization,
  including in-place active-mask changes. Reuse validated indices between
  synchronizations without scanning the mask on each proposal. Checkpoint
  energy refresh must preserve the random stream and attempt counters.

- Classical `MTTKNPT` and `MTTKNPH` count each coupled normal group, independent
  active normal and active shear as one piston thermostat degree of freedom.
  With all three normals active, `couple="xy"` gives two. Reuse a copied piston
  only when its layout and coupling match. Check both before initialization
  writes and at public run/step entry, including the NPH-to-NPT transition.
  Match the receiving operator's piston chain length. Each of `R`, `xi` and
  `p_xi` has `pchain` physical entries plus a unit-mass, zero-position,
  zero-momentum dummy. Preserve compatible chain history during ensemble switches.
  Use only schedules on the piston's active stress components when binding
  reference-cell work, selecting the pressure drive and reporting static energy.
  P02 and P06 record the current implicit static load binding on preparation.
  Under R05, bind a changed static target at the next propagation entry
  or explicitly at a completed boundary. Preparation must leave it pending.
  Rebuild its reference work once at binding, preserving particle
  state, piston inertia and momentum, and thermostat chains. A scheduled active
  target uses the current step's stress. A new driver adopting a copied piston must validate the saved
  static binding against the requested active targets before initialization writes.
  Compare finite static targets to the bound active components in eV/Å³ with
  a tolerance of two adjacent FP64 intervals for both live changes and copied
  pistons. Equivalent unit conversions retain the original work reference.
  Keep all stress schedules available in the global context.
  `SimulationContext.update_target_stress` replaces only the listed schedules.
  Omitted components retain their units and simulation clock. Direct assignment
  replaces the entire specification. Reject missing active components before
  publishing conditions, writing state or preparing the resident drive.
  Coupled normals require equal resolved pressure targets. Check the current
  values before any step hook or operator writes state, without reevaluating schedules.
- Classical `MTTKNPH` keeps the piston chain. Its extended enthalpy includes
  reference-cell external work for static stress and piston temperature. An
  overridden constant schedule evaluator must be treated as scheduled. Use the
  shared driver check for cell handedness. Validate controlled-axis periodicity
  and any copied piston's coupling and target binding before initialization writes.
  Only initialization may create a missing piston. At every NPH step, require
  the piston and establish the current pressure stage before step hooks or operators
  can write state. MTK pressure components use laboratory Cartesian axes.
  Every axis of a controlled component must lie in the span of the cell rows
  selected by PBC, independent of their order.
  Fresh piston masses require a finite positive reference temperature. Particle
  momenta may be zero.
- Classical MTK pressure specifications use the current
  `validate_specification(self, context, *, defer_custom=False)` override contract.
  Pass the keyword through when a custom configuration delegates to the base class.

## Public state and thermodynamic contracts

- `State.from_atoms()` converts ASE atomic momenta to amu·Å/ps by default.
  `momentum_units="pydyn"` preserves explicitly supplied PyDyn values. Missing
  ASE momenta import as zeros. Checkpoint frame export uses the inverse conversion.
- Extension names must not shadow State data/methods or use private names.
  Replacing a registered extension is supported; removing an unregistered name
  must leave core state untouched.
- Force capability lookup follows instance declarations and the full MRO,
  ignoring only the base ForceModel placeholder. Preserve explicit empty and
  unknown (`None`) declarations and explicit registry routing precedence.
- Maxwell initialization rescales the full 3N momentum space before driver
  constraint projection; do not substitute reduced DOF before that projection.
  For a reproducible classical Maxwell reference, seed CuPy on the current
  device before initialization. `Simulation.trajectory_seed` controls PIMD
  streams. Check startup hashes and repeated measurements before long runs.
- `State.volume` is nonnegative and remains a device scalar for a populated box;
  backend handedness/geometry validation remains independent.
- `transform_cell_basis` supplies one implementation of optional Niggli (3D)
  or in-plane Gauss (2D) reduction and independent right-handed conversion for
  array callers and ASE import. Return an owned FP64 cell and an int64 row
  map `U` on the input box's backend and device, with `H_new = U @ H_old`.
  Pure reduction preserves handedness and nonperiodic rows. Apply the result
  when constructing a State. Copies, restoration and dynamics use its stored basis.
- Classical MTK pressure control requires a finite, positive signed cell
  determinant at initialization and public `run`/direct `step` entry, including
  with a copied piston. Check once per call across backends. Custom components
  that write the cell must preserve handedness.
- Fixed-spin `magnetic_moment` means dimensionless normalized magnetization.
  Spin NPT temperature reuses the extension's direction-based estimator and
  zero-denominator handling.

- Native prepared chain loops retain fourth-order times, current-state kinetic recomputation and the exact CuPy sum per atomic substep. Compile kinetic pow/division with CuPy-compatible default FMA flags separately from non-FMA chain recurrences. Validate all current arrays before mutation, own scratch per call/current stream, preserve validation and custom helper overrides, and invalidate plans when helper identities or weights change. Whole barostat loops may use one kernel; do not carry atomic kinetic energy between substeps. Verify actual chain calls and compare against the affine-only baseline using test tooling.

- Native thermostat scale/next-terms fusion must round and publish updated FP64 momenta before pow/division and preserve the separate CuPy sum on every substep; never replace it with scalar kinetic rescaling across substeps. Fused physical-plus-kinetic virial addition precedes component extraction with the original rounding; defer only built-in pure component extraction, preserving custom callback order and unsupported-storage fallback. Benchmark cumulative variants against a frozen pre-change source/binary on one GPU.

- Explicit device preparation owns resident state/extension buffers and preserves the State object identity. Arrays are live views; historical results require independent copies. Preparation/clearing may rebind arrays, and same-layout replacements import only at public boundaries. Shape/dtype/device/species/PBC/configuration changes invalidate plans. Never permit concurrent external writes, expose graph workspaces as historical force results, retry partial execution, or serialize graphs/pointers into checkpoints. Auto-mode array ownership remains unchanged.
- Resident thermostat graphs bind owned arrays directly and retain original CuPy reductions and fourth-order substeps without staging copies. Warmup uses independent data; capture never replays a live trajectory. The bounded FP64 BLAS/LU bridge must match verified CuPy arithmetic and preserve full tensor external work. Native loops use active-environment LibTorch, a versioned NEP candidate ABI and explicit stream dependencies. Report resident/hybrid/fallback coverage and every Python/readback boundary; explicit attach schedules and verified built-in observers determine native chunk boundaries; unknown legacy observers retain per-step dispatch. Verify original method identities for schedules, contexts, constraints and observer dispatch, including class-level overrides; later changes invalidate a prepared native plan.
- The PyDyn-owned masked_pairs_v1 protocol retains stable prefix ordering, per-row capacity, integer-image and duplicate checks before model execution. Invalid padding uses legal indices and must be masked before singular arithmetic; valid lengths remain device scalars. Legacy artifacts are not implicitly converted. Captured model outputs require independent boundary/history copies, and static commits revalidate all outputs. Checkpoint protocol metadata and model identity must agree across backends. Temperature ramps retain reference-temperature chain masses and resolve current targets each substep.
- Large parametrized trajectory comparisons must collect finished simulation cycles and release unused CuPy/Torch allocator caches between independent cases; GPU allocations alone do not trigger Python GC. Keep this cleanup outside benchmark timing windows and do not reduce fixtures or tolerances to hide accumulated-memory failures.

- Sampling scientific definitions belong to pyGAS. Resident MD loads original static pairs_v1 TorchScript artifacts without model recognition or replacement formulas; pass zero-copy owned Tensor views and retain the explicit host edge-count boundary for dynamic shapes. Freeze the complete serialized model at public boundaries, preserve configured CV dimensions, original input dictionaries and output/history ownership, and keep deposition/masked compatibility modes on their declared fallback paths. Compare PyDyn and GPUMD engines using identical model artifacts and matched LibTorch builds; separate model execution, handoff and MD costs.

- Resident thermostat graph lifetime and cross-stream ordering use the native DeviceGraph last-launch event, including launches from the C++ loop. Synchronize through that owner before releasing captured Python arrays; do not attach a second CuPy event to the native graph wrapper.

- Frontend callback schedules live in pydyn.observers and are shared by generic/prepared and resident execution. Simulation.attach wraps callback(sim) with a positive interval on total completed steps; no implicit step-zero invocation. Freeze registration, interval and wrapped callable identity in prepared signatures. Explicit schedules permit batching but never bypass post-callback validation, state publication, commit order or failure locking. Preserve per-step behavior for unknown/overridden legacy observers. Executable notebooks keep outputs cleared, portable inputs, explicit units and a model-free teaching route; original pyGAS artifacts remain external.

- Pointwise operator compilation lives in `pydyn.dynamics.compiler`. Lower only exact supported original methods or explicit immutable `PointwiseProgram` descriptions; never interpolate user CUDA/Python text. Preserve `op_list` order/time coefficients, FP64 operation order and explicit original FMA behavior. Force requests, geometry notifications, opaque callbacks and reductions are fusion boundaries. Preflight current device/layout/aliasing before writes, bind current pointers on every launch, and consume acquired forces only once on fallback. Compile/warm up independent scratch data and freeze program configuration in the execution signature. Report actual generated regions separately from the existing specialized resident NPT executor; fewer kernels do not establish whole-step speedup.

- Native NPT operator programs are lowered by `dynamics/compiler/npt.py` from actual `op_list` order and coefficients, not ten fixed indices. Keep source-index reports, explicit force/geometry barriers, exact runtime geometry checks, original reduction order and per-substep kinetic recomputation. Unknown/overridden operators or configuration methods must not enter a native plan, including through the legacy fixed-pattern fallback. Only known immutable provider routes permit prepare-time request coalescing. Graph slots and chain time arrays follow the compiled list; preserve state publication, callback, failure and checkpoint ownership contracts. Validate extension operator-plan ABI and never replace a running program. Benchmark the general native plan against the same-card frozen specialized backend separately from Python dispatch gains.

- Rejected optimization evidence is maintained in the developer manuals under negative optimization results. Do not restore staging thermostat graphs or native-plan momentum/position fusion without a changed premise and same-GPU paired throughput evidence. Native operator-plan ABI 4 uses one timestep per instruction and separate momentum/position nodes. Retain resident graphs and public compatibility contracts; historical null results for Python dispatch do not establish that shared arithmetic can be removed from the current resident backend.

- GPU suites that launch real-Torch/example subprocesses need a CUDA compute mode that permits parent and child contexts on the same allocated GPU. Use scheduler job exclusivity with shared/default CUDA compute mode, not EXCLUSIVE_PROCESS; cudaErrorDevicesUnavailable from a child is an allocation failure, not a numerical regression.

- Explicit state-only PointwiseOp may lower to a native NPT graph instruction. Preserve each coefficient, ordered stores and coordinate-write geometry boundaries; do not invoke Python per step or infer force validity from momentum changes. Capture on stable resident addresses after independent warmup, retain kernel/graph ownership, and record reduction slots independently of appended pointwise graphs. Reject overridden metadata/descriptors and freeze the immutable program in the plan signature. Unknown operations retain explicit fallback.

- Continuous and hybrid native programs share the instruction cursor. A Python boundary must be explicitly acknowledged after its checked callback succeeds; a failed or pending boundary cannot restart or replay a step. Step counters, sampling commits and observers remain outside mid-step resumes.

- Atomic NVE/NHC/Berendsen device plans use the common operator loop with optional original static pyGAS; pressure state is not an eligibility requirement. Preserve the atomic kick FMA and Berendsen power/sum/units, zero-temperature identity and clip-before-sqrt order. Missing sampling skips pair/model work without weakening NEP validation. Replacing a State extension invalidates resident bindings.

- Canonical-spin native nodes freeze the active mask and active DOF, but read current spins, momenta and validated inertias. Preserve ascending active-site compaction, inactive zeros, and a fresh original-order kinetic reduction for every thermostat substep. Magnetic providers keep checked Python requests and explicit hybrid reports; never substitute a whole Python step behind a native report.

- SIB native graphs retain the original component formula and own every captured prefactor/noise/predictor buffer through the last graph event. Preserve one CuPy random draw and two checked magnetic requests per SIB node, with an independent State.copy predictor and the same noise reused in both stages. Mid-step handoffs never commit history or observers; complete checkpoints preserve the supported trajectory-owned CUDA noise generator on a matching backend.

- Plain-provider eligibility checks must not import the sampling/Torch stack. The continuous native NEP neighbor adapter requires full three-dimensional PBC; other domains retain checked provider boundaries. Derive pressure resources from actual pressure operators rather than an ensemble label. Benchmark Heisenberg fixtures explicitly: CuPy axis-unique comparisons can dominate provider time, so a two-spin scheduling fixture is not a production-throughput proxy.

- Validate chain dimensions and storage before graph warmup/capture. Re-preparation refreshes canonical active DOF before freezing metadata; it must not silently reinitialize chain masses or history after a mask change.

- Exact-class pointwise registrations are immutable state-only IR contracts; no inherited registration or arbitrary source compilation. Freeze registration identity and effect validity in prepared signatures. Opaque local operators terminate property lookahead and fully invalidate providers before/after invocation; validate/rebind before cursor acknowledgment, retain geometry notifications, and lock partial failures even without sampling hooks. Static graph submission counts must not be reported as kernel counts or throughput evidence.

- Legacy registry compatibility adapters refresh live routes/capabilities/dependencies before cached or fresh requests; constructor-time dependency unions must not certify later provider routes. Prepared routing still remains frozen.

- Legacy composition must preserve opaque physical cache-policy overrides. Error hooks execute at checked failure boundaries rather than native MD; preserve their overrides and freeze their method identities in prepared signatures.

- Portable WSL helpers require caller-selected environments and derive site-packages from the active Python version. Vendor algorithm/user resources deterministically; keep machine-specific upstream validation archives out of the tree and retain pinned source links.

- The TI example analyser requires at least two retained samples and two nonempty blocks in every window, and finite means and standard errors. Reject invalid statistics before reporting free energy; this minimum does not establish independence or convergence.

- Fixed-nominal SIB fields use m=nominal_mu*vector even at nonunit midpoints.
  SpinExtension copies must preserve independently owned vector/magnitude/inverse
  arrays exactly and call subclass constructors with the original spins keyword.
  Zero-moment markers keep geometry and zero directions. Eager SOC freezes a
  private model copy while retaining fresh raw-moment gradients; request full
  magnetic_forces and publish SPIN_TORQUES=nominal_mu*F_m once. Filter validated
  full neighbor packets at the strict model cutoff using current FP64 geometry.
  Preserve directed edge order and distinct images. Never reuse HOTPP derived
  input dictionaries/graphs or substitute internal feature formulas. Legacy
  TorchScript spin models use scoped unoptimized execution for every request
  so earlier direction or geometry calls cannot drop later radial derivatives.
  Real Torch spin-field tests run separately under tests/gpu_checks/spin_fields
  to avoid Torch mocks.
