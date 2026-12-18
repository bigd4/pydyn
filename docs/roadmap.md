# PyDyn refactoring roadmap

**Version 1 · Updated 2026-12-18**

The production goal is to advance **one large molecular system** for a long
physical time with NEP, HotPP or another machine-learned potential. Measure
wall time to reach that physical time, scientific agreement and peak memory.
Track independent-system throughput separately.

This page describes planned changes. The architecture specification
([English](architecture.md) | [中文](architecture_zh.md)) defines the
cross-module contracts. Consult the [manuals](README.md) for
current behavior. Follow the [contribution workflow](../CONTRIBUTING.md) for
ownership, validation and handoff. Look up a task ID in
[issues](https://github.com/bigd4/pydyn/issues) and
[pull requests](https://github.com/bigd4/pydyn/pulls) for live status.
IDs are stable references, independent of GitHub numbers.

## Design decisions

- Keep Python composition and specialized CUDA execution. Keep CuPy and the
  Torch model boundary. A full Torch migration, removal of CuPy and a TorchSim
  compatibility layer are outside this roadmap.
- Public APIs may change. Update callers, both language versions of the
  manuals and examples together. Describe how to migrate.
- P02 unifies complete restarts on the driver NPZ, including biased MD.
  Retire the separate paired API and manifest format without a compatibility
  reader. Keep the atomic frame and component companion exports. PyDyn owns
  publication and pyGAS supplies its bias history and force packet through
  the same component contract before and after plugin extraction.
- R06 replaces loading into a caller's driver with one strict `resume`.
  A fresh process reconstructs the archived program and its registered
  state from versioned records and verified external bindings. Separate
  `start`, `fork` with explicit transfers and offline `inspect` from resume.
  Readers may drop legacy checkpoint formats. Reject unsupported versions
  before mutating live state. The first refactored release requires the original
  force backend for each route. Qualify changes to the dynamics execution
  mode, fusion or memory plan on restart under S08 and S10. An output
  failure stops the trajectory.
  Resume only from the last trusted checkpoint on a fresh driver, as defined
  in [S08](architecture.md#s08-failure-and-restart).
  Verify the supported format on disk in a fresh
  process against a continuous run, including the first resumed step, output
  cadence and the next stochastic or deposition event where applicable.
- Move pyGAS to an independently installed and released package. PyDyn owns
  the physical state, force composition and lifecycle hooks. pyGAS owns its
  scientific definitions, history and plugin implementation. Keep the
  existing bundled path working until the cutover.
- Retain small-cell, all-pairs reference and empirical-potential workflows for
  correctness and fast checks. Use real large-cell ML potentials for tuning.
- Define the physical sequence once in Python. All execution paths consume
  the same ordered program. R01–R07 implement this architecture across
  execution, force evaluation, reuse, trajectory progress, observation and
  persistence, with automatic GPU memory planning for eligible regions.
  Keep an independent numerical reference for validation.
  The interface work stops at the model boundary. PyDyn and HotPP can
  evolve the adapter together without committing to current model internals.

## Phase 1. Establish trustworthy references

The five phases describe milestones. Use each task's dependencies to decide
when to integrate it. Start independent work earlier and reassess the
remaining tasks at each milestone. Follow the contribution workflow for
incremental checks and independent review.

Start P01–P06 in parallel, prioritizing P01. P11 can start immediately.
Reproduce each defect through a public operation on the original revision.
Keep the original for diagnosis and use the corrected revision for scientific
and performance comparisons. Withhold claims for any workload whose
interactions or reference results cannot be verified.

| ID | Work | Evidence for acceptance |
| --- | --- | --- |
| P01 | Validate neighbor coverage at every force entry | A too-short supplied view fails before integration writes. Correct and larger shared lists reproduce edges, energies, forces and virials. |
| P02 | Define failure, commit and save boundaries | Pass candidate step and time, resolved conditions and their clock to updaters and history hooks. Adapt bundled pyGAS in this change. Keep public progress at `k` until all commits succeed, then publish `k + 1` once. A partial force failure or failed commit locks the driver without observation, saving or retry. Post-commit output failure preserves completed progress but locks the driver. Under S08, also check failed save validation, writing and atomic replacement. Recover the previous file in a fresh process. Retain these cases for R04. |
| P03 | Route requests and invalidations by instance identity | Distinct but equal providers receive their own properties. A repeated reference to one provider is evaluated once per request scope. |
| P04 | Keep valid execution plans when reading observables | Reading conserved quantities preserves the trajectory and plan. Count observer evaluations separately. A real scheduling change invalidates the plan. |
| P05 | Establish large-cell benchmarks | For NEP and at least one real HotPP route, record entry point, actual backend, model and library fingerprints, precision, initial state, timestep, event and save schedules. Compare each against its own corrected reference. Interleave no-output, production and frequent-observation runs with matching controls. Include output and saves. Separate startup, ordinary steps, neighbor rebuilds, graph changes and compilation. Keep [capacity diagnostics](#edge-capacity-across-phases) distinct from throughput. Report variation, time per complete step, simulated time per day, evaluations by purpose, bytes transferred, waits and peak device memory. |
| P06 | Validate pressure control and restart | Check partial-axis coupling, pressure units, extended variables and fresh-process continuation using the supported format. Include the static-load change below. |

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P11 | Independent | Build optional modules reproducibly. Verify the installed package and separate missing modules from broken installations. |

P02 migrates the bundled adapter, examples, manuals and tests to the
[driver NPZ](architecture.md#p02-driver-npz-checkpoints). Compare
[enhanced sampling restarts](../TESTING.md#p02-driver-npz-checkpoints)
with continuous controls across deposition, output and pressure changes.
Preserve physical model history, controller progress, the committed bias
packet, shared thermostat slots and output cadence. Check bias hook order,
explicit ring reference temperatures and nested sampler sharing before
applying saved state. Verify established piston and chain masses after
bath changes. P06 expands [pressure restart checks](../TESTING.md#nonhydrostatic-npt-restart)
to directional loads and equivalent units.

P02 also covers two correctable startup errors. Supply a missing bead
initializer for PIMD MTK or a missing temperature for standalone MC and
retry on the same driver. P02 permits retry only for preflight failures
the driver can prove safe. R04a retains these [startup checks](../TESTING.md#r04a-fresh-trajectory-startup)
and adds a missing temperature for Maxwell velocity initialization.

**Pinned HotPP Flash calibration.** Preserve the original P05 NEP and
TorchScript results, including diagnostic failures, and the P06 EMT and
NEP controls. Add one real short-range model on one large periodic cell
using [HotPP 6533fdb](https://github.com/tensor4627/HotPP/tree/6533fdb20cc7699089812534ac921fc218e9d7f2).
Use the [same inputs and independent reference](../TESTING.md#pinned-hotpp-flash-inputs)
for these additional checks.

- P05 measures complete NVE steps, energy drift, integration order,
  neighbor rebuilds, graph recaptures, output and disk restart. P06 checks
  directional NPT, pressure and an update saved before binding. Compare
  independent runs and fresh-process continuation on the original backend.
- Keep the original radial network and inline interpolation separate.
  Test compensated projections separately before considering them.
  Track actual fused layers and model identity. A change of revision,
  precision, model or backend requires new evidence for that combination.
- Use these measurements to inform P09 edge capacity and R07 workspace
  planning. Include simultaneous live allocations during graph replacement.
  P12 still owns the versioned adapter. P13 (Native CUDA) and P14 (Flash)
  qualify their own complete trajectories, independently. Retain fast as
  a comparison route. Compare matched full MD runs before any P18 decision.

**Acceptance across time scales.** Use P05 and, for pressure control, P06 to set the S10
workload lengths, reference versions, tolerances and limits on performance
regression and memory by model, precision and workload before inspecting
candidate results. Document and independently review any revision.

1. Match physical operations, step and event identities, order, draw reuse,
   commits and failure boundaries exactly. Verify one owner per global ID
   in each layout. Check each output against its configured global cadence.
2. Compare short windows with an independent reference and repeated runs
   on the same path. Check energy, force components, full virial,
   constraints, the first resumed step, next scheduled event and short-window
   endpoint. Retain any declared bitwise guarantees.
3. For long runs check NVE drift and timestep convergence, or equilibrated
   NVT and NPT distributions with uncertainty accounting for correlations.
   Use ensemble-specific observables for other workflows. Long-run statistics
   cannot excuse a first-step error. Long-run atom-by-atom agreement is
   required only where promised.

P06 records the current reference for a deformed nonhydrostatic cell.
Change one independent static pressure target with `update_target_stress`
at a completed step. Capture the pending load and the applied load, which
current `sim.prepare()` can bind. Compare both disk restarts to their
matching uninterrupted controls. Verify clocks, untouched targets,
reference cell, external-work gradient, next piston half-step and
subsequent cell. Equivalent units must preserve the reference.
Use that applied-load reference for the **explicit** operation in R05.
Preparation alone must then match the pending case.

## Phase 2. Migrate State on one GPU

**P07** requires P07a, P07b and P07c. Start P07a after the four fixes.
P05 can continue in parallel. A task involving pressure control also
requires P06. Single-GPU runs allocate no communication resources. M01–M08
implement and qualify distributed execution.

Use a temporary State integration branch. Give each migration PR its own
branch, worktree and independent review against that integration branch.
Split the module migrations into separate PRs. Keep transitional aliases
on the integration branch and its topic branches only. If a module fails,
fix or revert it there and defer alias removal. After P07a5 and integrated
acceptance, submit one P07a PR to `main`. Only the owner merges.
Review P07b and P07c separately.

| Part | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P07a1 | P01, P02, P03, P04 | Bring forward the core of R06a. Give S01–S02 fields stable IDs, versions, units, axes, owners, aliases, persistence rules and cache dependency names. Trace one authoritative live value per field through copy, binding, invalidation and recovery. |
| P07a2 | P07a1 | Put positions, momenta and masses under `state.local`. Check `state.local.n_owned` equals `state.n_global` and `state.box` remains shared. Temporary aliases must follow the same storage even after rebinding. |
| P07a3 | P07a2 | Drive copy, restore, device binding and force dependencies from those declarations. Verify independent copies of initialized states, shared slots within each copy, same-layout replacements, force invalidation after edits and valid forces after restart. |
| P07a4 | P07a3 | Use separate PRs for dynamics, models and neighbors, MC and minimization, the sampling adapter, examples and tools. Migrate tests with each module. For each use of `state.N` select the relevant owned count, global count or model extent. Compare each module with its reference. |
| P07a5 | P07a4 | Remove top-level atom aliases and remaining legacy calls. Check examples, tests and tools, update both language manuals and document migration. Verify integrated dynamics, copies, binding and disk restart using the supported format. |

| Part | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P07a | P07a5 | Review the combined change. Require the full integrated checks and the view cases below. Verify a clean single-GPU installation and no dependency on transitional names or legacy checkpoint readers. |
| P07b | P07a | Declare operator inputs, writes, evaluator routes, model views and result scope (S03–S05). Cover a regular Python provider and separate center, dependency and derivative mappings. Adding the provider requires no integrator or native loop changes. |
| P07c | P07b | Bind execution scope before initialization or restore (S03, S06, S08–S09). Mark substep reductions and event boundaries. Verify direct steps, runs, prepare, clearing and restart. Reject unsupported partitioned routes before mutation. No implicit collective on attribute reads. |

For P07a and P08 check the first run, segmented runs, direct steps,
callbacks, explicit preparation, clearing and restore. The `State` handle
is stable within each driver. R06 resume creates a new driver and handle.
Reacquire local arrays and slices on callback entry and after
each such operation or rebind. Preserve supported edits made during valid
access. Check Verlet and NPT against independent historical copies. Apply
the same rule to `auto` and relocate atoms by global ID after migration.

## Phase 3. Prove the shared program with both models

Once P05 and minimal R01 and R02 implementations are available, run the
same single-GPU NVE Verlet sequence on a large cell with real NEP and at
least one real HotPP backend. For each model compare geometry, active
edges and images, energy, force components and full virial with its own
corrected baseline and an independent numerical reference. Trace requests,
actual calls, copies, waits and complete-step time. Include ordinary output,
a checkpoint on disk and a fresh-process restart on a verified path.

Require this evidence to freeze the shared interfaces and extend dependent
optimizations. Keep native NEP and hybrid HotPP implementations behind
the common request and result contract. If the second model needs a
different integration loop or loses its specialized path, retain the
verified implementation, revise the boundary and repeat the comparison.
This check can precede R03 reuse, P10 and P12–P14 qualification, full
R06c recovery, graph capture and performance claims. Independent work
can proceed while the interfaces are provisional.

P09 supplies the capacity checks for R03. R04 can progress in parallel.
R06a extends the early field declarations as soon as P07a lands.
This early start leaves full R06c recovery acceptance in Phase 4.

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| R01 | P07 | Translate Python composition into one ordered program (S06). Execute it directly and lower eligible regions. Trace each region to source operators. Compare requests, coefficients, constraints and reductions with an independent reference for Verlet and each enabled NPT substep. Preserve custom Python boundaries. Verify `checked` bypasses execution optimizations. |
| R02 | P07b | Separate model definitions, trajectory bindings and results (S04). Interleave two trajectories using one definition. Verify the public reads and history cases below. Check explicit borrowing across nonblocking streams, output bindings and fallback without a second evaluation. |
| P09 | P05, P07, R02 | Measure candidate and physical demand, including row maxima, per consumer. Separate owned atoms, contributing centers, input slots and allocated capacity. Propose an initial reserve and prove exact counting through cutoff crossings and overflow before unsafe writes. See [capacity checks](../TESTING.md#dynamic-edge-capacity). |
| R03 | R01, R02, P05, P09 | Pass valid results between consumers (S04–S05). Only under S10 cold-start assumptions require `2n` force uses and `n + 1` evaluations for `n` Verlet steps. Compare forces, energies and full virials after public edits, weight changes and cutoff crossings. Measure public snapshots separately from internal copies and waits. Keep exact checks at untrusted boundaries. |
| R04 | R01, P02 | Give the trajectory sole authority over commit and failure (S03, S08). Queue saves until required work completes and distinguish edits at the same step by revision. Schedule an update, bundled bias deposition, observation, callback and save together. Compare direct, segmented and prepared runs. Verify one deposition, the observed clock, first error and last trusted generation in the P02 cases. |
| R04a | R01, P02 | Apply [three startup stages](architecture.md#r04a-fresh-trajectory-startup) to MD, standalone MC and minimization (S03, S07, S08). Isolate initialization from resource preparation. Verify safe correction, cleanup, locking after possible scientific effects and restore without reinitialization. |

**R04a acceptance.** Complete this part of R04 in its own implementation
PR with independent review of the [startup checks](../TESTING.md#r04a-fresh-trajectory-startup).
R04 requires R04a for completion. Both can start after R01 and P02.
Use the scope bound by P07c before startup or restore. Carry the same
checks into P08 for explicit and implicit preparation and warmup, R06b
for random streams, R06c for restart, R07b for known budget conflicts
and M03 for agreement across ranks. Each task verifies its own routes.

**R02 acceptance.** Test these cases on the supported routes.

- `sim.get_forces()` returns an independent snapshot of the force valid
  for dynamics. If the route is ambiguous and has no declared default,
  require `route`. Check the weighted total by default. Select an unscaled
  `component` with `sim.get_forces(component="bias")`. Reject unknown
  routes and components. Reuse a valid pre-deposition packet without evaluating or
  depositing again. Refresh stale results only where supported. Otherwise
  reject the read. Check energy and virial where offered. Edit and retain
  snapshots across steps, plan changes and same-layout replacements
  without affecting caches or the next step.
- Evaluation may update caches. Commit scientific history only at the
  designated physical event. Compare runs with and without extra logging.
  After a rejected MC trial discard its proposal and preserve accepted
  history while advancing attempt and random counters. Avoid per-step
  history copies for stateless models.

### Edge capacity across phases

Follow [S05](architecture.md#dynamic-edge-capacity) and the
[acceptance cases](../TESTING.md#dynamic-edge-capacity). P05 supplies
measured examples of a neighbor rebuild without a model resize and a
resize without a neighbor rebuild. Record the actual trigger and cost.
Short diagnostics neither set a universal reserve nor qualify a default.

- **P09** estimates initial demand from the input and available thermal
  or historical data. Publish assumptions and observed error against an
  independent trajectory. Even if the estimate is low, count all edges
  and respect every write bound. Deliver these checks with separate storage.
- **P12** negotiates explicit preparation and per-call active lengths.
  Demonstrate in-capacity updates, exact overflow reporting and safe
  rebinding or rejection for each supported binding. Use a verified
  checked route only when the requested policy permits it.
- **P14** qualifies the Flash implementation of P12 independently of
  P13. Exercise real weights on a changing graph. Verify zero recompiles
  and recaptures due to in-capacity changes, then correct growth and
  reuse. Evaluate device-side lengths to skip padding and separate
  edge-dependent compilation from fixed regions where beneficial.
  Measure the cost of compilation enabled and disabled when supported.
- **R07** selects and budgets reserves. R07a identifies allocations,
  R07b screens plans, R07c tracks outstanding consumers, R07d switches
  affected bindings and R07e qualifies the combination. Compare measured
  capacity levels against growth on demand under the same per-GPU budget.
  P09, P12 and P14 can use separate storage before the planner is ready.
  Require P14 for R07e on Flash, and M08 only for distributed claims.
- **P18** decides per combination using matched long runs. Require both
  stable-window and complete-run costs, including any recompilation and
  growth. Keep the qualified reference if the candidate fails the
  applicable release checks.

## Phase 4. Qualify single-GPU production routes

Start with separate storage. Certify the actual model backend, execution
mode, event schedule and restart together. P08 can proceed independently
of the memory planner. As soon as a combination meets P18, it can ship
independently of other models, distributed execution and optional sampling.
Keep unsupported routes disabled and retain a qualified fallback if available.

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| R05 | R03, R04, P04, P06 for pressure control | Separate read-only observables, controllers and writers (S03). Declare initial settings and typed updates, order conflicting writes explicitly and coalesce reads only within unchanged dependencies. Verify snapshot independence, bounded buffering, writer confirmation and stop on failure. Check the S10 weight and pressure cases below. R06c verifies continuation. |
| R06 | P07a, R04 | Deliver [self-describing checkpoints](architecture.md#r06-self-describing-checkpoints) and fresh-process reconstruction (S02, S07–S09). Share field descriptions across copies, migration and restart. Address draws by physical event and qualify streams for every supported stochastic route. |
| R07 | P07b, R06a | Derive required copies and safe storage reuse from the program and current bindings ([S11](architecture.md#s11-automatic-gpu-memory-planning)). Apply per-GPU budgets to all three memory modes. Complete and qualify the applicable parts below. Preserve a checked path with separate storage. |

Apply weights immediately. Bind a pending static pressure at the next
propagation entry or explicitly at a completed boundary. Preserve the
reference on withdrawal before binding. Reversing an applied load is a
new change. Rebind dependent plans safely. Require repeated preparation,
clearing and recapture on started or resumed trajectories to leave
controls and scientific history unchanged.

R05 allows opaque Python callbacks in checked runs. For restartable
scientific operations declare effects, stable identity, rule, version,
parameters, phase, relative order, sharing and cadence, even for stateless
controls. Use `sim.attach` to rescale momentum every 100 steps. Check
steps 81 and 100 and the following force evaluation.

R06c adds a save at 80 and repeats those checks after automatic resume.
Save private history once per owner. Reject unsupported complete saves
before writing a candidate. Reject missing implementations and an explicit
expected program with an omitted control, interval 200 or reversed
dependent operations before applying state. Permit changed read-only logging.

Review R06 by part. Start deterministic NVE work on R06c without controllers after
R06a and R04. Add R05 for controllers, R06b for stochastic routes and
both P06 and R05 for pressure control.

**R06a field ownership.** Reference the actual live fields across the
driver, extensions, controllers, samplers and plugins. Resolve nested
owners across roles once while preserving every ordered operation.
Keep registered persistent fields by default. Use R01 read dependencies
when available to audit missing inputs and justify omissions under S02.
Bind each atom axis to ordered global IDs. M07 qualifies distributed
recovery and tests redistribution separately where supported.

**R06c reconstruction.** Recover the archived program, schedules and
registered state in a new private instance through trusted local factories.
Verify immutable model contents and bindings. Never execute file-supplied
code or reuse an external mutable runtime. Optional `expect` checks the
original program and its initial rules. Support trajectory and generation
checks for replicas. Prove separation of startup, strict resume, branching
and inspection with the [R06 checks](../TESTING.md#r06-self-describing-checkpoints).
Cover boundary revisions, external input position, FIRE stopping criteria
versus budgets and verified transfers of compatible state.

**R06c storage.** Start with synchronous bounded blocks in a local directory,
one publisher and one set of scientific checks. Account for staging before
export, including dynamic history, even before the R07 planner is available.
Check sizes and digests independently. Apply S08 publication, retention
and rollback rules. Verify stale-writer rejection, output prefix
selection and normal output closure beyond the last checkpoint.

| Part | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| R06a | P07a | Register stable component and field IDs, types, schema versions, slots, owners, aliases, units, axes, shapes, dtypes, sizes and copy, migration and recovery rules. Verify an independent copy with shared slots, a non-leading atom axis and a replicated field. |
| R06b | R06a, R01 | Use versioned counter-based draws for layout-independent stochastic routes. Compare by atom ID. For every supported generator verify segmented execution, distributions, correlations, distinct PILE half-steps and shared noise within each SIB call where applicable. Include rejected attempts in MC progress. |
| R06c | R06a, R04, R06b for stochastic routes, R05 for controller events, P06 and R05 for pressure control | Save once per logical owner. Compare continuous, save-only, fresh-process resume and repeated save/resume. Verify first use, next control, draw or deposition where applicable. Exercise S10 publication, immediate weights and all three pressure cases. Reject identity conflicts before mutation. Verify actual source and destination routes for each qualified transition on the original force backend. |

Before enabling a combination by default, exercise its applicable R01–R07
parts together on an actual trajectory. Verify the supported S10
observables, a mid-run save and a fresh-process continuation. Keep
unqualified paths disabled or use a validated implementation with the same semantics. Never retry a partially
executed step to obtain a fallback.

### Model integration

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P08 | R01, R02, R04 | Bind eligible device regions to the shared program. Compare implicit preparation with `sim.prepare()` and verify plan reuse, no warmup progress and accurate reporting. Check optional compilation controls. With a Python-only force call, verify checked fallback when permitted and strict `resident` rejection before advancing. Cover scheduled callbacks, pending failures, overrides, cross-stream graph teardown, lightweight imports and no new per-step device-wide synchronization. |
| P10 | P09, R03, P06 for pressure control | Verify NEP topology reuse against independent search, including periodic images and physical cutoffs at current coordinates. |
| P12 | P09, P11, R03, R06c, P08 for device regions | Qualify the versioned PyDyn–HotPP adapter. Map existing entry points to actual backends and document their status under S05. Check dynamic edge counts, required derivatives, output ownership, model identity, same-backend restart and rejection of backend changes. Verify graph lifetimes, capacity negotiation and invalidation reasons when used. |
| P13 | P12, P06 for pressure control | Verify Native CUDA geometry precision with real weights, boundary crossings, full steps and restart. |
| P14 | P12, P06 for pressure control | Verify Flash independently with real weights, coordinate precision, boundary crossings, complete steps, same-backend restart and operation without the Native CUDA library. Exercise [capacity changes](#edge-capacity-across-phases) with both original radial evaluation and inline interpolation separately. |

## Phase 5. Extend qualified combinations

Start each workstream as its dependencies become available, even during
earlier phases. Repeat P18 for each new production combination. Keep
bundled sampling until the independent plugin passes. Keep separate
storage if reuse fails, and a qualified single-GPU route where the system
fits if distributed validation fails. Reassess optional experiments on
their own evidence.

### Automatic GPU memory planning

Review R07a–R07e separately. R07a can proceed alongside R01 and R02.
R07b uses R01 ordering, R02 ownership, R03 result validity and R04 commit
and failure boundaries. R05 adds scheduled readers and writers. R06a
supplies field and alias declarations. R06b and R06c add random-event and
restart checks where applicable. Keep model-private allocation policies
behind their adapters.

Use two checks for startup, restore, clearing and plan changes. First use
metadata, capacities and minimum workspace to reject known infeasible
budgets and strict requests before drawing random values, depositing
bias, changing state or releasing live storage. Then confirm the actual
bindings and peak on each GPU. Count concurrent allocations once,
including overlapping lifetimes of old and new buffers. Take the maximum
across phases. Disclose external costs, headroom and unknowns. A budget
cannot guarantee allocation success. Apply S08 after partial execution.

| Part | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| R07a | P07b, R06a | Map logical values to allocation generations and overlapping ranges. Between runs edit a coordinate slice and replace same-layout fields with overlapping sources and destinations. Verify original source values, refreshed forces, independent snapshots and aliases across CuPy and Torch views. |
| R07b | R07a, R01, R02, R03, R04, R05 for scheduled reads or writes, R06b for stochastic routes | Plan direct writes, copies and reuse on one stream. Expose `auto` (default, complete-step speed), `performance` (overlap) and `memory` (lower peak) independently of execution policy. Verify explicit and inferred per-GPU budgets, plan selection and rejection before writes for known infeasible plans. Demonstrate private scratch reuse and explain a required copy. Check S10 Verlet counts, unscaled components and weighted totals across weight changes, retained snapshots and opaque fallback. Preserve old spins and shared noise for SIB when enabled. |
| R07c | R07b, R05 for output, P08 for device programs, M03 for communication | Check input readiness, output completion and completion of the last consumer separately. Order accesses on two nonblocking streams, including reuse after an unread output. Compare asynchronous snapshots with serialized output. Check separate buffers for overlap and safe reuse after a wait against the same output. Clear a graph after cross-stream use and check the next step. On two GPUs repeat sends and reverse force exchange. Verify failure isolation without new per-step device-wide synchronization. |
| R07d | R07b, P09, R07c for outstanding accesses or graphs, M02 for migration, M03 for real exchange | Replan and rebind only at safe boundaries. Include simultaneous old and new allocations in growth estimates. Compare compression and supported growth with sufficient preallocation. Under local growth, preserve unaffected graphs and explain any dependent invalidations. Check fixed limits and equal-size migrations. When one rank exceeds capacity, verify collective growth or a switch to a plan that fits, and a coordinated stop if none fits. Verify no missing edges, duplicate evaluations or stale graph bindings. Apply S08 on partial failure. |
| R07e | P05, R07b, R06c, applicable R07c and R07d, P10 or P13 or P14 for the selected model, P15 for bias, M08 for distributed runs | Qualify all three modes on matched large cells under S10–S11 with ample and tight budgets. Compare reported and actual plans and estimated and measured peaks across the lifecycle below. Verify supported mode changes and automatic reselection on the original backend, including first resumed use of retained history. Report copies, waits, fallbacks and complete-step time. Rehearse disabling the optimization at a safe boundary where both plans fit. Apply the S11 capacity rule at larger sizes. |

Measure cold input through the first step, warmup and capture,
ordinary and rebuild steps, growth, output and saving, fresh-process
restore through the first resumed step, replanning and clearing. Verify
a safe exit. Claim recoverable capacity only for the size and budget
that also pass restart. For checkpoints, compare declared export workspace
and measured GPU, host, pinned and disk peaks. Include block transfers,
candidate validation and publication stalls in R07e. Verify producer,
transfer and final consumer completion under R07c.

Use separate storage to establish P08, P09 and M03 independently of R07.
Apply only the relevant checks within each part. A single GPU needs no
M-series task. The selected HotPP qualification already includes P12. For an
additional backend, R07e accepts equivalent S05 model evidence and
M06 requires equivalent model and exchange checks. Qualify each separately.

- R07e requires R07c for cross-stream use, asynchronous transfers, graph
  replay or communication. Test each enabled capability separately and
  in combination. A writer must still confirm output at the S03 boundary.
- R07e requires R07d for dynamic capacity, rebinding or migration.
  Synchronous growth can proceed alongside R07c. Complete the applicable
  R07c checks before switching storage with outstanding work or graphs.
- Reuse M08 measurements for R07e only if they include the matched storage
  comparison. Keep X01, Y03 and Y06 independent experiments. Validate their
  combined effect if selected. Fewer allocations alone cannot justify a
  default change.

### Separate pyGAS

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P15 | P09, R03, R05, R06c, P08 for device regions | Test an independent pyGAS distribution with pinned identity. Cover static and history-dependent workflows. With deposition every two steps, save at step 4. Restore without a new deposition or model call for the saved packet. Check the first kick and exactly one new deposition at step 6. Verify failure handling. Add P13 or P14 for the respective HotPP integration. |
| P16 | P15 | Move core GPU checks out of optional sampling suites. Demonstrate test collection and execution both with and without the plugin. |
| P17 | P16 | Remove bundled pyGAS, synchronization tooling and legacy forwarding. Check clean installation, upgrade, explicit plugin imports and unbiased MD without pyGAS. |

### Distribute one trajectory

Start M01 as soon as P07, P09 and R06a are ready. Decompose space
with one process per GPU. For supported workflows keep the
simulation script unchanged and enable distributed execution explicitly at
launch or in the job configuration. Keep single-device execution free
of communication setup, halo allocation and per-step rank dispatch.
A single GPU running two logical partitions can
validate bookkeeping. Real communication requires multiple physical GPUs.
M04 and M06 establish independent two-GPU NVE references. Use the
applicable one for M05 and M07. For controlled ensembles repeat M05 on
each requested model and backend.

At M03 agree on model fingerprints, numerical settings, timestep and
event order before the first dependent write. Allow unequal local capacities.
Exercise one rank failing preflight and, separately, one failing resource
staging after all ranks pass preflight. Apply the [collective startup checks](../TESTING.md#r04a-fresh-trajectory-startup).

All ranks join reads that may trigger model evaluation in the same order.
Return owned results keyed by global ID. Gather or shard explicitly. A single writer consumes only
delivered snapshots. Use a validated reference for M03 and repeat with
each actual model in M04 and M06. Move one rank's boundary atom between
runs without triggering a rebuild. Compare both ranks' forces by ID and
global pressure against one GPU, including the rank whose local positions
were unchanged.

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| M01 | P07, P09, R06a | Map stable global IDs to owners, slots and images. For unequal partitions verify exact coverage and that `state.local.n_owned` excludes ghosts and sums across ranks to `state.n_global`. Check the empty-domain policy and invalidation after equal-size migrations. |
| M02 | M01, R03 | Verify field migration by ID and refresh after remote changes in two logical domains. Match full-system edges including tilted cells and distinct images. |
| M03 | M02, R04, R05 | Cold-start two GPUs with unequal owned counts from both a single structure file with automatic spatial partitioning and prepartitioned input. Exercise chunked host distribution. Compare ownership and fields by global ID without staging the system on one GPU. Check that independent runs stay separate. Exchange boundary data, return forces and coordinate rebuilds and failures. Verify single-writer and sharded events, common progress on recoverable communication paths and group termination on fatal errors. |
| M04 | M03, P10 | Run two-GPU NEP NVE. Count each center once and verify forces, virials and energy drift across migrations. |
| M05 | M04 or M06, P06 for pressure control | On unequal partitions compare the applicable substep reductions, thermostat chains, pressure tensors, piston masses, MTK corrections and cell updates with single-device results. |
| M06 | M03, P12, (P13 or P14) | Run two-GPU HotPP NVE. Verify complete dependencies or layer-wise feature and reverse gradient exchange. Compare boundary forces, energies, virials and migration steps with the same model and backend on one GPU. |
| M07 | M04 or M06, R06c, M05 for temperature or pressure control, P15 for distributed bias | Qualify storage on the deployed filesystem. Allow parallel shards and a single publication after S08 verification. Include empty partitions, ordered atom axes, replicated fields, partition version and clocks. Fail one shard or final publication, stop all ranks and resume the last trusted generation on the original backend and layout. Each rank reads assigned shards directly. Agree before applying state. Avoid full-system GPU staging. Qualify changed layouts and GPU counts separately. Verify next draws and retained packets by ID and a single global history commit where applicable. |
| M08 | M07, P05, applicable model and ensemble | Qualify the requested topology. At target size repeat both S09 cold starts. For each, measure elapsed time and per-device peak memory from input through the first step. Check first-step fields by ID and global observables. For a multi-node claim compare two GPUs on one node with one GPU on each of two nodes. Scale to four and eight where supported. Record restart, complete-step time, communication waits and per-device peak memory. |

When enabling velocity initialization or center-of-mass projection on a
distributed route, verify global rescaling and projection even for NVE.
Use unequal domains and opposite local flows with zero total momentum.
Projection must preserve those flows.

Measure strong scaling at fixed total atom count and weak scaling at fixed
density and atoms per GPU. Use the slowest rank's synchronized elapsed time
with matched precision and output. For systems too large for one GPU,
report capacity and absolute time without extrapolating a single-GPU baseline.

### Evaluate optimizations independently

These experiments can proceed when their prerequisites are met. Compare
each change against a matched reference and measure combined changes directly.
A negative result can close an experiment.

| ID | Depends on | Question to resolve |
| --- | --- | --- |
| Y01 | P09 | Does periodic search with bounded row storage preserve every ordered edge and improve complete steps? |
| Y02 | P09, P11, (P10 or P12) | Can geometry and motion checks share work while retaining current-state validation and failure order? |
| Y03 | P06, P09, P11 | Can a private large-cell NPT workspace reduce allocations while preserving pressure arithmetic? |
| Y04 | P08, R05 for observations, P10 or P13 or P14 for the selected model | Can conditional graph segments preserve callbacks, rebuilds, failures and commit boundaries? Include Y02, Y03 or Y05 only when using that optimization. |
| Y05 | P12, Y02, (P13 or P14) | Does ordered HotPP packing help full inference steps with identical valid edges and padding? |
| Y06 | R05, P12, (P13 or P14) | Can an alternative result handoff reduce complete-step time at production output intervals while preserving R05 semantics? |
| X01 | P05, P07 | In an isolated experiment, does changing the owner of GPU buffers affect copies, lifetime, memory or full-step time? |
| X06 | P11 | Can a pinned source and dependency set be built offline and verified on each target GPU architecture? |

## Release decisions

**P18** is a repeatable release decision for each model, force backend,
ensemble, precision, hardware topology, execution path, storage plan and
set of enabled optimizations. Require P05, P07, P09, the applicable R01–R06 parts and
the corresponding model qualification (P10, P13, P14 or an equivalent
task for an additional backend under S05). Add P06 for
pressure control, P17 for independent sampling, P08 for hybrid or resident
execution and M08 for distributed execution. Require R07e for each
combination enabling automatic memory planning. For the default memory
mode admit only plans qualified for automatic use within each GPU's budget.
A capacity result alone cannot establish a speedup. Validate every enabled
optimization in the selected combination. Admit only combinations that
pass the default criteria to S06 automatic selection. Check that `auto`
preserves the force backend, scope and S02 access rules. Compare reported
and actual execution paths with and without advance preparation.
Start with same-backend, same-layout recovery. Record the versions and
scope of the actual execution and storage plans and every qualified
source-to-destination transition, including automatic selections.
On restore, choose a qualified transition within every device's budget
or reject before advancing. Qualify changes of distributed layout separately.

For dynamic graphs, apply the [capacity checks](../TESTING.md#dynamic-edge-capacity).
Account for the cost of excess reserved space and stalls over the same
physical time. Record unexplained graph changes as unresolved evidence.

For HotPP, publish the P12 mapping of entry points to actual backends.
Require evidence for each production route at its claimed precision.
An entry point retained only as a reference or scheduled for migration
does not inherit production qualification from another backend.

Apply all three levels of scientific acceptance. Include output and at
least two successful saves in production wall time. Verify fresh-process
continuation and rehearse rollback. Where only the planned storage
fits, follow S11 and record the limit on rollback at the target size.
Keep paths without required correctness, failure and
restart evidence disabled or use a verified fallback. Scientifically
qualified paths with uncertain performance may remain opt-in. A correctness
fix can ship without demonstrating a speedup.
