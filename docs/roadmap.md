# PyDyn refactoring roadmap

**Version 1 · Final · 2026-12-15**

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
- Readers may drop legacy checkpoint formats. Reject unsupported versions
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

## Phase 0. Establish trustworthy references

Start P05 and P06 alongside the four independent fixes. Prioritize P01.
Reproduce errors on the original revision, then freeze a corrected reference
for comparisons. A path that silently drops interactions cannot serve as a
performance baseline.

| ID | Work | Evidence for acceptance |
| --- | --- | --- |
| P01 | Validate neighbor coverage at every force entry | A too-short supplied view fails before integration writes. Correct and larger shared lists reproduce edges, energies, forces and virials. |
| P02 | Define failure, commit and save boundaries | A force timeout after a partial step prevents unsafe retries. Publish a completed step once. Under S08, candidate validation, writing or final replacement failure locks the driver even after commit. Check output failure too. Recover the previous file in a fresh process. Retain these cases as the R04 reference. |
| P03 | Route requests and invalidations by instance identity | Distinct but equal providers receive their own properties. A repeated reference to one provider is evaluated once per request scope. |
| P04 | Keep valid execution plans when reading observables | Reading conserved quantities preserves the trajectory and plan. Count observer evaluations separately. A real scheduling change invalidates the plan. |
| P05 | Establish large-cell benchmarks | Measure each model against its own matched reference. Compare no output, production cadence and frequent observation. Separate ordinary and rebuild steps. Include output and saves in long-run timing. Report variation, simulated time per day, actual backend, evaluations, transfers, waits and peak memory. |
| P06 | Validate pressure control and restart | Check partial-axis coupling, pressure units, extended variables and fresh-process continuation using the supported format. |

## Phases 1 and 2. Execution and model interfaces

Dependencies indicate what must be available for integration. Work on
independent checks can start earlier.

### State, model inputs and execution scope

**P07** consists of three separately reviewed PRs. Dependencies on P07 require
all three. This phase establishes the contracts on one GPU. M01–M08
implement and qualify distributed execution.

| Part | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P07a | P01, P02, P03, P04 | Establish one logical State and extension field ownership (S01–S02). Access positions, momenta and masses only through `state.local`. Verify `state.local.n_owned` equals `state.n_global` on one GPU. Check `state.box`, integration, copy and restart without communication resources. Migrate callers off top-level atom aliases. |
| P07b | P07a | Declare operator inputs, writes, evaluator routes, model views and result scope (S03–S05). Cover a regular Python provider and separate center, dependency and derivative mappings. Adding the provider requires no integrator or native loop changes. |
| P07c | P07b | Bind execution scope before initialization or restore (S03, S06, S08–S09). Mark substep reductions and event boundaries. Verify direct steps, runs, prepare, clearing and restart. Reject unsupported partitioned routes before mutation. No implicit collective on attribute reads. |

### Shared architecture

P07 defines the interfaces. The following tasks implement them. The order
of rows identifies responsibilities. Follow the dependencies for scheduling.
Use the same small reference cases across these changes and qualify each
production route separately. Require P06 when a task covers pressure control.

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| R01 | P07 | Translate Python composition into one ordered program (S06). Execute it directly and lower eligible regions. Trace each region to source operators. Compare requests, coefficients, constraints and reductions with an independent reference for Verlet and each enabled NPT substep. Preserve custom Python boundaries. Verify `checked` bypasses execution optimizations. |
| R02 | P07b | Separate model definitions, per-trajectory bindings and results (S04). Interleave two trajectories sharing one model definition. Check weighted totals and retain a `sim.get_forces()` snapshot across steps, plan changes and same-layout replacements. Verify that editing it leaves cached forces and the next step unchanged. Check explicit borrowing on two nonblocking streams, output bindings and fallback without a second evaluation. |
| R03 | R01, R02, P05, P09 | Pass valid results directly between consumers (S04–S05). Check the S10 cold-start count. Compare forces, energies and full virials after public edits, weight changes and cutoff crossings. Measure public snapshots separately from internal copies and waits. Retain exact checks at untrusted boundaries. |
| R04 | R01, P02 | Give the trajectory sole authority over commit, event order and failure (S03, S08). Compare direct, segmented and prepared runs, including a due update, callback and save on the same step. Check partial failure, first error, no duplicate history and the last recoverable file. |
| R05 | R03, R04, P04 | Separate read-only observables, controllers and writers (S03). Declare which values a restartable controller owns, its initial settings and versioned rule. Verify the S10 pressure and weight-change cases, including reads on both sides of an update. Check co-scheduled reads, snapshot independence after buffer reuse, bounded buffering and stop on write failure. R06c checks continuation. |
| R06 | P07a, R04 | Use one field description for copies, migration and restart and address random draws by physical event (S02, S07–S09). Complete the field and restart work below. Qualify random streams for every supported stochastic route. |
| R07 | P07b, R06a | Derive required copies and safe storage reuse from the program and current bindings ([S11](architecture.md#s11-automatic-gpu-memory-planning)). Apply per-GPU budgets to all three memory modes. Complete and qualify the applicable parts below. Preserve a checked path with separate storage. |

Track R06 in independently reviewed parts. Field declarations can start
after P07a. Deterministic paths do not require a stochastic implementation.

| Part | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| R06a | P07a | Register field versions, axes, owners, aliases, units and copy, migration and recovery rules. Verify an independent copy with shared slots, a non-leading atom axis and a replicated field. |
| R06b | R06a, R01 | Use versioned counter-based draws for layout-independent stochastic routes. Compare by atom ID. For every supported generator verify segmented execution, distributions, correlations, distinct PILE half-steps and shared noise within each SIB call where applicable. Include rejected attempts in MC progress. |
| R06c | R06a, R04, R06b for stochastic routes, R05 for controller events | Save continuation state once per logical owner. Compare continuous execution with save, exit and fresh-process restart. Check the first resumed step, next scheduled action and next draw or deposition where applicable. Run the S10 control and publication cases. Reject incompatible identities before mutation. For each supported execution change, verify the actual source and destination routes on the same force backend. |

Before enabling a combination by default, exercise its applicable R01–R07
parts together on an actual trajectory. Verify the supported S10
observables, a mid-run save and a fresh-process continuation. Keep
unqualified paths disabled or use
a validated implementation with the same semantics. Never retry a partially
executed step to obtain a fallback.

### Automatic GPU memory planning

Review R07a–R07e separately. R07a can proceed alongside R01 and R02.
R07b uses R01 ordering, R02 ownership, R03 result validity and R04 commit
and failure boundaries. R05 adds scheduled readers and writers. R06a
supplies field and alias declarations. R06b and R06c add random-event and
restart checks where applicable. Keep model-private allocation policies
behind their adapters.

| Part | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| R07a | P07b, R06a | Map logical values to allocation generations and overlapping ranges. Between runs edit a coordinate slice and replace same-layout fields with overlapping sources and destinations. Verify original source values, refreshed forces, independent snapshots and aliases across CuPy and Torch views. |
| R07b | R07a, R01, R02, R03, R04, R05 for scheduled reads or writes, R06b for stochastic routes | Plan direct writes, copies and reuse on one stream. Expose `auto` (default, complete-step speed), `performance` (overlap) and `memory` (lower peak) independently of execution policy. Verify explicit and inferred per-GPU budgets, plan selection and rejection before writes when no plan fits. Demonstrate private scratch reuse and explain a required copy. Check S10 Verlet counts, unscaled components and weighted totals across weight changes, retained snapshots and opaque fallback. Preserve old spins and shared noise for SIB when enabled. |
| R07c | R07b, R05 for output, P08 for device programs, M03 for communication | Order accesses on two nonblocking streams, including reuse after an unread output. Compare asynchronous snapshots with serialized output. Check separate buffers for overlap and safe reuse after a wait against the same output. Clear a graph after cross-stream use and check the next step. On two GPUs repeat sends and reverse force exchange. Verify failure isolation without new per-step device-wide synchronization. |
| R07d | R07b, P09, R07c for outstanding accesses or graphs, M02 for migration, M03 for real exchange | Replan and rebind only at safe boundaries. Include simultaneous old and new allocations in growth estimates. Compare compression and supported growth with sufficient preallocation. Check fixed limits and equal-size migrations. When one rank exceeds capacity, verify collective growth or a switch to a plan that fits, and a coordinated stop if none fits. Verify no missing edges, duplicate evaluations or stale graph bindings. Apply S08 on partial failure. |
| R07e | P05, R07b, R06c, applicable R07c and R07d, P10 or P13 or P14 for the selected model, P15 for bias, M08 for distributed runs | Qualify all three modes with matched large-cell runs under S10–S11. Use ample and tight budgets. Compare reported plans, actual paths and estimated versus measured peaks. Verify supported mode changes and automatic reselection on fresh-process restart with the original force backend. Check the first resumed use of retained history. Report copies, waits, peak memory during growth, fallback counts and complete-step time. Rehearse disabling the optimization at a safe boundary on a size both plans can run. Apply the S11 capacity rule at larger sizes. |

Use separate storage to establish P08, P09 and M03 independently of R07.
Apply only the relevant checks within each part. A single GPU needs no
M-series task. The selected HotPP qualification already includes P12.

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

### Model integration

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P08 | R01, R02, R04 | Bind eligible device regions to the shared program. Compare implicit preparation with `sim.prepare()` and verify plan reuse, no warmup progress and accurate reporting. Check optional compilation controls. With a Python-only force call, verify checked fallback when permitted and strict `resident` rejection before advancing. Cover scheduled callbacks, pending failures, overrides, cross-stream graph teardown, lightweight imports and no new per-step device-wide synchronization. |
| P09 | P05, P07, R02 | Distinguish owned atoms, contributing centers, input slots, active edges, row limits and allocated capacity. Diagnose capacity failures before unsafe writes. |
| P10 | P09, R03, P06 for pressure control | Verify NEP topology reuse against independent search, including periodic images and physical cutoffs at current coordinates. |
| P11 | Independent | Build optional modules reproducibly. Verify the installed package and separate missing modules from broken installations. |
| P12 | P09, P11, R03, R06c, P08 for device regions | Qualify the versioned PyDyn–HotPP adapter. Map existing entry points to actual backends and document their status under S05. Check dynamic edge counts, required derivatives, output ownership, model identity, same-backend restart and rejection of backend changes. Verify graph lifetimes when used. |
| P13 | P12, P06 for pressure control | Verify Native CUDA geometry precision with real weights, boundary crossings, full steps and restart. |
| P14 | P12, P06 for pressure control | Verify Flash independently with real weights, coordinate precision, boundary crossings, complete steps, same-backend restart and operation without the Native CUDA library. |

## Phase 3. Separate pyGAS

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P15 | P09, R03, R05, R06c, P08 for device regions | Test an independent pyGAS distribution with pinned identity. Cover static and history-dependent workflows. With deposition every two steps, save at step 4. Restore without a new deposition or model call for the saved packet. Check the first kick and exactly one new deposition at step 6. Verify failure handling. Add P13 or P14 for the respective HotPP integration. |
| P16 | P15 | Move core GPU checks out of optional sampling suites. Demonstrate test collection and execution both with and without the plugin. |
| P17 | P16 | Remove bundled pyGAS, synchronization tooling and legacy forwarding. Check clean installation, upgrade, explicit plugin imports and unbiased MD without pyGAS. |

## Phase 4. Distribute one trajectory

Decompose space with one process per GPU. For supported workflows keep the
simulation script unchanged and enable distributed execution explicitly at
launch or in the job configuration. Keep single-device execution free
of communication setup, halo allocation and per-step rank dispatch.
A single GPU running two logical partitions can
validate bookkeeping. Real communication requires multiple physical GPUs.
M04 and M06 establish independent two-GPU NVE references. Use the
applicable one for M05 and M07. For controlled ensembles repeat M05 on
each requested model and backend.

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| M01 | P07, P09, R06a | Map stable global IDs to owners, slots and images. For unequal partitions verify exact coverage and that `state.local.n_owned` excludes ghosts and sums across ranks to `state.n_global`. Check the empty-domain policy and invalidation after equal-size migrations. |
| M02 | M01, R03 | Verify field migration by ID and refresh after remote changes in two logical domains. Match full-system edges including tilted cells and distinct images. |
| M03 | M02, R04, R05 | Cold-start two GPUs with unequal owned counts from both a single structure file with automatic spatial partitioning and prepartitioned input. Exercise chunked host distribution. Compare ownership and fields by global ID without staging the system on one GPU. Check that independent runs stay separate. Exchange boundary data, return forces and coordinate rebuilds and failures. Verify single-writer and sharded events, common progress on recoverable communication paths and group termination on fatal errors. |
| M04 | M03, P10 | Run two-GPU NEP NVE. Count each center once and verify forces, virials and energy drift across migrations. |
| M05 | M04 or M06, P06 for pressure control | On unequal partitions compare the applicable substep reductions, thermostat chains, pressure tensors, piston masses, MTK corrections and cell updates with single-device results. |
| M06 | M03, P12, (P13 or P14) | Run two-GPU HotPP NVE. Verify complete dependencies or layer-wise feature and reverse gradient exchange. Compare boundary forces, energies, virials and migration steps with the same model and backend on one GPU. |
| M07 | M04 or M06, R06c, M05 for temperature or pressure control, P15 for distributed bias | Publish a manifest only after all shards and their shared generation pass S08. Check a single shard validation or write failure and failed manifest publication after all shards succeed. Stop the group and restore the previous generation in a fresh run. Verify same-layout restart on the original backend. Each rank reads its assigned shards directly from the published manifest. Verify generation agreement before applying state and avoid full-system GPU staging. Test repartitioning and GPU-count changes separately when supported. Check next draws by ID for stochastic routes. For distributed bias restore the saved packet by ID and commit history once globally. |
| M08 | M07, P05, applicable model and ensemble | Qualify the requested topology. At target size repeat both S09 cold starts. For each, measure elapsed time and per-device peak memory from input through the first step. Check first-step fields by ID and global observables. For a multi-node claim compare two GPUs on one node with one GPU on each of two nodes. Scale to four and eight where supported. Record restart, complete-step time, communication waits and per-device peak memory. |

When enabling velocity initialization or center-of-mass projection on a
distributed route, verify global rescaling and projection even for NVE.
Use unequal domains and opposite local flows with zero total momentum.
Projection must preserve those flows.

Measure strong scaling at fixed total atom count and weak scaling at fixed
density and atoms per GPU. Use the slowest rank's synchronized elapsed time
with matched precision and output. For systems too large for one GPU,
report capacity and absolute time without extrapolating a single-GPU baseline.

## Phase 5. Evaluate optimizations independently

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

**P18** applies separately to each model, ensemble, precision, device and
execution path. Require P05, P07, P09, the applicable R01–R06 parts and
the corresponding model qualification (P10, P13, P14 or an equivalent
task for an additional backend under S05). Add P06 for
pressure control, P17 for independent sampling, P08 for hybrid or resident
execution and M08 for distributed execution. Require R07e for each
combination enabling automatic memory planning. For the default memory
mode admit only plans qualified for automatic use within each GPU's budget.
A capacity result alone cannot establish a speedup. Validate every enabled
optimization in the selected combination. Admit only combinations that
pass the default criteria to S06 automatic selection. Check that `auto`
preserves the force backend, scope and live state views. Compare reported
and actual execution paths with and without advance preparation.
Require restart evidence for each advertised execution change, including
automatic selections. Qualify changes of distributed layout separately.

For HotPP, publish the P12 mapping of entry points to actual backends.
Require evidence for each production route at its claimed precision.
An entry point retained only as a reference or scheduled for migration
does not inherit production qualification from another backend.

Define scientific tolerances, performance criteria and memory limits before comparing results.
Check actual long runs, at least two successful saves, a fresh-process
continuation and a rollback rehearsal. Where only the planned storage
fits, follow S11 and record the limit on rollback at the target size.
Keep paths without required correctness, failure and
restart evidence disabled or use a verified fallback. Scientifically
qualified paths with uncertain performance may remain opt-in. A correctness
fix can ship without demonstrating a speedup.
