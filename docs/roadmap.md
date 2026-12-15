# PyDyn refactoring roadmap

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
  force backend for each route. An output failure stops the trajectory.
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

## Phase 0. Establish trustworthy references

Start P05 and P06 alongside the four independent fixes. Prioritize P01.
Reproduce errors on the original revision, then freeze a corrected reference
for comparisons. A path that silently drops interactions cannot serve as a
performance baseline.

| ID | Work | Evidence for acceptance |
| --- | --- | --- |
| P01 | Validate neighbor coverage at every force entry | A too-short supplied view fails before integration writes. Correct and larger shared lists reproduce edges, energies, forces and virials. |
| P02 | Define failure, commit and save boundaries | A force timeout after a partial step prevents unsafe retries and preserves the last good checkpoint. Publish a completed step once. Output failure locks the driver even after commit. |
| P03 | Route requests and invalidations by instance identity | Distinct but equal providers receive their own properties. A repeated reference to one provider is evaluated once per request scope. |
| P04 | Keep valid execution plans when reading observables | Reading conserved quantities preserves the trajectory and plan. Count observer evaluations separately. A real scheduling change invalidates the plan. |
| P05 | Establish large-cell benchmarks | Recompute full-step times and simulated time per day from matched NEP and HotPP runs. Measure baseline variation and verify actual backend selection. |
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
| P07a | P01, P02, P03, P04 | Establish one logical State, owned atom views and extension field ownership (S01–S02). Keep local array extents distinct from global physical counts. Verify ordinary single-GPU integration, copy and restart without communication resources. |
| P07b | P07a | Bind operator inputs, actual evaluator routes and model views (S03–S05). Declare centers, dependencies, derivative return and output scope. Add a regular provider without modifying the integrator or native loop. Keep the PyDyn–HotPP interface independent of current model internals. |
| P07c | P07b | Select execution scope before initialization or restore (S03, S06, S08–S09). Schedule reductions at their physical substeps. Verify direct steps, runs, prepare, clearing and restart. Unsupported partitioned routes fail before mutation. No implicit collective on attribute reads. |

### Model integration

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P08 | P07 | Register eligible resident adapters with explicit stream dependencies. Verify checked fallback for overrides and lightweight imports without plugins. |
| P09 | P05, P07 | Distinguish owned atoms, contributing centers, input slots, active edges, row limits and allocated capacity. Diagnose capacity failures before unsafe writes. |
| P10 | P09, P06 for pressure control | Verify NEP topology reuse against independent search, including periodic images and physical cutoffs at current coordinates. |
| P11 | Independent | Build optional modules reproducibly. Verify the installed package and separate missing modules from broken installations. |
| P12 | P08, P09, P11 | Share HotPP buffers, graph lifetimes and explicit model identity. Check dynamic edge counts, gradients, output ownership, same-backend restart and rejection of backend changes. |
| P13 | P12, P06 for pressure control | Verify Native CUDA geometry precision with real weights, boundary crossings, full steps and restart. |
| P14 | P12, P06 for pressure control | Verify Flash independently, including coordinate precision and operation without the Native CUDA library. |

## Phase 3. Separate pyGAS

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| P15 | P08, P09 | Test an independent pyGAS distribution with pinned identity. Check static and history-dependent workflows, failure and restart. Add P13 or P14 for the respective HotPP integration. |
| P16 | P15 | Move core GPU checks out of optional sampling suites. Demonstrate test collection and execution both with and without the plugin. |
| P17 | P16 | Remove bundled pyGAS, synchronization tooling and legacy forwarding. Check clean installation, upgrade, explicit plugin imports and unbiased MD without pyGAS. |

## Phase 4. Distribute one trajectory

Decompose space with one process per GPU. Keep single-device execution free
of communication setup, halo allocation and per-step rank dispatch.
A single GPU running two logical partitions can
validate bookkeeping. Real communication requires multiple physical GPUs.

| ID | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| M01 | P07, P09 | Map stable global IDs to owners, slots and images. Verify exact coverage, unequal partitions, the empty-domain policy and invalidation after equal-size migrations. |
| M02 | M01 | Verify field migration by ID and refresh after remote changes in two logical domains. Match full-system edges including tilted cells and distinct images. |
| M03 | M02, P02 | Use two GPUs to exchange boundary data, return forces and coordinate rebuilds and failures. Check that all ranks stop at the same committed step. |
| M04 | M03, P10 | Run two-GPU NEP NVE. Count each center once and verify forces, virials and energy drift across migrations. |
| M05 | M04, P06 | Compare global velocity initialization, center-of-mass projection, substep kinetic and pressure tensors, thermostat chains, piston masses, MTK corrections and cell updates with single-device results on unequal partitions. |
| M06 | M03, P12, (P13 or P14), M05 for pressure control | Verify each HotPP model's full dependency range or layer-by-layer feature and reverse gradient exchange. |
| M07 | M04, P02, M05 for temperature or pressure control, M06 for HotPP | Publish a manifest after all shards succeed. Verify recovery of the previous generation after a write failure. Test fresh-process restart by ID, repartitioning and supported changes in GPU count separately on the same backend. |
| M08 | M07, P05, applicable model and ensemble | Compare two GPUs on one node with one GPU on each of two nodes, then scale to four and eight where available. Record restart, time, communication and per-device peak memory. |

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
| Y04 | Y02, Y03, (P10 or Y05) | Can conditional graph segments preserve callbacks, rebuilds, failures and commit boundaries? |
| Y05 | P12, Y02, (P13 or P14) | Does ordered HotPP packing help full inference steps with identical valid edges and padding? |
| Y06 | P04, P12, (P13 or P14) | Does publishing owned results for requested logging reduce evaluation cost at production output intervals? |
| X01 | P05, P07 | In an isolated experiment, does changing the owner of GPU buffers affect copies, lifetime, memory or full-step time? |
| X06 | P11 | Can a pinned source and dependency set be built offline and verified on each target GPU architecture? |

## Release decisions

**P18** applies separately to each model, ensemble, precision, device and
execution path. Require P05, P07, P09 and the applicable model work
(P10, P13 or P14). Add P06 for pressure control, P17 for independent
sampling and M08 for distributed execution. Include validation of every
enabled optimization.

Define scientific tolerances, performance criteria and memory limits before comparing results.
Check actual long runs, at least two saves, a fresh-process continuation and
a rollback rehearsal. Keep unverified paths opt-in or unavailable. A correctness
fix can ship without demonstrating a speedup.
