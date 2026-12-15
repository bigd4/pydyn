# PyDyn architecture specification

English | [中文](architecture_zh.md) · Revision 1

**Scope.** This specification defines the contracts that refactoring changes
must preserve or establish. The [roadmap](roadmap.md) orders the work.
The [user manual](user_manual.md) and [developer manual](developer_manual.md)
describe the capabilities of a given checkout. A requirement here does not
by itself certify a backend or model.

The production workload is one large system evolving for a long physical time
with NEP, HotPP or another machine-learned potential. A user defines the
physics in Python. PyDyn can execute the same ordered operations through
checked Python calls, prepared dispatch, or supported GPU programs.

For example, a velocity Verlet step requests forces through the evaluator,
updates momenta and coordinates, announces the geometry change, then
requests forces for the new coordinates before the final kick. A provider
may reuse the previous step's final force at entry only if the dependencies
still match. Swapping NEP for HotPP must leave that sequence intact.

| At the start of this revision | Work still required |
| --- | --- |
| Ordinary providers can supply properties through `ForceEvaluator`. The full native resident loop has a specialized NEP route. | P01–P04 close gaps in coverage, failure handling, identity routing and plan validation. P07–P14 extend the interfaces and verify HotPP routes individually. |
| Sampling uses a bundled pyGAS snapshot. | P15–P17 validate an independent package before removing the bundled implementation. |
| The production reference is a single GPU. | M01–M08 qualify one distributed trajectory. Neither bead batching nor independent jobs demonstrate this capability. |

Use the stable section IDs below in issues and reviews. If a proposed change
would break a contract, describe the affected workflows, replacement behavior,
migration and evidence in the issue. Review the specification change with
the implementation or before it. Update both languages together.

| Review question | Contracts | Related work |
| --- | --- | --- |
| Who owns each quantity and advances the clock? | [S01](#s01-responsibilities-and-dependencies), [S02](#s02-state-units-and-storage), [S03](#s03-one-md-step) | P02, P06, P07a, P07c, X01 |
| Which results and edges can a model use? | [S04](#s04-force-requests-and-reuse), [S05](#s05-neighbors-and-model-inputs) | P01, P03, P07b, P09, P10, Y01, Y02, Y05 |
| Where can execution be optimized or extended? | [S06](#s06-preparation-and-gpu-execution), [S07](#s07-plugins-and-scientific-history) | P04, P08, P11–P17, Y03, Y04, Y06, X06 |
| What survives failure or repartitioning? | [S08](#s08-failure-and-restart), [S09](#s09-distributed-execution-target) | P02, P06, P12, M01–M08 |
| When can a path become the default? | [S10](#s10-evidence-and-release-decisions) | P05, P18, M08 |

## S01. Responsibilities and dependencies

| Component | Owns | Boundary |
| --- | --- | --- |
| Driver | Initialization, clock, sequencing, failure state and checkpoint publication | Resolves conditions, dispatches work and calls registered components. Does not implement a potential. |
| `State` and extensions | Live physical fields, including auxiliary degrees of freedom | Expose the current values to operators. Keep execution resources out of scientific state. |
| Spatial decomposition | Ownership, local indexing, migration and boundary copies | The domain supplies mappings and exchange requirements. The executor schedules communication. |
| `SimulationContext` | Target schedules, stress components and constraints | Resolves numeric conditions for the current step. Target changes do not reset physical history. |
| Ensemble and operators | Ordered equations, time coefficients, reads and writes | Request physical properties through their actual evaluator routes. |
| `ForceEvaluator` and providers | Property routing and model-specific evaluations, respectively | The evaluator selects providers. Each provider owns its model, cache policy and output lifetime. |
| Neighbor service | Trajectory-local candidates, images, geometry and rebuild decisions | Each consumer retains its physical cutoff and safety requirements. |
| Execution plan and executors | Structural bindings, buffers, kernels, graphs and progress through a program | Preserve the declared operations, visible events and failure boundaries. |
| Hooks, updaters and observers | Component history, declared changes and scheduled observations | A trial evaluation cannot advance the driver clock or commit sampling history. |

`pydyn.dynamics` advances physical time. `pydyn.mc` owns attempts and sweeps.
`pydyn.minimize` owns iterations and convergence. These drivers share state,
force and [component protocols](../pydyn/protocols.py). Embedded Monte Carlo
uses an updater. A rejected trial must restore the accepted state and prevent
trial results from leaking into the next request.

## S02. State, units and storage

### One trajectory, three scopes

P07a, P07b and P07c establish the following target interface. The names
illustrate the roles. A single public `State` contract covers one GPU and
multiple GPUs. Each rank may hold its own handle to the same logical system.

| Scope | Data and users | Validity |
| --- | --- | --- |
| `State` | The trajectory's physical state, including `n_global`, the common cell, periodicity and extensions. | Stable logical identity across preparation and migration. Global arrays need no replica on each GPU. |
| `LocalAtoms` | Operators access `state.local` with owned IDs and fields. Only the owner integrates an atom. | `n_owned` rows, all atoms on one GPU. Reacquire the view when its layout or storage changes. |
| `ModelInput` | A provider reads the centers and dependency slots for its evaluation, including required ghost data, edges, images and mappings. | Valid for the bound layout and current inputs. Ghost fields are read-only. Derivative accumulation has separate storage. |

For example, a drift can use `atoms.r += dt * atoms.p / atoms.m[:, None]`
on its owned view. Pass only the fields, resolved global values and force
results an operator needs. A local copy, a full-system snapshot and a
restart checkpoint have distinct meanings. Explicitly gather or shard
global exports by ID. Support partitioned input without first staging the
whole system on one GPU. Ordinary attribute access never starts a collective.

### Units and ownership

| Quantity | Internal convention |
| --- | --- |
| Coordinates, momenta and masses | Local `r` and `p` have shape `(n_owned, 3)` in Å and amu·Å/ps. Local `m` has shape `(n_owned,)` in amu. |
| Geometry | `box` holds three row vectors in Å. Periodicity is specified per axis. Retain integer image offsets. |
| Time and thermodynamic targets | MD time and `dt` in ps, temperature in K, internal stress targets in eV/Å³. |
| Mechanical properties | Total potential energy in eV, forces in eV/Å, full configurational virial in eV with shape `(3, 3)`. For tensile-positive configurational stress, `virial = -volume * stress`. Add the kinetic term once where required. |

Convert units at boundaries. `State.from_atoms` converts standard ASE momenta
by default. Each extension defines its axes, units, copy semantics and
restart requirements. For example, unwrapped bead data are primary for path
integrals. Copying only the centroid loses the internal modes.
For partitioned use, declare each field's atom axis or global scope,
ownership, exchange, migration and recovery rules. Bead arrays, for
example, place atoms on their second axis. Single-GPU extensions can
remain local to that path.

- Simulation arrays stay on the GPU. Keep CuPy state and specialized CUDA
  kernels, with Torch tensors at the model boundary. Host metadata and offline
  frame readers are allowed. Declare any precision conversion explicitly.
- Preserve the `State` object. Explicit device preparation and clearing may
  rebind its arrays. Reacquire views after either operation. Import supported
  same-layout replacements at public boundaries. A changed device, layout,
  species, periodicity or extension binding invalidates the affected plan.
- Each mutable buffer has one owner. Copy borrowed results before retaining
  history or invoking a provider that may reuse the storage. Across streams,
  order production, consumption and subsequent reuse, and keep owners alive
  through the final device use. Concurrent external writes are unsupported.
- Views may share an allocation, for example an owned prefix and a halo
  suffix. Keep access bounds and lifetimes explicit. A separate model
  view requires no mandatory per-step concatenation.

## S03. One MD step

Select the execution scope when configuring the trajectory, before
initialization or restoration. Stage and validate any incoming partition
mapping before applying it. Check all configured components for that scope
before their first dependent writes, including initializers, constraints,
callbacks and hooks. Direct steps and runs follow the same rules. Preparing
or clearing an optimization plan leaves the scope intact.

For an initialized trajectory at completed step `k`, the following order is
observable even when one native submission advances several steps.

1. **Enter.** Resolve the conditions at the current clock. Check changes at
   public `run` and direct `step` entry before dependent writes. Validate model
   requests and any active plan. Reuse checks only while their inputs hold.
2. **Propagate.** Execute the declared operator sequence, including constraints
   at their prescribed positions. Notify geometry changes before subsequent
   reads. Respect distinct trial and predictor evaluations. Neither deposits
   bias nor invokes completed-step observers.
3. **Commit.** Supply the new index `k + 1` to updaters. Apply their changes
   and invalidate affected results. After successful propagation and updates,
   commit each history-bearing hook exactly once, before observation. A counter already
   advanced for an updater cannot certify a successful commit.
4. **Observe.** Dispatch due callbacks in registration order. `Simulation.attach`
   uses positive intervals on total completed steps, with no implicit step-zero
   call. A model may have a separate initialization event. Revalidate after
   opaque callbacks and refresh affected geometry and results without repeating
   the commit. Unknown observer schedules retain per-step dispatch.
5. **Publish.** Finish state-changing callbacks and deferred provider checks
   before publishing a checkpoint. Stop native chunks at required boundaries.
   Keep the committed step, the step eligible for saving and the last
   successfully published checkpoint distinct.

For example, seven steps split into runs of three, three and one with an
interval-three callback must observe steps 3 and 6. A scheduled save at step 6
includes the effects of that callback.

For a distributed observation, schedule collective work at the declared
event in callback order. Let a designated writer consume complete results
or write distinct shards. Refresh dependencies changed by earlier callbacks.
Reject a callback without a supported distributed execution policy before use.

## S04. Force requests and reuse

- An ordinary provider implements [`ForceProviderLike`](../pydyn/protocols.py)
  and supplies every requested [canonical property](../pydyn/forces/properties.py)
  in `results`. A new potential must be usable through this path without editing
  the integrator or native loop. Acceleration and partitioned evaluation
  require separate qualification. In a partitioned run each route must
  declare its contributing centers, dependency range, derivative return
  and whether energy and virial are partial contributions or global results.
- Validate each operator against its own route. Explicit property mappings
  take precedence over the default. Discover other owners through the pure
  `force_evaluators()` query. Group by object identity, including during
  planning and invalidation. Distinct equal-valued providers stay distinct.
- Combine compatible requests to the same instance only within one input
  lifetime. Look ahead only across declared read-before-write operations
  whose effects permit it. Stop at an input change, opaque callback or
  predictor boundary. A read of a conserved quantity may request extra
  properties without changing the trajectory or invalidating a valid plan.
- Default cache hits require complete state and context dependencies, a
  parameter key, exact input agreement and all requested properties.
  `None` means unknown. An explicit empty set declares no dependencies of
  that kind. Include remote contributions and layout-dependent bindings.
  A step number or a layout generation alone cannot certify a cache hit.
- Force composition owns scaled totals and independent unscaled component
  results. Copy borrowed arrays before the next child runs. Apply weight
  changes atomically between completed steps and invalidate affected packets.
  Full invalidation reaches every provider, including constant ones.
  Neighbor safety remains independent of result reuse.

## S05. Neighbors and model inputs

The [neighbor service](../pydyn/neighbors/shared.py) collects requests before
execution. Sharing a search does not transfer responsibility for a model's
physical inputs to another consumer.

1. **Coverage.** Check the bound view against the model's actual request,
   including direction, periodic images and required radius, on ordinary,
   batched, prepared, hybrid and resident paths where supported. Reject an undersized
   view before integration writes or model consumption, even when another
   consumer enlarged the master list. A correctly bound view on a larger
   master is valid. Unknown providers require independent validation.
2. **Lifetime.** The master may retain a candidate graph to the maximum
   requested radius plus skin. Preserve each distinct `(i, j, image)` edge.
   Refresh current distances, image geometry and validity on coordinate or
   cell changes. Check displacement and cell motion against the rebuild
   reference. Skin provides a rebuild margin only.
3. **Selection.** Preserve NEP's rounding allowance in `neighbor_cutoff`.
   NEP applies its own radial and angular cutoffs to all candidates. Supply
   HotPP with its actual directed physical edges. Padding requires an explicit
   model protocol, legal indices and masking before singular arithmetic.
4. **Capacity.** Track contributing centers (`n_centers`), addressable
   input slots (`n_slots`), active edges (`n_edges`) and allocated capacity
   separately. Intermediate layers may need additional centers. Distinguish
   candidate row and total storage, a consumer's per-row limit, and the
   model's total active-edge or captured-buffer limit.
   Verify capacity before writing bounded output. Counting may stage a
   bounded prefix but must include every edge. Grow only at a safe boundary with revalidated
   bindings or stop with the required and available capacity. Never silently
   truncate. A capacity encoded in scientific identity cannot be changed as
   an allocation detail.

**Model boundary.** PyDyn supplies the requested geometry and schedules
exchanges. The model declares the dependencies and derivative paths it
needs. PyDyn and HotPP can evolve their interface together. Keep layout,
packing and execution choices specific to a negotiated adapter version.
Qualify changes against the same physical inputs and requested outputs.
The current NEP and HotPP implementations do not prescribe a common layout.

## S06. Preparation and GPU execution

Python defines `op_list` order, coefficients, force requests and effects.
The [compiler](../pydyn/dynamics/compiler) may specialize eligible regions.
Preserve geometry notifications, reductions, stochastic draw order,
constraint placement and request lifetimes. An opaque operation ends fusion.
Use checked Python for unrecognized overrides only within a supported
execution scope. Every fallback must preserve partition semantics and the
communication schedule. Reject unsupported combinations across all ranks
before mutation. A single-GPU provider cannot run on a shard by default.

| Route | Contract |
| --- | --- |
| Checked | Execute the declared behavior directly. This is the reference for supported custom providers and operators. |
| Prepared | Freeze structure, routing and method bindings per instance. Array contents and resolved numeric targets remain live. |
| Hybrid | Stop at each required Python boundary. Use that operator's evaluator, own results needed later and resume only after the callback and validation succeed. |
| Resident | Execute an eligible program with owned buffers and explicit completion ordering. Publish state at required boundaries. Report executed regions and rejection reasons. |

A request for `prepare(backend="device")` does not prove resident coverage.
The existing continuous NEP route requires one actual operator evaluator and
full three-dimensional periodicity. Keep such eligibility checks local to
the adapter. An optional ensemble evaluator cannot replace the actual routes.

- Warm up on independent storage. Capture with stable addresses and retain
  owners until the final graph launch completes. Revalidate or rebuild on
  structural changes. Keep required host decisions visible in diagnostics.
- Preserve each model's gradient scope and required derivatives. A compiled
  or captured model must respect dynamic edge counts and output ownership.
  Validate precision, device, stream ordering and binary compatibility.
- Before mutation, use a supported checked path when permitted. If a force
  packet has already been obtained, consume it once. Missing optional support
  can justify fallback. Report a broken installed binary or an unsatisfied
  explicit requirement. Never replay a partially written step.

## S07. Plugins and scientific history

Core imports and plain-provider eligibility probes must remain independent
of optional sampling and Torch integrations. An integration registers its
own capabilities. Exact supported methods and configuration gate optimized
execution. Unknown providers keep full input checks.

PyDyn owns physical composition, lifecycle events and the trajectory clock.
pyGAS owns bias definitions, history and its model protocol. Use the same
trajectory-owned bias instance as force component and hook. Keep the
physical packet unchanged. Each bias commits once per completed step.
When a pre-deposition force packet is needed for the next kick, retain it
independently. If only published results were invalidated and the packet's
geometry and dependencies still match exactly, republish it without another
evaluation or deposition. On a geometry change, follow the supported refresh
protocol or stop. Never restore a stale packet by step number.

The target distribution installs pyGAS separately, with explicit imports.
Qualify missing, incompatible and working plugin installations. Keep
unbiased MD and its core tests runnable without pyGAS. Remove the bundled
sources, synchronization tools and compatibility forwarding at cutover.
The [roadmap](roadmap.md) retains CuPy and the direct provider interface.
No TorchSim compatibility layer is planned.

## S08. Failure and restart

### Recovery rules

These are requirements for the first refactored release, including runs
without hooks. The following rules also apply to prepared, hybrid and
resident execution. The common failure policy is a P02 deliverable.

| Event | Required outcome |
| --- | --- |
| Configuration rejected before any mutation | Report the offending input. Allow correction on the same instance only if no dependent state or history could have changed. |
| Possibly partial integration, update, commit, callback or deferred validation failure | Stop and lock the trajectory. No further advance, preparation, replay or checkpoint publication from that instance. Deliver registered error notifications once and preserve the original error. |
| Output failure, including a full disk after a successful step | Stop and lock the trajectory, even if the physical state appears intact. Preserve the previous complete checkpoint. Do not repair or append to a partial output or continue on the failed driver. |
| Unsupported format, backend mismatch or incompatible scientific identity | Reject the restore before applying saved state. Do not substitute another backend or infer missing identity fields. |
| Failure after loading has started to mutate state | Discard the partially restored driver. Retry only with a fresh configured instance. |

**Example.** A trajectory file fails during step 1000 output. The latest
trusted checkpoint is step 900. Repair the destination, start a fresh driver
from step 900 and advance from step 901. Write the new segment at the next
scheduled output, keeping the original cadence. Treat rows
after 900 in the old segment as superseded when assembling the resumed
trajectory. Do not reuse a partial frame or advance the failed instance to
1001. With no trusted checkpoint, restart from the original inputs.

### Checkpoint identity and publication

- **Original backend only.** Save and validate the actual force-evaluation
  backend for each route, model contents, numerical options, property bindings,
  ordered composition and weights. A HotPP Flash checkpoint cannot resume
  with Native CUDA, even with identical weights. An unavailable or unknown
  original backend is an error. Rebuilding a scheduling plan does not authorize
  a backend change. A different GPU count is a separate, qualified S09 case.
- Save versioned data, units, driver progress, state, extensions, component
  slots and aliases, required history, random streams, schedules and stateful
  callback order and cadence. Save a shared component once. Include result
  packets that determine the next scientific update. Omit transient caches,
  addresses, execution plans and graphs. An atomic frame alone is insufficient.
- Write a complete temporary file before atomic replacement. For multiple
  files, write a distinct generation of shards and publish its manifest last.
  Keep the last trusted checkpoint and all files it references intact
  if publication fails. Readers may reject legacy formats.
- Restore on a fresh, caller-configured driver before initialization,
  preparation, stepping or running. Validate version, driver kind,
  layout, clock, model and component configuration before applying state.
  Never instantiate code selected by a file. Rebuild runtime resources,
  skip all startup initializers and preserve global event cadence across new output
  segments. A restored history must not cause another initial deposition.

## S09. Distributed execution target

Use spatial domain decomposition with one process per GPU for the first
distributed implementation. One trajectory has one logical clock, one cell
and one commit decision. Partition support is opt-in. Ordinary single-GPU execution must avoid
communication setup, halo allocations and per-step rank dispatch.

1. Assign each atom a stable global ID. Owned ID sets must be disjoint
   and cover every global atom exactly once.
   Bind owners, local slots, periodic images and the layout generation.
   Apply each image shift once. Resolve half-list ownership by global ID and
   oriented image. An empty rank must participate with zero contributions
   or all ranks must agree on a supported repartition or stop.
2. Agree on failure, capacity and rebuild decisions. Refresh changed remote
   inputs before their next use, including substeps and trials, even when
   candidate edges persist. Overlap interior work with exchange only while
   independent. Wait for outstanding users before reusing storage. Migrate
   all atom fields by ID and preserve any irreplaceable next-step packets.
   Even an equal-size permutation changes the mapping. Invalidate affected
   views, forces, neighbors and graph bindings before reuse.
3. Count center energy and virial contributions once. Return forces on ghost
   atoms to their owners or prove equivalent recomputation without double
   counting. Check NEP descriptor coverage. For a multi-layer model, cover
   its complete dependency range or exchange features and reverse derivatives
   by layer. Reject unverified global or long-range dependencies.
4. Use local extents for array operations and global counts for system-wide
   formulas. Resolve degrees of freedom and constraints globally. Maxwell
   initialization uses one global kinetic rescaling over `3 * n_global`
   degrees of freedom before constraint projection. When `RemoveCOMMomentum`
   is configured, project using global momentum and mass and deduct three
   degrees of freedom once. Use the global atom count in classical MTK corrections
   and piston masses. Combine current kinetic and virial contributions
   at the required substeps, including each thermostat chain substep that
   consumes kinetic energy. Count replicated terms once. Keep thermostat,
   pressure control and cell updates consistent. No rank may independently
   skip a required collective, including during graph replay.
5. Publish progress only after agreement. A fatal communication failure
   stops the group. Publish one manifest only after all shards validate.
   Restore by global ID. Rebuild local runtime mappings. Verify the next
   stochastic and history events where applicable. Qualify same-layout
   restart, repartitioning and GPU-count changes separately on the original
   backend.

## S10. Evidence and release decisions

The task issue names the affected contract IDs, public trigger, reference,
scope, dependencies, acceptance criteria and rollback. The PR records the
tested revision, actual execution route, results, limitations and independent
review. Follow the [contribution workflow](../CONTRIBUTING.md) for test scope.

| Claim | Evidence required for the affected path |
| --- | --- |
| Correct inputs and forces | Compare image-resolved edges, energy, force components and the full virial against an independent or validated reference. Include cutoff crossings and valid oversized shared lists. |
| Equivalent dynamics | Compare matched initial states and short trajectories. Check conservation and time-step convergence where applicable, and equilibrated distributions for controlled ensembles. Preserve active pressure axes, MTK corrections and external work. |
| Safe recovery | Compare continuous execution with save, exit and fresh-process restore on the original backend. Check the first resumed step, next random or deposition event, final state and output segments. Cover backend rejection and a failed output destination. |
| Faster production | Interleave matched runs with identical model, precision, steps and outputs. Report variability, elapsed time per complete step, simulated time per day and peak device memory. Separate startup, profiling and component timings. |
| Multi-GPU benefit | Use the slowest rank's synchronized elapsed time. Report fixed total size and fixed atoms per GPU separately. For systems exceeding single-GPU capacity, report capacity and absolute time without inventing a single-GPU baseline. |

Set model-specific tolerances, reference versions, workload length and memory
and performance limits before examining candidate results. Keep small cells
and empirical potentials for rapid checks. A production default requires
large-system evidence for the actual combination, including long runs,
two successful saves, a fresh-process restart and a rollback rehearsal.
A correctness fix can ship independently of a speedup.
