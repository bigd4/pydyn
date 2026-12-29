# PyDyn architecture specification

English | [中文](architecture_zh.md) · **Version 1 · Final · 2026-12-18**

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
| Who owns each quantity and advances the clock? | [S01](#s01-responsibilities-and-dependencies), [S02](#s02-state-units-and-storage), [S03](#s03-one-md-step) | P02, P06, P07a, P07c, R04, R05, X01 |
| Which results and edges can a model use? | [S04](#s04-force-requests-and-reuse), [S05](#s05-neighbors-and-model-inputs) | P01, P03, P07b, P09, P10, P12, P14, R02, R03, Y01, Y02, Y05 |
| Where can execution be optimized or extended? | [S06](#s06-preparation-and-gpu-execution), [S07](#s07-plugins-and-scientific-history) | P04, P08, P11–P17, R01, R06, Y03, Y04, Y06, X06 |
| What survives failure or repartitioning? | [S08](#s08-failure-and-restart), [S09](#s09-distributed-execution-target) | P02, P06, P12, R04, R04a, R06, M01–M08 |
| When can a path become the default? | [S10](#s10-evidence-and-release-decisions) | P05, P18, R01–R07, M08 |
| When can GPU storage be shared, overwritten or released? | [S11](#s11-automatic-gpu-memory-planning) | R07a–R07e, P08, P09, M03 |

## S01. Responsibilities and dependencies

| Component | Owns | Boundary |
| --- | --- | --- |
| Driver | One trajectory's clock, events, commit, failure and publication | Owns progress across all executors. Components own their scientific updates. |
| `State` and extensions | Live physical fields, including auxiliary degrees of freedom | Expose the current values to operators. Keep execution resources out of scientific state. |
| Spatial decomposition | Ownership, local indexing, migration and boundary copies | The domain supplies mappings and exchange requirements. The executor schedules communication. |
| `SimulationContext` | Target schedules, stress components and constraints | Resolves numeric conditions for the current step. Target changes do not reset physical history. |
| Ensemble and operators | Ordered equations, time coefficients, reads and writes | Request physical properties through their actual evaluator routes. |
| `ForceEvaluator` and providers | Property routing and model-specific evaluations, respectively | Select the actual bindings. Each result declares ownership and lifetime. |
| Neighbor service | Trajectory-local candidates, images, geometry and rebuild decisions | Each consumer retains its physical cutoff and safety requirements. |
| Memory planner | Storage assignments, required copies and release conditions within an execution plan | Respect declared owners, actual aliases and the last use of each value. |
| Execution plan and executors | Structural bindings, buffers, kernels, graphs and progress through a program | Preserve the declared operations, visible events and failure boundaries. |
| Hooks, updaters and observers | Component history, declared changes and scheduled observations | A trial evaluation cannot advance the driver clock or commit sampling history. |
| Checkpoint service | Field and owner registry, validated snapshots and publication | Read the same fields that the driver and components advance. Rebuild execution resources locally. |

`pydyn.dynamics` advances physical time. `pydyn.mc` owns attempts and sweeps.
`pydyn.minimize` owns iterations and convergence. These drivers share state,
force and [component protocols](../pydyn/protocols.py). Embedded Monte Carlo
uses an updater. A rejected trial must restore the accepted state and prevent
trial results from leaking into the next request.

## S02. State, units and storage

### One trajectory, three scopes

P07a, P07b and P07c establish the same public `State` interface on one
or more GPUs. Each rank may hold its own handle to the same logical system.

| Scope | Data and users | Validity |
| --- | --- | --- |
| `State` | The global atom count `state.n_global`, shared cell `state.box`, periodicity and extensions. | Stable logical identity across preparation and migration. Global arrays need no replica on each GPU. |
| `LocalAtoms` | Operators access owned IDs and fields through `state.local`. Only the owner integrates an atom. | `state.local.n_owned` rows excluding ghost copies. Covers all atoms on one GPU. Reacquire the view when layout or storage changes. |
| `ModelInput` | A provider reads the centers and dependency slots for its evaluation, including required ghost data, edges, images and mappings. | Valid for the bound layout and current inputs. Ghost fields are read-only. Derivative accumulation has separate storage. |

**Atom access.** Use `state.local.r`, `state.local.p` and `state.local.m`
on both single-GPU and multi-GPU runs. The target API has no top-level `state.r`, `state.p`,
`state.m`, `state.n_owned` or ambiguous `state.N`. With `atoms = state.local`,
a drift can use `atoms.r += dt * atoms.p / atoms.m[:, None]`.
Pass only the fields, resolved global values and force results an operator
needs. A local copy, a full-system snapshot and a
restart checkpoint have distinct meanings. Explicitly gather or shard
global exports by ID. Support partitioned input without first staging the
whole system on one GPU. Ordinary attribute access never starts a collective.

**Migration.** P07a1–P07a5 bring forward the core of R06a. Register the
versioned fields, atom axes, owners, aliases and cache dependency names
before moving consumers. Classify each use of `state.N` by meaning. Allocate
momenta for `state.local.n_owned` rows, use `state.n_global` for the global
kinetic target and use the model's own center and slot counts for inference.
On the State integration branch only, temporary accessors must follow the
same storage through replacement and rebinding. Remove them before P07a
lands on the main branch. Keep the single-GPU path free of communication
setup. Full extension registration follows under R06a.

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

Components register a versioned field description with stable slot names,
aliases, units, type, axes, owner and validation rules. Copy, migration and
restart use the same descriptions with separate policies. Preserve aliases
within a copy while isolating it from the source. Distinguish persistent
scientific fields, derived values and transient workspaces. A component may
supply its own scientific validation and restoration logic.

**One authoritative value per field.** From startup, each owner updates
its registered scientific fields directly. For example, a controller's
stage index lives with that controller. Keep the physical fields in
`State` and extensions, and keep the sampler's history with the sampler.
The registry links these values without a second mutable copy. Record
each operation in order and resolve owners recursively across roles.
Two registrations may share a single controller. Distinct samplers
retain distinct IDs even when configured identically. Preserve the
declared sharing or independence of their random streams separately.
Build the registry at setup and refresh it on structural changes.
Ordinary GPU steps require no registry traversal in Python, model
hashing or snapshot copy.

Save registered persistent fields by default. Use the ordered program
(S06) to audit reads across steps and branches. Identify each read
without a source by operation and field. Omit a value only with
evidence of equivalent reconstruction or complete overwrite before any
possible read. Explicitly declare external inputs. Analysis cannot infer
private state in arbitrary Python callbacks. Apply S03 for unknown effects.

- Simulation arrays stay on the GPU. Keep CuPy state and specialized CUDA
  kernels, with Torch tensors at the model boundary. Host metadata and offline
  frame readers are allowed. Declare any precision conversion explicitly.
- Keep `sim.state` stable for the life of one driver. Borrow `state.local`,
  fields and slices only for the current callback or public access interval.
  Reacquire on each callback and after `run`, `step`, preparation, clearing,
  restoration, array replacement or layout change. Resolve rows by global ID
  after migration, even if counts are unchanged. An old CuPy or DLPack view
  may still be readable and may alias reused storage. For history take a
  `.copy()` or `State.copy()` within the interval. Neither is a full checkpoint.
- At public boundaries import supported same-layout replacements. A changed
  device, layout, species, periodicity or extension binding invalidates the
  affected plan.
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

Use [S08](#r04a-fresh-trajectory-startup) for `start` and for any
transitional explicit or implicit startup through existing driver methods.
Finish initialization once before propagation. Keep startup checks out of
ordinary steps. They require no per-step state copy or device-wide wait.

The trajectory owns a single schedule and commit policy (R04). An executor
may process a chunk on device and report the completed prefix, pending
event and first error at a boundary. A pending callback must succeed and
pass validation before execution resumes. No per-step Python round trip or
full-state backup is required.

For an initialized trajectory at completed step `k`, the following order is
observable even when one native submission advances several steps.

1. **Enter.** Resolve the conditions at the current clock. Check changes at
   public `run` and direct `step` entry before dependent writes. Validate model
   requests and any active plan. Reuse checks only while their inputs hold.
2. **Propagate.** Execute the declared operator sequence, including constraints
   at their prescribed positions. Notify geometry changes before subsequent
   reads. Respect distinct trial and predictor evaluations. Neither deposits
   bias nor invokes completed-step observers.
3. **Commit.** Give updaters and hooks the candidate step `k + 1`, candidate
   time `t + dt` and the conditions resolved for propagation with their own
   clock. Keep public progress at `k` and `t`. Apply updates and invalidate
   affected results. Commit each required history once after updates succeed.
   Only then advance both public counters once.
4. **Observe.** Dispatch due callbacks in registration order. `Simulation.attach`
   uses positive intervals on total completed steps, with no implicit step-zero
   call. A model may have a separate initialization event. Revalidate after
   opaque callbacks and refresh affected geometry and results without repeating
   the commit. Unknown observer schedules retain per-step dispatch.
5. **Publish.** Complete required output, state-changing callbacks and
   deferred checks before taking a checkpoint candidate. Stop native chunks
   at required boundaries. Only successful publication advances the trusted
   generation. Queue callback save requests until this boundary.
   Track edits between steps by a boundary revision even at the same
   completed step. Never resume halfway through a step or graph.

P02 and R04 apply this order to the bundled pyGAS adapter before plugin
extraction. A step-zero event belongs to initialization. A failed commit
leaves progress at `k` and suppresses observation and saving. After commit
observers see `k + 1` even if output then fails. In either failure lock the
instance under S08. Partial writes need no rollback and must never be retried.
The device may maintain these clocks without a host wait per step.

For example, seven steps split into runs of three, three and one with an
interval-three callback must observe steps 3 and 6. A scheduled save at step 6
includes the effects of that callback.

### Observation, control and output

R05 separates three roles. A read-only `Observable` declares its physical
instant, inputs, reductions and cadence. A `Controller` or updater declares
its effects and acts in its assigned phase. Within a phase, preserve
registration order. Combine compatible reads only at the same instant
with unchanged dependencies. A restartable controller declares which
values it manages, their initial settings and its versioned update rule.
Controllers return typed updates to their registered state and
targets. Validate and apply them in program order, with explicit precedence
when multiple controllers write the same field. A weight change affects
the next read immediately, even within the same step.

A static pressure request normally binds at the next propagation entry.
An explicit load application at a completed boundary binds a pending
load once to the current cell without advancing the trajectory or
running other controls. Record the binding with its own clock. Repeating
it without a new request has no effect. Withdrawing a request before
binding preserves the old reference. Reversing an applied change is a
new load change. Equivalent units preserve the reference. Invalidate
or rebind dependent plans before using a changed load.

Batch scalar transfers where safe. A `Writer` consumes an owned snapshot.
Bound buffering and wait for space without dropping frames.
Confirm the required output before advancing past that event. Failure locks
the trajectory under S08, even after a physical commit. Preserve the order
and checks of callbacks with unknown effects.

For a distributed observation, schedule collective work at the declared
event in callback order. Let a designated writer consume complete results
or write distinct shards. Refresh dependencies changed by earlier callbacks.
Reject a callback without a supported distributed execution policy before use.

**Callback identity.** Classify whether each registration affects future
evolution separately from whether it owns private history. Ordinary runs
allow opaque Python callbacks under checked execution. For a complete
checkpoint, require an explicit declaration even for a stateless function
registered through `sim.attach` that changes momenta. Explicitly read-only
logging may be added or removed without changing scientific identity.
If effects or required identity are unknown, reject complete checkpointing
when requested, before writing a candidate. Never infer effects from Python
code or store executable callbacks. S08 defines the comparison.

## S04. Force requests and reuse

### Model, binding and result

R02 separates three lifetimes. The names describe roles and allow a
lightweight Python provider.

| Role | Contract |
| --- | --- |
| `ForceModel` | Declare physical dependencies, output capabilities and configuration identity. Share immutable parameters only when safe for the device and execution contexts. |
| `ForceExecution` | Bind a route to its trajectory, device, backend, layout and stream policy. Isolate mutable caches, workspaces and captured resources. Revalidate changed bindings. |
| `ForceResult` | Describe one evaluation's properties, input and history phase, scope, readiness, owner and expiry. Keep retained results independent of the next call. |

The current [`ForceProviderLike`](../pydyn/protocols.py) path exposes every
requested [canonical property](../pydyn/forces/properties.py) through `results`.
An adapter can capture these results within their lifetime. A new regular
provider needs no integrator or native loop changes. Qualify writes to caller
buffers, device execution and partitioning separately. In a partitioned run each
route declares its contributing centers, dependency range, derivative return
and whether energy and virial are partial contributions or global results.

**Public force access.** The target `sim.get_forces()` returns an independent
snapshot by default. Later evaluations, integration or plan changes cannot
alter it. Editing the snapshot cannot change cached forces or the trajectory.
Copy only when needed to guarantee independence. Zero-copy access requires
an explicit read-only borrow with a defined lifetime. Make a snapshot
within that lifetime to keep the data.

Return the force valid for the current dynamics at this boundary. Use the
unique applicable atomic-force route or a declared default. Otherwise
require an explicit `route`. Reject missing, unknown or inapplicable routes.
Never guess from call order or sum independent routes. A composition is
one route. Return its weighted total unless `component` names an unweighted
child, as in `sim.get_forces(component="bias")` for a child named `bias`.
Reject unknown components and unsupported properties. Apply the same
selection, phase and lifetime rules to `sim.get_potential_energy()` and
`sim.get_virial()` where supported.

For metadynamics the valid force after deposition can still be the
pre-deposition packet required by the next kick (S07). Read or republish it
when its inputs and phase match. Do not reevaluate against the new history
on a read. If stale, refresh only under the provider's declared protocol
or reject the request. Studying the newly deposited potential separately
requires an isolated evaluation that leaves the trajectory untouched.

In distributed execution, all ranks issue any query that can evaluate a
model in the same order, even on local cache hits. Validate remote inputs
together. Pair owned force rows with their global IDs and exclude ghosts.
Respect the declared reduction for energy and virial. Gather or shard
exports explicitly. A single writer consumes delivered snapshots only.

Integrators may borrow results directly. For built-in observers, use the
declared read lifetime to decide when a copy is needed. Writers and retained
history still own independent snapshots. Preserve the final device access
even when a borrow ends before asynchronous work completes.

For caller-provided outputs, check current bindings, device, layout,
capacity, overwrite or accumulation mode and any overlap with inputs,
other outputs or live results before writing. Reject undeclared overlap.
Never publish a partial result. For borrowed outputs respect the owner's
reuse deadline. Order input readiness, completion of all required outputs
and final consumer use before reuse or release, including communication,
graph teardown and failure. Use stream order where sufficient and explicit
dependencies across streams.

**Evaluation and history.** For every physical or bias model, `evaluate`
may update computational caches. Only the designated accepted event may
`commit` a candidate scientific history, once per owner. On rejection
`discard` the candidate. These are semantics. Stateless NEP and HotPP
need no extra hooks or per-step copies. Bind one-time reference data at
initialization. Logging, warmup, trial and predictor calls must leave
committed history and all still-needed packets intact. A rejected MC
trial discards proposed model history while the attempt and random stream
advance according to the sampler.

### Routing and reuse

- Validate each operator against its own route. Explicit property mappings
  take precedence over the default. Discover other owners through the pure
  `force_evaluators()` query. Group by object identity, including during
  planning and invalidation. Distinct equal-valued providers stay distinct.
- For unchanged inputs, providers keep their outputs valid throughout one
  evaluator request, including nested calls, fresh evaluations and internal
  cache resets. Isolate live outputs and order reuse after consumer reads.
  The evaluator borrows requested values directly without inspecting children.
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

R03 passes a valid result directly to subsequent consumers. Track layout
validity, candidate topology safety and current result validity separately.
Within a region with exclusive write access and complete dependency tracking,
the program can prove that inputs have stayed identical. Public re-entry,
writable aliases or opaque calls require exact checks or invalidation.
Unknown dependencies disable reuse. Replacing an existing per-call exact
check requires independent review of the equivalence proof. Keep mandatory
sampling checks and history transitions even when geometry is unchanged.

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

### Dynamic edge capacity

P09 reports exact candidate and physical edge counts, row maxima and
required storage per consumer. Estimate an initial reserve from available
inputs such as a representative thermal structure, the population near
the cutoff, candidate counts and comparable prior runs. Record density
and temperature assumptions. An estimate never certifies coverage. A shared search
with a wider radius does not set the model's input size.

P12 defines a versioned HotPP adapter contract. During preparation,
negotiate the atom layout, properties, derivatives, edge capacity
(`edge_capacity`), buffer ownership and workspace requirements. During
evaluation, supply current geometry, image-resolved edges and their
active length (`n_edges`). These names describe the contract. Each
adapter maps them to its own interface. Expose actual capacity, binding
changes, overflow requirements and reasons for graph invalidation.

For a fixed-capacity route, keep captured shapes and addresses stable.
Refresh all active entries and neutralize the unused tail, including
after shrinkage. Padding must contribute nothing to energy, forces,
virial or derivatives. If the exact demand exceeds any bound, negotiate
growth under S11 before the affected write or evaluation, or stop under
S08. The runtime must never submit a partial neighbor list.

**Model boundary.** PyDyn supplies the requested geometry and schedules
exchanges. The model declares the dependencies and derivative paths it
needs. PyDyn and HotPP can evolve their interface together. Keep layout,
packing and execution choices specific to a negotiated adapter version.
Qualify changes against the same physical inputs and requested outputs.
The current NEP and HotPP implementations do not prescribe a common layout.

**HotPP entry points.** For P12 and P18, map each supported configuration
of `MiaoForceModel`, `OptimizedMiaoForceModel` and other existing entry
points to the backend it actually runs. Record whether the route is
retained for production, reference only or being migrated. Document the
replacement for a migrated route. Qualify each production backend, model
and precision separately. Equivalent entry points may share evidence only
after their execution paths and scientific settings are shown to match.
Any additional production backend needs its own qualification task with
the same evidence requirements as P13 or P14 before it enters P18.

## S06. Preparation and GPU execution

### One ordered program

R01 translates Python composition, including `op_list`, into one ordered
intermediate representation (IR) for all execution paths. Each occurrence
keeps its source position, coefficient, reads, writes, evaluator route
and result lifetime. Preserve repeated occurrences of the same object.
Represent trial states, geometry notifications, exchanges, reductions,
constraints, random events, updates, commits and observation boundaries
at their actual physical instants. Keep a readable Python implementation.

The execution plan binds that program to current resources. Only independent
work may overlap. For example, each fourth-order atomic thermostat substep
recomputes kinetic energy from the current rounded momenta before the chain
update. Neither a step-end reduction nor analytical rescaling can replace it.
Report which source operations each compiled region covers, where it hands
control back and why. A custom step override may require one opaque call
for the entire step. Never execute both that call and its presumed expansion.

During preparation, [S11](#s11-automatic-gpu-memory-planning) maps logical
values to storage. Executors check the actual bindings and enforce completion
dependencies at runtime. Keep planning off the ordinary step path.

### Execution routes

The [compiler](../pydyn/dynamics/compiler) may specialize eligible regions.
Preserve geometry notifications, reductions, stochastic draw order,
constraint placement and request lifetimes. An opaque operation ends fusion.
An opaque call also ends request lookahead. Reconcile its effects and
revalidate the program before continuing. The generic executor delegates
model work to bindings and scientific history to plugins.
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

**Execution policy.** In the target API, `sim.run(n)` defaults to `auto`.
Prepare as needed and reuse a valid plan. Select only optimizations
qualified for this combination under P18. The S11 memory policy is a
separate choice. If no optimization applies, use a supported checked
route only if it fits the budget on every GPU. Keep the force backend,
execution scope and declared ownership unchanged. Apply S02 under `auto`,
explicit preparation and checked execution alike. Honor valid views and
supported edits within each interval. Publish current fields at each public
boundary. No pointer stability across intervals or per-step staging copy
is required. Allow users to disable costly optional compilation.

An optional `sim.prepare()` applies the same policy before a run and reports
the selected route, preparation cost, array rebinding, Python boundaries
and rejection reasons. Preparation, automatic planning, clearing and
graph recapture on started or resumed trajectories preserve scientific
state, including the conditions clock, pending requests, pressure
binding, random streams and history. Check actual coverage at runtime.
`checked` bypasses execution optimizations for
debugging. `resident` requires native integration between scheduled
events. Preserve callbacks, output and saves. Before advancing, reject
incompatible steps such as a force call that requires Python and identify
the cause. Never downgrade a strict request to hybrid or checked execution.
Revalidate after callbacks and apply S08 on partial failure.

The current `prepare(backend="device")` request alone does not prove resident coverage.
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

**Graph reuse.** After preparation, changes in active edges within all
bounds, including a candidate rebuild, must cause zero recompilations and
zero recaptures when all other binding and specialization conditions hold.
P14 verifies this for Flash. Declare dependencies on layout, species,
numerical settings, device and any cell-specific specialization. A cell
update can change edge demand even when cell values are ordinary inputs.
Qualify cell-specialized long-range routes separately. When a dependency
changes, revalidate and rebuild only the affected regions. Record compiler
work independently of graph recording and instantiation.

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

### Random events

R06 addresses each draw by a stable logical event. For layout-independent
streams, use a versioned counter-based generator. Include the effective
trajectory seed, operator occurrence, physical step or attempt, substep,
draw index and applicable global atom ID, bead or mode and component.
Exclude process rank, local slot and execution-plan indices. Specify the
distribution transform. Separate intended streams, even for repeated uses
of one component. A supported stateful generator may remain limited to
its verified layout.

The two PILE half-steps draw separately. Each SIB invocation uses one
sample for its predictor and corrector. Warmup, observation and fallback
must not consume extra trajectory draws. Each MC attempt, including a
rejection, advances its attempt count independently of sweeps and MD steps.
When supported across partitions, select sites from the global eligible set.

Under R04a, preflight and resource staging leave trajectory state, random
streams, attempt counts and history unchanged. Keep initialization draws
separate from draws for the first step or trial. Commit any required
step-zero history once.

## S08. Failure and restart

### R04a. Fresh trajectory startup

MD, standalone MC and minimization share three internal stages. Each
driver keeps its own progress unit and stopping rules for MD steps,
MC sweeps or optimization iterations. In the target interface, `start`
owns startup and `prepare()` only prepares resources. During migration,
`initialize()`, first `step()` or `run()`, and a first `sim.prepare()`
that starts a fresh trajectory follow the same three stages. Attribute
initialization effects only to the last stage.

| Stage | Allowed work | On failure |
| --- | --- | --- |
| Read-only preflight | Check inputs, existing fields, required components, execution scope and known resource limits. | Identify the offending input and allow correction on the same instance. |
| Resource staging | Prepare disposable buffers and random stream descriptions without writing to the trajectory. | Retry on the same instance only after safe cleanup and confirmation of no scientific effects. |
| Scientific initialization | Generate or adopt initial values, populate extensions, initialize samplers and commit required step-zero history. | Lock the driver once partial execution is possible. |

Scientific effects include changes to state or component history, random
draws and MC attempts. On failure, lock if any effect is possible or safe
cleanup is uncertain. This includes custom components with unknown
effects. Exception type and progress counters alone cannot establish that
retry is safe. Restore uses separate validation and loading on a fresh
driver and skips startup initializers.

### Recovery rules

These are requirements for the first refactored release, including runs
without hooks. The following rules also apply to prepared, hybrid and
resident execution. P02 establishes the common failure policy. R04a
applies it across startup paths.

| Event | Required outcome |
| --- | --- |
| Configuration rejected before any mutation | Report the offending input. Allow correction on the same instance only if no dependent state or history could have changed. |
| Startup failure with possible scientific effects or uncertain cleanup, or possibly partial integration, update, commit, callback or deferred validation failure | Stop and lock the trajectory. No further initialization, advance, preparation, replay or checkpoint publication from that instance. Deliver registered error notifications once and preserve the original error. |
| Output failure, including a full disk after a successful step | Stop and lock the trajectory, even if the physical state appears intact. Preserve the previous complete checkpoint. Do not repair or append to a partial output or continue on the failed driver. |
| Candidate checkpoint fails validation, writing or publication | Stop and lock the trajectory. Preserve the previous trusted generation and all its files. Never resume from an unpublished candidate. |
| Unsupported format, force backend mismatch or incompatible scientific identity | Reject the restore before applying saved state. Do not substitute another force backend or infer missing identity fields. |
| Failure after loading has started to mutate state | Discard the partially restored driver. Retry only on a new instance. |

**Example.** A trajectory file fails during step 1000 output. The latest
trusted checkpoint is step 900. Repair the destination, start a fresh driver
from step 900 and advance from step 901. Write the new segment at the next
scheduled output, keeping the original cadence. Treat rows
after 900 in the old segment as superseded when assembling the resumed
trajectory. Do not reuse a partial frame or advance the failed instance to
1001. With no trusted checkpoint, restart from the original inputs.

### P02. Driver NPZ checkpoints

P02 uses one driver NPZ for complete restart, including enhanced sampling.
Save at a completed boundary with `sim.save_checkpoint(path)` or schedule
`sim.checkpoint_every(interval, path)`. In a fresh process, configure a
matching driver on the original force backend, register the biases and
controllers again and call `sim.restore_checkpoint(path)` before startup.
Remove the dedicated paired MD and sampling checkpoint API and its manifest
reader. Atomic frames and their component companions remain available for
partial exports.

PyDyn validates and publishes the entire trajectory snapshot. pyGAS
exports and restores its own committed history and the force packet
needed for the next kick. Include declared physical model history and
controller progress in the same NPZ. Reject missing required history.
Preserve shared extension slots. Before changing live state, check bias
identities in hook order and any explicit ring reference `T_ref` against
the saved configuration. Restore skips initializers, so their targets
cannot override a conflicting reference. Loading must neither evaluate
the model nor deposit.

### R06. Self-describing checkpoints

A complete checkpoint must describe the scientific configuration and
saved state needed to resume a supported trajectory in a new process.
For example, after NVT equilibration followed by NPT production, a user
can resume NPT without replaying NVT or preinstalling its thermostat.
With the same future inputs on a qualified route, resume must preserve
event order, first uses of history and stopping decisions under S10.
An atomic frame alone is insufficient.

- **Format and system.** Identify the format version, producing PyDyn
  version and unit system. Preserve global atom IDs, species, masses,
  coordinates, momenta, cell and periodic boundaries where applicable.
  Describe field distribution. Bind each atom axis to its ordered global
  IDs, including bead fields and force packets. Realign by ID before use.
- **Scientific identity.** Record a versioned configuration with the driver
  kind, ensemble, constraints, timestep, ordered operators and coefficients,
  force routes, model fingerprints, backends, parameters, schedules and
  stopping rules. Fix the program and declared input channels for the
  stage. Preserve the order of hooks, updaters and scientific callbacks
  within their phases.
- **Components and fields.** Use stable IDs, declared types and schema
  versions. Map named slots and aliases to their logical owners. Record
  units, axes, shape, dtype and payload size for each persistent field.
  Match extensions by slot, type and sharing when registration order has
  no scientific effect. Use the same mapping for validation and loading.
- **Continuation.** Store state and extensions, driver and conditions clocks,
  progress and event counters, pending and applied controls, random streams,
  committed history and force packets needed for the next update. Exclude
  transient caches, pointers, GPU resources, execution plans and graphs.
- **Publication record.** Link the trajectory ID, generation, scientific
  parent, boundary revision, program and field descriptions, actual
  execution route and confirmed output ranges.

#### Starting, resuming, branching and inspecting

R06 replaces the P02 configured-driver restore with one strict resume
operation. These names illustrate the target interface.

| Intent | Contract |
| --- | --- |
| `start` | Start a new trajectory under R04a. |
| `resume(ref, bindings=..., device=..., expect=...)` | Return a fresh driver for a published generation, using its program and verified bindings. Rebuild registered operations without asking the user to attach them again. |
| `fork` | Record a new trajectory ID, parent and explicit transfers for a changed program, potential, ensemble or stopping rule. Validate compatible groups such as piston, chain and reference cell together or explicitly initialize new ones. |
| `inspect` | Read metadata, dependencies and memory requirements offline. Keep frame extraction independent of GPU and model imports. A frame or a component export cannot authorize strict resume. |

An optional `expect` checks the intended program, including initial rules,
against the archive. It cannot replace that program. Also accept expected
trajectory and generation IDs to distinguish replicas of the same job.
Identify mismatches by operation or field. Changing output location or
extending the run budget alone may retain trajectory identity.

Before applying state, verify integrity, versions, required fields,
budgets, identities and bindings, including actual model content
regardless of path. Reject missing or incompatible inputs and schemas.
Use only trusted factories registered locally for known types. Never
import a class named by a file, unpickle objects or run code from it.
Share only verified immutable resources. Allocate private mutable owners,
random streams, caches and output handles. Reject plugins whose side
effects cannot be isolated. Decode into private storage, validate layout,
clocks, driver and component relationships, then bind execution resources
and open new output segments. Discard a failed candidate without changing
the caller's objects. Skip startup draws, initializers, callbacks, external
notifications and step-zero commits on resume.

### Checkpoint identity and publication

- **Keep the original force backend.** Save and validate each route's actual
  force backend, model contents, required numerical settings, property
  bindings, composition order and fixed weights. HotPP Flash cannot resume
  with Native CUDA, even with identical weights. Reject an unknown or
  unavailable original force backend.
- **Changing execution on restart.** With the same physical program and
  scientific configuration, allow qualified changes of dynamics execution
  mode, operator fusion or memory planning. For example, `resident` may
  resume as `checked` on the same force backend if verified. Record the
  actual S06 route and S11 storage plan family, their versions and scope.
  Start with the same layout. Rebuild after restore and allow only tested
  source-to-target transitions within their recorded scope. For `auto`
  select a qualified target within budget or reject before advancing.
  Repartitioning and GPU count changes require separate S09 qualification.
- **Scientific registrations.** Before applying state, match every operation
  affecting future evolution, including stateless callbacks. Match stable
  identity, versioned rule, configuration, phase, cadence, relative order
  among scientific operations and sharing across slots. Preserve every
  registration. Save and restore private history once per owner when present.
  Exclude declared output-only registrations from this comparison. Preserve
  the configured output cadence on the global clock.
- Store the committed bias history and the pre-deposition packet needed
  for the next kick in one generation. Record the packet's phase and
  allowed consumer. Restoring that packet must not reevaluate the model.
  Verify the saved geometry, parameter dependencies and history stage
  before consumption. pyGAS interprets its own history and packets.
- **Controlled values.** Recreate a restartable controller with its original
  configuration. Match its declared fields, initial settings, update rule
  and version. Validate the saved effective values, clock, progress and next
  event together before applying state. Restore them together without
  repeating the last update. This includes controlled weights and resolved
  temperature or pressure targets. Fixed weights must match exactly at
  restore, including manual changes outside a declared controller.
- Save resolved conditions and their clock. Keep a requested pressure
  change separate from the applied load and its reference cell. Restore
  the binding phase so a pending change takes effect once.
- **Event position.** Derive fixed due steps from the program and clock.
  Save adaptive triggers, pending external commands, the last consumed
  command sequence number and any waiting state. Wait for missing future
  inputs. Never replay a command or guess the next one.
- **Piston and chain state.** Keep actual `W` and `R` and their respective
  creation conditions, including temperature, atom and bead counts, and
  whether a ring reference was explicit. Validate active masses, degrees
  of freedom, coupling, chain layout and references against those bindings.
  The current bath may differ. Never reinitialize from it or infer the
  original settings from rounded masses. New masses still require a valid
  positive reference temperature.
- **Stopping.** Distinguish a run budget from a scientific stopping rule.
  For FIRE preserve the generalized force definition, active degrees of
  freedom, scaling, units, norm, threshold, comparison, last decision and
  stop reason. A direct `step()` may have no criterion yet. Require an
  explicit choice before a convergence run in that case. Extra budget
  cannot restart a converged optimizer. A changed criterion starts a new
  stage with explicitly validated transfers of optimizer state.
- Persist the random algorithm, version, distribution transform, effective
  seed and event position or complete stream state, including applicable
  layout restrictions. Check these independently of force-backend identity
  before applying saved data.

#### Publishing a generation

The first R06 storage implementation uses synchronous publication in a
local directory. Version the scientific records, block layout and
publication protocol separately. Any future encoding must reuse the
same scientific registry and checks. Existing single-file saves still
require complete, validated temporary writes before atomic replacement.
Readers may reject legacy formats.

1. **Freeze.** At a completed MD step, MC sweep or optimizer iteration,
   wait for required commits, controls, output confirmations and deferred
   checks. Freeze only on request. Saving must not evaluate a live model,
   consume randomness, change scientific state or replay events. Preserve
   cumulative MC energy if the next decision can read it. Budget the
   snapshot before export (S11). Pause advancement through publication.
2. **Write and verify.** Write immutable typed blocks and a manifest for a
   new generation. Read back the candidate using the reader's checks,
   independent of the writer's live registry. Verify versions, required
   fields, layouts, clocks, finite core arrays and declared invariants.
   Check sizes and digests on publication and read. The manifest covers
   the exact block bytes and the publication record covers the manifest.
3. **Publish once.** Under exclusive publication authority, check the
   expected current generation, persist the files and directories under
   verified storage semantics, then atomically switch the record that
   names the current and previous trusted manifests. A failed save keeps
   the last trusted generation. If confirmation is lost, lock and check
   the authoritative record before choosing a restart. Reject unresolved
   results. Never infer success from the largest step or silently roll back.
4. **Retain the correct output.** Each required writer confirms its phase,
   complete range and digest at the event. The generation references a
   confirmed output prefix. Start new segments on resume and retain
   the original files. Seal trailing output on normal completion,
   even without a new checkpoint. For example, a run ending at 980 after
   saving at 900 can show all four later records at interval 20. Resuming
   from 900 uses the old prefix through 900 and a new segment from 920.
5. **Protect prior work.** An explicit rollback from B to A uses A as the
   scientific parent and source of output, but checks B as the expected
   current generation before replacing it. Report displaced ranges. Use a
   separate branch for independent work. Document reference lifetimes and
   pinning. Retain snapshots in use and all referenced output segments
   and indexes, even when older physical snapshots expire. Reject expired
   references explicitly. Account for the candidate alongside retained
   generations. Cleanup failure cannot undo publication.

## S09. Distributed execution target

Use spatial domain decomposition with one process per GPU for the first
distributed implementation. One trajectory has one logical clock, one cell
and one commit decision. For supported workflows, keep the same simulation
script and opt in through a distributed launch or job configuration.
Discover ranks only within that group. Visible GPUs or concurrent processes
alone must never join independent runs. Ordinary single-GPU execution must
avoid communication setup, halo allocations and per-step rank dispatch.

**Partitioned cold start.** Given one supported structure file, PyDyn
partitions atoms by position and distributes them before GPU placement.
Support chunked host reads and distribution for large inputs. Also allow
direct reads of prepartitioned input. Both routes preserve the same global
IDs independently of how atoms are assigned to ranks.

M03 exercises both routes on two GPUs with unequal owned counts. Compare
ownership and initial fields by global ID. M08 repeats both routes at the
target size. For each route, measure elapsed time and per-GPU peak memory
from input through the first step. Verify that no GPU stages the entire
system and check first-step results by ID and global observables. Test
checkpoint restore separately.

All ranks must pass preflight and finish resource staging before any rank
begins scientific initialization. A failure on one rank at either stage
prevents draws, trajectory writes and step-zero commits on every rank.
Discard staged resources. Retry only by agreement after all ranks confirm
safe cleanup and no scientific effects. Otherwise lock the trajectory.

Before cold-start writes, agree on model fingerprints, force backends,
precision and numerical settings, timestep and event order. Local capacities
may differ. Use a validated reference for M03 and repeat with the actual
models for M04 and M06. Move a boundary atom on one rank between runs
without triggering a rebuild. Query collectively
under S04. Compare both sides' forces by ID and global pressure against
one GPU. A local hit must still account for the remote change.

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
   Size owned atoms, ghost slots and edge buffers per rank. A local resize
   requires a coordinated decision. Retain unaffected graphs on other
   ranks when their mappings, addresses and communication bindings remain
   valid. Report any wider invalidation and its dependency.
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
   stops the group. Ranks may write in parallel. A single publisher
   releases the manifest only after all shards validate. Include empty
   partitions in agreement on clocks, generation, partition version and
   replicated fields. Check complete, unique global ID coverage and
   ordered alignment on every atom axis. Validate the storage semantics
   of the actual deployment separately from the local directory.
   M07 requires same-layout restart on the original backend. Each rank
   reads its assigned shards directly using the published manifest.
   Validate the generation across ranks before applying saved state.
   Restore by global ID without staging the full system on one GPU.
   Rebuild local runtime mappings. Verify the next stochastic and history
   events where applicable. Qualify restart with repartitioning
   or a GPU-count change separately when offered. Reject unsupported
   changes before applying saved state.

## S10. Evidence and release decisions

The task issue names the affected contract IDs, public trigger, reference,
scope, dependencies, acceptance criteria and rollback. The PR records the
tested revision, actual execution route, results, limitations and independent
review. Follow the [contribution workflow](../CONTRIBUTING.md) for test scope.

Use the five overlapping stages in the [roadmap](roadmap.md). Establish
corrected references, migrate State, exercise one program with two models,
qualify execution and restart, then extend to plugins, memory planning and
distributed runs as their dependencies permit. Pause only the affected
path on failure. Repeat P18 for each claimed combination of model, backend,
precision, ensemble, hardware, layout, execution, storage and enabled
features. A single-GPU release can proceed independently of unrelated
distributed or sampling work.

### Three scales of acceptance

Record the corrected reference, workload, precision, device, actual route,
windows, tolerances, statistical tests, memory limits and maximum permitted
slowdown before examining candidate results. Calibrate numerical limits in
P05 and P06 using repeated same-route runs. Leave uncalibrated limits open.
A change requires separate justification and independent review. Never
relax a limit to accept an observed result.

1. **Exact events.** Match the physical program and order, clocks, control
   phases, attempts, random event identities, rank agreement, commit and
   deposition counts and failure boundaries. Verify unique ownership of
   every global atom ID within each layout. The owning rank can change.
   Match each output to its declared global cadence and compare common
   schedules across runs. Honor any explicit bitwise guarantees.
2. **Substeps and short windows.** Against an independent reference compare
   energy, per-atom force components, full virial, coordinates, momenta, cell
   and applicable piston and chain variables. Check the first resumed step,
   the next relevant event and the endpoint of a predefined short window.
   Measure restart deviations against same-route repeat variation.
3. **Long trajectories.** Check NVE energy drift and timestep convergence.
   For NVT and NPT compare equilibrated distributions and fluctuations of
   temperature, pressure and volume as applicable. Report equilibration,
   autocorrelation, effective sample size and uncertainty. Choose relevant
   conserved quantities or observables for NPH, spin and biased dynamics.
   Long runs need no atom-by-atom endpoint match across paths. Agreement in
   distribution cannot override a failed event or short-window check.

See [scientific acceptance](../TESTING.md#scientific-acceptance) for the
measurements and [task checks](../TESTING.md#checks-by-task) for coverage.

### Reference cases

- **Program.** Verify individual substeps and the first resumed step
  against a numerical reference independent of the production IR, planner
  and kernels under review. An unprepared run can still share their code.
- **Two real models.** Before freezing shared interfaces or broad optimization,
  combine P05 with minimal R01 and R02. Run the same large-cell, single-GPU
  NVE Verlet sequence with real NEP and one real HotPP backend. Compare each
  with its own corrected reference. Record model and library hashes, actual
  backend and flags, initial state and event schedule. Check image edges,
  requested energy, forces and full virial, calls, copies, waits, complete
  steps, real output and a disk restart in a fresh process. Leave native
  calls, dynamic edge packing and differentiation in adapters. Revisit the
  boundary if the second model needs a new integration loop or breaks the
  specialized NEP path. This early check precedes full R06c and backend
  qualification.
- **Stateless control.** In R05 scale momenta every 100 steps. Check step
  81, the control at 100 and the next force. Allow a different read-only
  log. In R06c save at 80 and repeat these checks in a fresh process
  without reattaching the control. Reject a missing
  implementation or an explicit `expect` that omits the control, changes
  its cadence to 200 or reorders dependent controls before applying state.
- **Commit.** Schedule deposition, observation and saving together. Check
  one deposit and the observed clock. Separately fail the commit and the
  output and verify the different completed counts under S03 and recovery
  from the previous generation.
- **Reuse.** For `n` positive velocity Verlet steps from a cold start with
  one deterministic geometry-only provider, distinct successive geometries,
  fixed parameters, no extra requests or invalidations and reuse across
  steps, expect `2n` force uses and `n + 1` actual evaluations. Report
  extra diagnostic evaluations separately.
- **Observation.** Request energy, temperature and pressure together
  after the last kick. Reuse a valid configurational virial, but compute
  the kinetic tensor from the final momenta. Repeat with an earlier callback
  that changes coordinates. Refresh the affected results before observation.
  Schedule a save on that event and verify continuation and output cadence.
- **Control.** In R05 at a completed-step boundary, read a weighted energy,
  let the controller change one weight from 0.2 to 0.6 and read again.
  Verify each reading against its own weights. In R06c save after the
  second read and resume in a fresh process
  with `expect` specifying the original 0.2. Verify the first resumed step uses
  0.6 and the next control event matches continuous execution. A changed
  fixed weight or control rule must fail before mutation.
- **Publication.** After a successful save, exercise three failures
  separately on the next save. Cover candidate validation, writing and
  atomic replacement of the file or publication record. For sharded saves
  also fail one shard and publication after all shards succeed. Confirm
  locking, no failed generation published and fresh-process recovery of
  the previous generation. Test lost confirmation separately. Verify
  normal output closure, a stale writer and two successive rollbacks.
- **Randomness.** Verify distinct streams, intended sharing, distribution
  and correlations. For each qualified layout-independent route, compare
  the next draws by physical ID across migration and fresh-process restart.
  Check trajectories separately at the agreed numerical tolerances.
- **Pressure.** For deformed nonhydrostatic `MTTKNPT` with `couple="none"`,
  change only the constant x target with `sim.context.update_target_stress`
  between steps. In R05 check the boundary immediately, after preparation
  alone and after explicit binding. Only the last case binds the new
  load at that boundary. In R06c save in all three cases, resume in fresh
  processes and compare to matching continuous controls. Retain or
  withdraw the request before propagation. Verify clocks, unchanged
  axes, pending and applied targets, reference cell, external work
  gradient, first piston half-step, subsequent cell and exactly one
  binding per effective change.
  An equivalent change from 0.3 GPa to 3000 bar preserves the reference.
  See the [pressure test](../TESTING.md#nonhydrostatic-npt-restart).

### Evidence for release

| Claim | Evidence required for the affected path |
| --- | --- |
| Correct inputs and forces | Compare image-resolved edges, energy, force components and the full virial against an independent or validated reference. Include cutoff crossings and valid oversized shared lists. |
| Equivalent dynamics | Compare matched initial states and short trajectories. Check conservation and time-step convergence where applicable, and equilibrated distributions for controlled ensembles. Preserve active pressure axes, MTK corrections and external work. |
| Safe recovery | Compare continuous execution with save, exit and fresh-process restore on the original force backend. Check the first resumed step, next control, random or deposition event, short-window endpoint and output segments. Cover force backend rejection and a failed output destination. |
| Change of execution mode or optimization | Repeat the recovery comparison for each supported transition. Verify the actual routes. Scheduled event order and trajectory counters must match exactly. Compare physical results at predefined tolerances without requiring bitwise equality across routes. Reject unqualified transitions before advancement. |
| Faster production | Interleave matched runs with identical model, precision, steps and outputs. Report variability, elapsed time per complete step, simulated time per day and peak device memory. Separate startup, profiling and component timings. |
| Stable graph reuse and growth | P18 checks [capacity evidence](../TESTING.md#dynamic-edge-capacity) per route. Separate startup and recovery, stable steps, neighbor rebuilds and resize events. Include all stalls in time to reach the same physical endpoint. Report event causes and counts even when no speedup is claimed. |
| Multi-GPU benefit | Use the slowest rank's synchronized elapsed time. Report fixed total size and fixed atoms per GPU separately. For systems exceeding single-GPU capacity, report capacity and absolute time without inventing a single-GPU baseline. |

Keep small cells and empirical potentials for rapid checks. A production
default requires large-system evidence for the actual combination, including long runs,
two successful saves, a fresh-process restart and a rollback rehearsal.
For paths that rely on memory planning to fit, apply the S11 rollback rule.
Match initial states, devices and timestep. Compare no output, production
cadence and frequent observation. Report model calls by purpose, bytes
copied, host and communication waits, and ordinary and rebuild steps
separately. Include output completion and checkpoint publication in
long-run wall time. Keep routes without scientific, failure
or required restart evidence disabled or use a verified fallback. A correct
route with uncertain performance can remain opt-in. A correctness fix can
ship independently of a speedup.

## S11. Automatic GPU memory planning

R07 lets the executor derive copies, storage reuse and release from the
ordered program. Operators and adapters declare what they read, write,
retain or borrow, permitted overlaps and completion signals. A Python
integrator need not schedule copies. The planner manages PyDyn buffers
within a trajectory. Respect the existing CuPy, Torch and native owners.
Keep model-private workspaces outside the plan and account for any inputs
retained for derivatives.

**Memory policy.** Choose a memory mode independently of the S06 execution
policy. Consider only qualified plans that satisfy the requested execution
constraints and fit the budget on **every GPU**. No mode may change the
force backend, precision, physical program or neighbor coverage.

| Mode | Preference among feasible plans |
| --- | --- |
| `auto` (default) | Prefer the shortest expected wall time per complete step, based on matched production runs under S10. Without evidence of a gain, keep a qualified baseline if it fits. |
| `performance` | Preserve overlap between computation, communication and output. Prefer separate buffers when reuse would serialize independent work. |
| `memory` | Prefer a lower peak memory footprint per GPU. Allow waits for prior users to finish so buffers can be reused safely. |

Accept a per-GPU planning budget at construction and for restore, before
`prepare`. If omitted, estimate and report a conservative budget from
available memory and current allocations. Make two decisions.

1. **Screen without mutation.** Use input and checkpoint metadata, known
   capacities, minimum workspaces and simultaneous staging allocations.
   Reject known budget or strict execution conflicts before drawing initial
   values, committing step-zero history, applying saved state or dismantling
   a working plan. This check preserves the S08 restore-before-prepare order.
2. **Confirm at binding.** Check actual layouts and capacities and account
   for graph pools, old and new buffers, and external allocator headroom.
   Report unmeasured costs. A budget cannot guarantee allocation success.
   Follow S08 after any partial failure and discard a partial restore.

Start with separate buffers and qualify bounded single-stream reuse first.
Extend to multiple streams, graphs, dynamic growth and communication only
as each is verified. Single-GPU operation needs no global optimizer.
Reconsider only at a safe boundary when assumptions change, for example
when a neighbor list outgrows its buffer.
Keep planning off ordinary steps. Ranks must agree on a feasible transition
or stop together. If no plan fits, report the affected GPU, required peak
and available budget. Reject before mutation or stop under S08 after work
has begun. Never retry a partial step. On restart, rebuild the plan and
verify the actual source and target paths even when the mode is unchanged.

### R07a. Values and storage

Each declared write produces a logical value, even in place. Distinguish
a field's schema version, its current value and the generation of its
allocation. A version cannot certify unchanged inputs at a writable public
boundary. Preserve S04 checks.
Bind each view to the device, owner, underlying allocation, byte offset,
shape, strides, type, alignment and capacity. Track partial overlap across
slices and DLPack views. Object identity and pointer equality alone cannot
establish independence or lifetime. Treat uncertain overlap as possible.

### R07b. Copies and reuse

R03 decides whether a result remains scientifically valid. R07 separately
decides when its storage can be overwritten. Follow all live aliases across
branches, repeated steps, callbacks, commits, output and recovery boundaries.
For example, the final Verlet force can remain live through the first kick
of the next step. Keep public `State` views bound to their declared purpose.

Derive each value's lifetime from its producers and consumers. Assign
compatible private values to the same slot only when their lifetimes
cannot overlap under the chosen schedule. Preserve separate slots when
reuse would introduce an unwanted wait. Recheck assumptions before writes
and retain a validated plan with separate storage as a fallback.

| Situation | Planner action |
| --- | --- |
| A consumer only reads within a guaranteed lifetime | Pass a read-only view. A producer may write directly into a validated destination under S04. |
| A result must survive its borrow or become independent history | Copy before expiry. Preserve required aliases within the snapshot. Keep borrowed physical and bias forces intact. Accumulate in a separate owned total. |
| An old value in a compatible private slot is no longer needed | Reuse the slot after all prior accesses. In-place updates also require explicit operator permission and safe ordering of overlapping reads and writes within the operation. |
| An opaque call may retain a view or its effects are unknown | Exclude exposed storage from reuse until release is established. Use the checked path with independent storage where safe, or reject before mutation. |

**Checkpoint buffers.** Before materializing a payload, obtain its shape,
size, scratch requirements and chunking capabilities from each owner.
Freeze dynamic history size and version at the same boundary. Plan bounded
transfers, encoding and readback before export. Count any unavoidable
full copies. Stream into private final buffers on recovery where possible.
Measure per-GPU, host and pinned memory, disk peak, publication stalls
and cold recovery through recapture and the first continued step.

### R07c. Completion and release

For overlapping bytes, order reads after prior writes. Order writes and
release after **all** earlier reads and writes, even for an output with
no readers. Include asynchronous snapshots, transfers and graph replays.
Use stream order or explicit dependencies without adding a device-wide
synchronization per step. Retain graph bindings while replay is possible.
Before retiring them, prevent further launches and honor the graph owner's
last launch and all external accesses. Wait for send completion before
reusing a send buffer and for receive completion and device visibility
before reading it, including host staging. On failure follow S08–S09.
Isolate buffers with uncertain completion from further use.

### R07d. Capacity and rebinding

R07 chooses among feasible reserves using the P09 demand estimates
and each adapter's declared workspace and layout constraints. Compare
the cost of extra padding and retained graph pools against the cost of
growth. Prefer a small set of measured capacity levels when beneficial.
Avoid shrinking on every drop in active length. Budget model-private
allocations without taking ownership. Treat observed high-water marks
as hints. Recompute the allocation on restore. Keep live capacities,
addresses, graphs and counters out of scientific checkpoint identity
while preserving required model settings and scientific limits.

Check bindings at public entry and after opaque changes. Validate all
replacements together and import their original values even if sources
overlap destinations. Equal-size migration can change atom mappings.
Across ranks, agree on growth or stop before the next dependent exchange
or replay. Within capacity, update active lengths and respect the model's
shape contract. Check S05 limits before bounded writes.
For supported growth, switch affected buffers, views, plans and graph
bindings together at a safe boundary. Preserve live values, revalidate
and recapture where needed. Keep old allocations until all uses finish.
Otherwise report required and available capacity and stop. Preserve
scientific limits. Never truncate, evaluate again for an acquired result or
replay partial work. Rebuild plans from restored state on restart.

### R07e. Evidence and default selection

Report the requested mode, effective budget and estimated peak per GPU,
the selected plan, the actual path and reasons for any change. Different
modes may select the same plan. Compare estimates with measured peaks.

Explain each planned copy, reuse, wait or fallback by its source operation
and lifetime constraint. Compare against a validated plan with separate
storage and identical R03 decisions. Apply S10 to complete trajectories.
Measure peak live bytes by unique allocation, allocator reservations and
observed per-device peak separately. Include external workspaces, graph
pools and overlapping generations during growth. Record coverage gaps.
Never sum independent peaks. For ordinary and rebuild steps, count actual
direct writes, reuses, copies and fallbacks. Report copy bytes by purpose
and direction, waits, reallocations and recaptures. Qualify only exercised
paths. Compare speed on the same large system that fits both plans.
Beyond the reference's capacity, report its failure point, the demonstrated
system size and absolute time under the same memory budget. Do not
extrapolate a speedup.

A production capacity claim must fit the same per-GPU budget from input
through initialization, warmup, capture, first step, ordinary and rebuild
steps, checkpoint publication, fresh-process restore through the first
resumed step, replanning, clearing and exit. Measure each stage separately.
Count coexisting old and new allocations, including restore staging and
resources awaiting their last user. Verify safe release even when a
fallback plan would not fit.

**Rollback at the capacity limit.** Rehearse disabling the optimization
at a safe boundary on a large system that both plans can run. If only the
optimized plan fits the target size, verify rejection before mutation or
a safe stop under S08. Preserve the last trusted checkpoint and demonstrate
recovery on the original backend with a plan that fits. Record that the
target size cannot continue with the optimization disabled. A safe stop
does not count as successful rollback at that size.
