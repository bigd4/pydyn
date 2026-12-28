# Dynamics execution

Keep MD drivers, velocity and canonical-spin initializers, ensembles and operators in
`pydyn.dynamics`. Use that package or its submodules. Do not restore top-level
aliases or the old simulation, initializer or ensembles modules.
Follow the [driver boundaries](../../docs/developer_manual.md#algorithm-subsystem-boundaries)
for shared state, lightweight imports and embedded MC updaters.

## Ordered execution and callbacks

- Keep native imports lazy. Only absent optional extensions permit a
  missing-module fallback. Report broken imports and check resident ABI
  compatibility before allocating state or capturing graphs. Follow the
  [installed wheel checks](../../TESTING.md#verify-an-installed-wheel).
- Keep preparation explicit and instance-local. Under the future
  [S06 policy](../../docs/architecture.md#execution-routes), automatic and
  explicit preparation share a plan. Only P18-qualified defaults may be
  automatic. Preserve live views and reject unsupported strict resident
  requests before advancing.
- Ordinary dispatch, prepared `auto` and `checked`, and both hybrid and
  resident device lowering share the private ordered program. Bind device
  instructions and graphs to their source occurrences, including repeated
  uses of the same operator. Reuse their lowered pointwise expressions.
  Keep every occurrence, evaluator, coefficient, effect and geometry boundary,
  resolved substep constraints, private reduction marks and opaque steps.
  `checked` disables generated dispatch, lowering, fusion, capture and request
  lookahead, including in delegated `Ensemble.step`. Keep provider and callback
  checks and the selected force backend.
- Follow [prepared execution](../../docs/developer_manual.md#prepared-dynamics-execution)
  for generated calls, request scopes, unwinding and the interpreter fallback.
  Bind only generated numeric names. Revalidate structure on public run and
  direct step entry and after opaque callbacks. Keep numeric inputs live.
  Freeze bound request methods. Omit only the original empty `SimulationHook`
  step methods and keep their identities in the signature.
- Trust built-ins only by definition-time method and metadata identity.
  Check class and instance overrides, including schedules, context, constraints
  and observer dispatch. Keep unknown overrides in checked Python and
  invalidate plans on relevant changes. Integrations register immutable
  [exact-class adapters](../../docs/developer_manual.md#optional-execution-adapters)
  in their own packages. Freeze registrations and keep core probes independent
  of sampling and Torch.
- Use [shared callback schedules](../../docs/developer_manual.md#explicit-callback-schedules).
  `attach` intervals are positive and count completed steps. Batch only up to
  a verified boundary. Unknown or overridden legacy observers run per step.

## Force routes and failures

- Apply [device route checks](../../docs/developer_manual.md#prepared-and-resident-execution-contracts).
  Deduplicate program routes by identity. Freeze the optional ensemble
  evaluator for compatibility checks and invalidation only. Hybrid nodes
  use their own evaluators. Replan requests from bound effects at local
  Python operators even with declared read-before-write semantics. Keep
  overridden context resolvers on Python dispatch for per-step constraints
  and DOF. Bind atomic thermostat inputs once before device selection.
  Capture only proven fixed DOF. Before rebinding pressure or selecting
  fallback, check known targets at the step clock and chain configuration
  against the zero-clock reference. Reject known conflicts without changing
  completed conditions or external work. Defer unknown inputs to Python.
  Report missing or multiple resident routes before allocation and retain
  the reason on hybrid fallback.
- Compare the effective NEP rebuild schedule and bindings, including after
  callbacks. Lazy creation of a default Verlet list alone changes neither.
  Count diagnostic evaluations separately and preserve committed bias packets.
- Continuous and hybrid execution share one cursor. For an
  [opaque operator](../../docs/developer_manual.md#5-retain-unsupported-operations-as-local-python-nodes),
  end lookahead and invalidate all providers before and after the call. Keep
  geometry notifications. Acknowledge only after success, validation and
  rebinding. Never replay a pending or failed step. Lock partial failures
  even without sampling and require fresh restoration. Keep progress, commits
  and observation outside mid-step resumes. Advance native counters only
  after commit validation.

## Numerical changes

- For prepared NPT, follow the [affine and chain paths](../../docs/developer_manual.md#prepared-dynamics-execution).
  Validate current arrays and returned forces before allocation or launch.
  Use the current CuPy stream, per-call scratch and owned outputs. Preserve
  separate geometry notifications. Consume acquired forces once on fallback.
  Missing optional binaries retain CuPy. Broken installed binaries raise.
- Check [NPT arithmetic](../../docs/developer_manual.md#npt--sampling-performance-work)
  items 4, 7, 9, 10 and 14 for diagonal flow, MTK projection, kinetic
  preparation, box momentum and tensor external work. Restrict affine
  shortcuts to the declared built-in normal-only FP64 paths. Preserve
  matrix, spectral and component references, multiply-before-add updates
  and deposited-history restart tolerances.
- Preserve the [fourth-order recurrence](../../docs/developer_manual.md#fused-thermostat-chains).
  Validate chain dimensions and storage before warmup or capture. Recompute
  from published, rounded FP64 momenta every atomic substep. Compile
  `pow(p, 2.0)/m` with CuPy default flags separately from non-FMA recurrences.
  Keep the original CuPy sum and post-sum conversion. Preserve helper overrides
  and invalidate on helper or weight changes. Round the virial sum before
  component extraction. Defer only pure built-ins.

## Compilation and resident storage

- Follow the [pointwise compiler](../../docs/developer_manual.md#typed-pointwise-operator-compiler)
  and [registration rules](../../docs/developer_manual.md#4-register-an-existing-python-class).
  Freeze immutable programs, exact-class registrations and effects. Never
  interpolate user source. Keep request, geometry, reduction and opaque
  boundaries, ordered FP64 stores and explicit FMA. Check device, layout
  and aliasing before writes and rebind current pointers per launch.
- Lower the [native program](../../docs/developer_manual.md#effect-bearing-native-npt-instruction-ir)
  from actual occurrences in `compiler/npt.py`. Preserve source indices,
  exact geometry checks and reduction order. Coalesce only known immutable
  routes. Never bypass override checks via legacy lowering. Validate ABI 4
  with one timestep per instruction and separate momentum and position.
  Never replace a running plan. Capture state-only pointwise nodes at stable
  addresses without per-step Python. Retain generated kernels and graph
  storage. Keep reduction slots independent and never infer force validity
  from momentum changes.
- Follow [resident ownership](../../docs/developer_manual.md#resident-device-execution).
  Explicit device mode retains State identity and owns live buffers. Copy
  history independently. Preparation and clearing may rebind arrays. Import
  same-layout replacements at public boundaries only. Changes to layout,
  device, species, PBC, extension identity or configuration invalidate plans.
  Keep auto ownership unchanged. No concurrent external writes, graph
  workspaces as saved results, or execution resources in checkpoints.
- Warm up independent data. Never replay live state during capture. Follow
  the [GC guard](../../docs/developer_manual.md#cuda-graph-capture-and-cyclic-resources)
  through all failures. Synchronize and release through the native
  `DeviceGraph` last-launch event across streams and C++ launches. Retain
  captured resources until then. Do not add a second CuPy event.
- Check [atomic and spin coverage](../../docs/developer_manual.md#ordinary-atomic-instructions-device-abi-4)
  before extending the common loop. Derive pressure resources from operators.
  Require full 3D PBC for continuous native NEP. Preserve checked provider
  boundaries elsewhere. Follow the [spin rules](../../docs/developer_manual.md#layered-native-operator-coverage)
  for active-site order, live inertias and kinetic reductions. Refresh active
  DOF before freezing masks and DOF. Preserve inactive zeros and never reset
  chain masses or history on rebind. Use one CuPy noise draw for both checked
  SIB magnetic requests and an independent `State.copy()` predictor. Restore
  the trajectory-owned CUDA noise stream on a matching backend.

## Evidence

Read the [negative results](../../docs/developer_manual.md#negative-optimization-results-and-cleanup-policy)
before revisiting a rejected path. Require a changed premise and paired
same-GPU evidence. Separate actual launches, generated regions, resident,
hybrid and fallback coverage, Python calls and readbacks. Keep instrumentation
out of scientific state. Graph submissions establish neither kernel counts
nor throughput. Compare generic, plan-only, fused, CuPy, affine-only and
native variants as applicable. Freeze the original source and binary for
cumulative comparisons on one GPU. Compare general native execution against
the frozen specialized binary separately from Python gains. Keep reference
switches and frozen baselines in tooling. Label small Heisenberg fixtures and
account for provider axis-unique costs before drawing scheduling conclusions.
