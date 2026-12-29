# Force providers and evaluation

## Routing and reuse

- Follow the [force protocol](../../docs/developer_manual.md#force-property-protocol).
  Keep `ForceEvaluator` on the requesting side. Reject it and subclasses in
  provider slots at construction, registration and default replacement.
  Never implicitly unwrap a default. Preserve ordinary Python providers,
  dedicated adapters and independent operator routes. Check instance then
  full MRO for capabilities, skipping only the base `ForceModel` placeholder.
  Explicit routes win.
- Resolve nested property intersections from the leaves up at registration,
  before initialization and plan capture, on external full invalidation and
  before [checkpoint identity checks on restore](../AGENTS.md#progress-and-restart).
  Probe candidates and check histories without modifying declarations or
  evaluating providers.
- For [public result snapshots](../../docs/developer_manual.md#public-result-snapshots),
  return independent values from `sim.get_forces()`, `get_potential_energy()`
  and `get_virial()` at initialized MD boundaries and during output after
  commit. Select actual requests by evaluator identity. An explicit `route`
  overrides `default_force_route`. Without either, require a unique route.
  Preserve property routing. Return weighted totals or a named `component`
  without its outer weight, retaining any weights inside it.
- Before evaluating any component for a public read, check all relevant
  history owners through `validate_result_read`. Include retained component
  energies and zero-weight terms even for a named component. Reuse the
  applicable pre-deposition packet even after invalidation. Keep writer
  and history snapshots independent.
- [Bind](../../docs/developer_manual.md#trajectory-bindings-and-short-reads)
  each stateless definition once per trajectory. Reuse repeated references by
  identity within that binding only. Return ordinary evaluators with fresh
  providers, workspaces and neighbor services. Borrow diagnostic results from
  one provider on the calling device and stream. Copy before scope exit,
  another call, mutation or invalidation. A fallback consumes acquired forces once.
- Group, [plan](../../docs/developer_manual.md#operator-request-planning-and-mutation-notifications)
  and invalidate by evaluator and provider identity. Keep owners alive.
  Preserve first-use order and support unhashable providers. MC local energy
  differences need one provider for all terms. Expand requests only within
  explicit read-before-write operators and valid input lifetimes. Keep
  operator order, time coefficients and separate opaque predictor evaluations.
  Borrow requested values directly without inspecting provider internals.
  At unchanged inputs, providers keep each output valid throughout a joint
  request, including nested calls, fresh fallback and lookahead. Isolate
  live outputs and order cross-stream reuse. Forward legacy bias refreshes
  to the selected physical routes. Reserve full resets for invalidation.
- Distinguish unknown (`None`) from explicitly empty declarations, including
  mutations. Default caching requires complete state/context dependencies,
  parameter keys and exact equality. Use `CACHE_ALIASES` on capture and match.
  Store each core field once per snapshot, keep extension paths exact and
  copy nested mutable inputs independently without changing container types.
  Invalidate even providers without State dependencies on a full reset.
  Notify optimized integrators of external edits. They own saved forces.
- For [invalidation](../../docs/developer_manual.md#optional-accelerated-force-lifecycle),
  never inspect or reset another provider's `state`. Call `invalidate_results()`
  when available. Clear only public `results` if the hook is absent and try
  to clear them if it raises. Providers own private cache invalidation.
  Clearing `results` alone cannot authorize a fresh evaluation.
- For [linear composition](../../docs/developer_manual.md#linear-force-composition-contract),
  keep nested groups and separate wrapper/child snapshots. Copy unscaled
  child outputs before the next call and own scaled totals. Component energy
  retention is opt-in. Include weights in cache keys. Update atomically between
  completed steps, invalidating all packets. Propagate resets, failures, fresh
  calls and batch boundaries to all children. Unknown providers stay checked.
- Legacy bias adapters refresh routes, capabilities and dependencies before
  cached or fresh requests. Honor opaque physical cache policies. Freeze both
  registries (adapter and physical evaluator), routing and error-hook identities
  in the prepared signature. Run overrides at checked failure boundaries
  outside native MD.
  If optional outputs can change the physical provider set, exclude only
  that evaluator/model pair from request coalescing and omit its variable
  dependencies from the plan signature. Preserve write barriers and actual
  dependencies for partial cache invalidation.

## Model-specific checks

- Read the [neighbor checks](../neighbors/AGENTS.md) when changing physical
  cutoffs, input packets or shared search. Result invalidation never replaces
  neighbor safety. Follow the [UFM contract](../../docs/developer_manual.md#ufm-provider-contract)
  for immutable pair parameters and checked half lists. Include the energy
  shift in cache keys. It must leave force and virial unchanged.
- Follow the [native NEP contract](../../docs/developer_manual.md#native-nep-backend)
  for legacy default-stream execution, fresh publication and device
  cell updates. Cache complete E/F/virial packets at exact geometry. Copy
  borrowed engine arrays for history. Never add bias in place. Reuse
  independently checked species mappings through cell-only updates.
  Clear fixed-cell bindings on result invalidation and discard
  metadata on engine replacement or failed device updates.
- Follow the [spin field contracts](../../docs/developer_manual.md#fixed-nominal-spin-field-contracts)
  for independent extension copies, marker geometry and isolated real Torch
  checks. Use `m = nominal_mu * vector` even at nonunit SIB midpoints.
  Eager SOC needs a frozen private model, fresh raw-moment gradients and
  original HOTPP features rebuilt each call. Publish `SPIN_TORQUES = nominal_mu * F_m`
  once from full magnetic forces. Keep scoped unoptimized TorchScript spin
  execution on every request to preserve later radial derivatives.
