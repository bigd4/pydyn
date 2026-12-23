# Force providers and evaluation

## Routing and reuse

- Follow the [force protocol](../../docs/developer_manual.md#force-property-protocol).
  Keep `ForceEvaluator` on the requesting side. Reject it and subclasses in
  provider slots at construction, registration and default replacement.
  Never implicitly unwrap a default. Preserve ordinary Python providers,
  dedicated adapters and independent operator routes. Check instance then
  full MRO for capabilities, skipping only the base `ForceModel` placeholder.
  Explicit routes win.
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
- Distinguish unknown (`None`) from explicitly empty declarations, including
  mutations. Default caching requires complete state/context dependencies,
  parameter keys and exact equality. Use `CACHE_ALIASES` on capture and match.
  Store each core field once per snapshot, keep extension paths exact and
  copy nested mutable inputs independently without changing container types.
  Invalidate even providers without State dependencies on a full reset.
  Notify optimized integrators of external edits. They own saved forces.
- For [linear composition](../../docs/developer_manual.md#linear-force-composition-contract),
  keep nested groups and separate wrapper/child snapshots. Copy unscaled
  child outputs before the next call and own scaled totals. Component energy
  retention is opt-in. Include weights in cache keys. Update atomically between
  completed steps, invalidating all packets. Propagate resets, failures, fresh
  calls and batch boundaries to all children. Unknown providers stay checked.
- Legacy bias adapters refresh routes, capabilities and dependencies before
  cached or fresh requests. Honor opaque physical cache policies. Freeze
  prepared routing and error-hook identities. Run their overrides at checked
  failure boundaries outside native MD.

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
