# Ensembles

## Initialization and spin

- Rescale `3N` Maxwell momenta before constraint projection. For repeatable
  runs seed CuPy on the current device before initialization. Verify startup
  hashes and repeatability before long runs.
- Fixed-spin `magnetic_moment` is dimensionless normalized magnetization.
  Spin NPT reuses the extension's direction-based temperature estimate and
  zero-denominator handling.
- For temperature ramps keep reference-temperature chain masses and resolve
  current targets on each substep.

## Classical MTK

Use [NPT rules](../../../docs/developer_manual.md#directional-npt-development-notes)
also for NPH and switches.

- Require finite positive signed cell determinant before initialization writes
  and once per public `run` or direct `step`, even with copied pistons. Custom
  cell writers preserve handedness. Controlled Cartesian axes must lie in the
  span of periodic cell rows regardless of row order.
- Count one piston thermostat DOF per coupled group, independent active normal
  or active shear. Check layout and coupling before initialization writes and
  at public entry. Match `pchain` and its final unit-mass, zero-position,
  zero-momentum dummy. Retain compatible chain history.
- Only initialization may create an [NPH piston](../../../docs/developer_manual.md#classical-nph).
  Require finite positive reference temperature for fresh masses even with
  zero particle momenta. Before each step's hooks or writes, require the piston
  and check the pressure stage. Keep the piston chain. For static active stress
  and temperature, include reference-cell work in extended enthalpy.

## Pressure targets

- `update_target_stress` preserves omitted schedules, units and clocks.
  Assignment replaces all targets. Reject missing active targets before
  publishing conditions, writing state or preparing resident drives. Check
  resolved coupled pressures for equality before hooks or writes without
  reevaluation. In `validate_specification` overrides forward `defer_custom`
  by keyword.
- Only active schedules select work, drive and static diagnostics. Overridden
  constant evaluators count as scheduled. Use current-step stress for ramps.
  Compare finite static targets in eV/Å³ within two adjacent FP64 intervals
  on live and copied pistons. Equivalent units retain the reference. Check
  copied bindings before initialization writes.
- P02/P06 preparation can bind changed static loads. In
  [R05](../../../docs/architecture.md#observation-control-and-output)
  defer until propagation entry or explicit application at a completed boundary.
  Rebuild work once, preserving particles, piston inertia and momentum, and chains.
