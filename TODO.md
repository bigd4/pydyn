# TODO

## Checkpoint format and migration

- [ ] Define how component checkpoint files identify their format version and
  which earlier versions the reader supports. Validate compatibility before
  replacing any live component state.
- [ ] Preserve the MTK piston coupling when restoring a compatible legacy NPT
  checkpoint. Older files record `components`, `component_taus` and
  `pressure_dof` but omit `couple`. Use the writer's counting rule when it
  uniquely identifies the coupling and agrees with the receiving configuration.
  Reject ambiguous or incompatible files before changing the piston.
- [ ] Keep a regression for the case found in !27. In one initialized isotropic
  NPT simulation at the same step and time, load an old file without `couple`,
  then a matching current file with `couple="xyz"`. The current reader clears
  the configured coupling on the legacy load, so the second restore fails and locks the driver.
  Check that both restores preserve the binding and allow the next MD step.
  Include old-only, current-only and ambiguous legacy files as controls.
