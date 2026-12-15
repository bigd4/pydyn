# TODO

## PIMD centroid umbrella sampling

- [ ] Revisit PBC handling when revising the coordination bias. With a fixed
  box and `State(..., pbc=None)`, ASE EMT uses open boundaries while the
  coordination bias infers periodic axes from the cell. This can add a
  spurious coordination force across an open face. Define how the physical
  and bias paths resolve omitted flags consistently. Verify omitted flags,
  explicit open boundaries and mixed PBC through `Simulation.run()`, including
  the CV, bias force and completed-step COLVAR output.

## Checkpoint format and migration

- [ ] Add fixed-cell PIMD umbrella restart. Capture unwrapped bead coordinates,
  bead momenta, PILE-L random-stream state, the simulation clock and the last
  evaluated window observation. Verify the physical potential identity and the
  CV, neighbor and restraint settings on restore. Validate COLVAR cadence and
  append boundaries against an uninterrupted run. Centroid frames and COLVAR
  rows alone cannot recover the ring or the random streams.
- [ ] Define how component checkpoint files identify their format version and
  which earlier versions the reader supports. Validate compatibility before
  replacing any live component state.

The legacy MTK tasks below apply to formats the reader still supports.
For unsupported versions, verify rejection before any live state changes.
See the [checkpoint policy](docs/roadmap.md#design-decisions).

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
