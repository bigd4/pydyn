# PyDyn Test Suite

Use [CONTRIBUTING.md](CONTRIBUTING.md) for review and GPU scheduling,
the [developer testing matrix](docs/developer_manual.md#testing-matrix)
([中文](docs/developer_manual_zh.md#测试矩阵)) to select checks, and
[roadmap acceptance](#roadmap-acceptance) for planned capabilities.

## Test environment

Use Python 3.10 or later, pytest, the [project dependencies](pyproject.toml),
a working CUDA GPU and matching CuPy. Check the imported PyDyn path and
build native extensions for the tested sources and environment. Isolated
NumPy fixtures do not provide a CPU simulation backend.

The shared [pytest fixtures](tests/conftest.py) replace Torch with a mock.
Use real Torch in isolated processes for model and sampling checks. The
suite invokes the sampling checks in a subprocess. To run them alone use
`python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q`.
Run [HotPP consistency checks](tests/gpu_checks/hotpp_consistency.py)
separately with matching external weights. Keep private inputs untracked.
Reserve GPUs centrally, with shared/default CUDA compute mode inside the
exclusive job allocation so child processes can create CUDA contexts.
Report missing devices, libraries, weights and incomplete runs explicitly.
A skipped or blocked check provides no passing evidence.

## Selected test modules

This directory excerpt lists common entry points. Check the [test tree](tests/)
for additional workflows, including checkpoint workers and GPU checks.

```
tests/
├── __init__.py                  # Test package initialization
├── conftest.py                  # Shared pytest fixtures and configuration
├── test_constants.py            # Physical constants verification
├── test_state.py                # State class and extensions
├── test_constraints.py          # Constraint behavior
├── test_context.py              # SimulationContext units
├── test_initializer.py          # Velocity initialization
├── test_simulation.py           # Simulation runner
├── test_ensembles.py            # Ensemble integration
├── test_forces.py               # Force models and routing
├── test_minimize.py             # Minimization architecture
└── test_plugins.py              # Plugin system
```

## Running Tests

During development and PR review, batch related edits and exercise affected
public workflows, including likely configuration errors. Exclude artificial
failures that require corrupting internals or violating an API contract.
For [roadmap](docs/roadmap.md) code PRs, run `python -m pytest tests/ -q` once
on each candidate before formal review, including State sub-PRs and their
aggregate PR. After fixes, rerun affected checks and repeat the full suite
only for broader regression risk. Cite the tested commit when reusing evidence.
Documentation and GitHub template changes alone need content and diff checks.

For other PRs, use the [developer testing matrix](docs/developer_manual.md#testing-matrix) to
select merge tests. Small changes need a public entry-point check and the closest
existing regression. For changes confined to one subsystem, exercise its affected
workflows. Run the full suite on the final merge candidate when shared behavior
changes across subsystems or the affected callers cannot be reliably identified.

### Run the full suite

```bash
python -m pytest tests/ -q
```

### Run specific test file
```bash
python -m pytest tests/test_constants.py -v
```

### Run specific test class
```bash
python -m pytest tests/test_state.py::TestStateInitialization -v
```

### Run specific test
```bash
python -m pytest tests/test_constants.py::TestBoltzmannConstant::test_kb_value -v
```

### Run with coverage
```bash
python -m pytest tests/ --cov=pydyn --cov-report=html
```

## Roadmap acceptance

These are acceptance criteria for the [roadmap](docs/roadmap.md) under
the [architecture specification](docs/architecture.md). They describe
what an implementation must demonstrate. Track actual support and results
by revision. Select costly checks by the affected workflows, including
shared callers, separately from the full-suite requirement above.

### Scientific acceptance

In P05/P06, first characterize repeat variation on the corrected reference
for each model and precision. Before examining candidates, record the
reference revision, backend, model and library fingerprints, hardware,
initial state, timestep, events, run lengths, comparison windows, numerical
tolerances, statistical criteria, memory limits and maximum performance
regression. Quantitative limits await calibration. Do not loosen them to
pass an observed result. Document and independently review changes to
limits. Record missing evidence as open.

1. **Event identity and order.** Match the physical program, clocks, control
   phases, attempts, random event identities, commit counts and rank
   agreement exactly. Check unique ownership and complete global ID
   coverage per layout. Verify each output against its configured cadence
   and compare shared schedules. Check failure boundaries and rejection of
   a backend change. Preserve bitwise guarantees wherever specified.
2. **Substeps and short trajectories.** Compare image-resolved edges, energy,
   force components, full virial, positions, momenta, cell, relevant piston
   and chain variables at the applicable substeps
   with a reference independent of the production IR, planner and kernels
   under test. For restart, compare a continuous run with save, exit and
   fresh-process restore on the original force backend. Check the first
   resumed step, the next scheduled control, random or deposition event as
   applicable, and the end of the predefined short window. Measure added
   deviation against same-route repeat variation.
3. **Long trajectories and production cost.** Check NVE energy drift and
   timestep convergence. For NVT and NPT compare equilibrated distributions
   of temperature and, where applicable, pressure and volume. Report
   equilibration, autocorrelation, effective sample size and uncertainty.
   For NPH, spin or biased dynamics select the relevant conserved quantities
   or observables. Long chaotic trajectories can separate atom by atom.
   Statistical agreement cannot excuse a wrong event or short-window error.

For production defaults, interleave matched runs of **one large system**.
Compare no output, production cadence and frequent observation. Include
output completion and at least two successful checkpoint publications in
the long production timing. Verify fresh-process continuation and rehearse
rollback under the applicable S11 budget. Report complete-step wall time,
simulated time per day, dispersion, per-GPU peak memory, calls by purpose,
bytes copied, host and communication waits, rebuilds and ordinary steps.
For multi-GPU timing use the slowest rank's synchronized elapsed time.
Separate startup, profiling, kernel timings and independent-system
throughput. Small cells and empirical potentials remain useful for fast
correctness checks.

### Nonhydrostatic NPT restart

In P02, co-schedule a paired MD and sampling save, a deposition and a
pressure change. Test both callback orders and a manual save after
`sim.prepare()`. In a new process, configure the requested target and
compare the applied load, reference cell, first resumed step and next
deposition with uninterrupted controls. Loading must consume no model
evaluation or deposition.

For P02, run the following classical `MTTKNPT` cases with MetaD using
both unified NPZ and paired MD checkpoints. Save the production run at
step 4 with deposition every two steps. Start each run in one of three ways.

- Start NPT directly as a control.
- Run Nosé–Hoover NVT and pass `state.copy()` to NPT with a compatible
  thermostat.
- Copy a populated NPT state and call
  `state_copy.remove_extension("mttk_barostat")`
  before starting NPT with a fresh piston.

Exit and restore each in a fresh process using an NPT driver built from
the same atoms without preinstalled extensions. Also restore the direct
NPT file on a fresh driver with a compatible thermostat copied from a
separate NVT run. Match temperature, degrees of freedom and chain settings.
Compare the saved state and step 5 against each workflow's continuous
control. Verify exactly one new deposition at step 6.

P06 establishes the reference for R05 and R06c. Follow the
[directional NPT workflow](docs/user_manual.md#directional-npt) with
independent constant x and y targets (`couple="none"`). After the cell
has deformed, at a completed step change only x, for example with
`sim.context.update_target_stress({"x": 5.0}, unit="GPa")` from 1 GPa.
Keep y at −0.5 GPa. Start both variants from the same boundary.

| Before saving | Expected pressure state at the save boundary |
| --- | --- |
| Save immediately | The previous piston load and reference remain bound. The new target is pending for the next step. |
| Call `sim.prepare()` and then save | Bind the new load to the current cell without advancing the clock. |

For **each variant**, use a real file and a fresh process. Compare with
its own uninterrupted control performing the same target change and
preparation choice. The two files can represent different binding phases.
Check the conditions clock, bound and pending targets, unchanged axes,
reference cell, external work gradient, first piston half-step and
subsequent cell. Verify exactly one binding of the changed load. Repeat with
only an equivalent unit change from 0.3 GPa to 3000 bar. The original
reference cell must survive both paths.

### R04a. Fresh trajectory startup

Exercise [S08](docs/architecture.md#r04a-fresh-trajectory-startup) through
public calls. For each correctable rejection, check unchanged state, clocks,
random streams, attempts and history. Correct the input on the same
driver and compare with a correctly configured first run from the same
inputs and seeds.

| Workflow | Required evidence |
| --- | --- |
| P02, PIMD MTK NPT and NPH | Call `initialize()` with `RingPolymerExtension(P=4)` and an empty initializer list, with and without `trajectory_seed`. Require a diagnostic naming the missing initializer. Append `RingPolymerInitializer()` and compare first-step bead positions, momenta and the next noise draw where applicable. Also start from populated beads without resampling. |
| P02, standalone MC | Omit the temperature separately at `initialize()`, first `step()` and first `run(1)`. Set `target_temp` to 300 K and compare the first sweep, attempts, acceptance decisions, spins and next draw. Verify that `run(0)` neither starts sampling nor advances progress. |
| R04a, NVE with Maxwell initialization | Call `initialize()` with `MaxwellBoltzmannDistribution()` and no context temperature. Reject during preflight before drawing velocities. Set `sim.context.target_temp` to 300 K, retry and compare momenta and the first step. |
| Resource staging | Exercise an allocation failure before scientific initialization. Check that temporary resources can be released safely and the retry matches the control. Uncertain cleanup requires a lock. |
| Partial startup or first attempt | Check a failure to open a `TableLogger` file after velocity initialization and a model error during the first MC trial. Even at zero completed steps or sweeps, preserve the first error and reject reinitialization, preparation, continuation and saving where exposed. Check the same lock for a failing custom initializer with unknown effects. |
| Minimization | Compare a first FIRE iteration via `step()` and `run(1)` from a nonconverged structure. For an initially converged structure verify that `run(1)` reports zero iterations. |
| Recovery | Keep initializers configured. Save to disk, exit and restore in a fresh process. Compare the first resumed update and next random or deposition event with a continuous run. Check for zero startup draws and no repeated step-zero history on restore. |

Use P07c to check scope before startup and restore writes. In P08 compare
explicit `sim.prepare()` and implicit preparation. Count one initialization
and no extra draws, commits or progress from warmup. Repeat the applicable
checks for R06b streams and R06c recovery. In R07b reject a known infeasible
budget before scientific writes or draws.

In M03 exercise two separate failures on two GPUs. First reject one rank
at preflight. Then let all ranks pass preflight but fail an allocation on
one rank during staging while its peer is ready. In both cases verify zero
draws, trajectory writes and step-zero commits on every rank. Check that
all ranks discard staged resources and agree before retry. Compare a safe
retry with a clean start. Lock the trajectory across ranks if cleanup or
the absence of scientific effects is uncertain.

### R06. Self-describing checkpoints

Apply [S08](docs/architecture.md#r06-self-describing-checkpoints) to each
supported R06c workflow. Save to disk, exit and use a fresh process for
each restore. Reconstruct automatically with only the required external
models, explicit bindings and execution settings. Separately restore on
a fresh configured driver. Use the same continuous control for both.

1. Check format and producer versions, scientific configuration, field
   metadata, payload sizes and integrity. Compare cell, periodicity, units
   and atom fields by global ID. Verify one history per owner, named slots
   and aliases, independent storage and exact scientific operation order.
   For classical `MTTKNPT`, restore from the
   [three production starts](#nonhydrostatic-npt-restart) without replaying
   equilibration. For pressure control, exercise pending and applied
   changes separately.
2. Compare the saved boundary, first resumed step, next scheduled event
   and short-window endpoint. Check driver and conditions clocks, counters,
   controls, next draws, history and the first use of each retained force
   packet where applicable. Check for zero startup draws, no repeated updates
   or depositions and no reevaluation of a restored packet. Compare energy,
   force, virial and ensemble observables against independent references
   under [scientific acceptance](#scientific-acceptance).
   Join output segments and check global cadence, intact old files and
   no missing or repeated rows.
3. Try a missing external model, different model contents at the same path,
   a different force backend, incompatible chain length, changed fixed
   weight and an omitted required callback binding where applicable. Reject
   before mutation and identify the mismatch. Accept matching model
   contents at a new path. Use an incomplete file transfer to check
   integrity rejection. Exercise the [S10 publication failures](docs/architecture.md#s10-evidence-and-release-decisions)
   and resume the previous generation. Keep same-layout restart separate
   from qualified execution changes and S09 redistribution.

### Checks by task

Apply the following cases when their contracts change. Record which public
operation is exercised, its expected outcome, observations and limitations.

| Tasks | Workflow and required checks |
| --- | --- |
| R05, R06c | Attach a stateless momentum control every 100 steps. Save at 80 and compare step 81, step 100 and the following force. Verify stable identity, rule version, parameters, phase, relative order and cadence independently of private history. Check repeated registrations of a shared owner and one history save and restore per owner. Missing registration, interval 200 or reordered dependent operations must fail before restore writes. Allow a changed read-only log. Allow ordinary runs with opaque callbacks. If their effects or required identities are unknown, reject full checkpointing before writing a candidate. |
| P02, R02, R04, P15 | Co-schedule deposition, observation and save. Give updaters and history hooks the candidate step `k + 1`, time `t + dt` and resolved conditions with their own clock. Public progress stays at `k`, `t` until all commits succeed. Verify a single deposition before observation and a single publication after required output. Commit failure suppresses observation and save. Output failure preserves completed progress. Both lock the trajectory and require fresh recovery from the last trusted file. Cover bundled sampling through cutover. Extra NVT logging or a rejected MC trial must leave committed model history unchanged. The rejected attempt still consumes its draws and attempt number. |
| R02, R03, R05, M03, M04, M06 | Verify `sim.get_forces()` returns an independent weighted total on the sole or declared default route. Check explicit `route`, unscaled named `component`, ambiguity rejection and valid pre-deposition packet reuse without reevaluation or deposition. At startup match model identity, numerical settings, timestep and event order across ranks. All ranks join reads that may trigger evaluation in the same order. Move one boundary atom between runs without rebuilding. First use a validated communication reference, then repeat with each real model. Compare owned forces by global ID and global pressure with one GPU for NEP and HotPP separately. A single writer consumes delivered snapshots only. |
| P07a1–P07a5, R06a | Check `state.local.n_owned` for atom storage, `state.n_global` for global normalization and distinct model input counts. Use the core field description for ownership, axes, aliases and cache dependencies. Check one backing store during migration, independent copies with shared slots preserved, binding, invalidation and same-layout restart. Verify the aggregate without forwarding aliases or communication setup. |
| P05, R01, R02, R03 | Run the same single-GPU large-cell NVE Verlet sequence with real NEP and a real HotPP backend. Compare each to its own corrected baseline and independent numerical reference. Include normal output, a save and fresh-process restart on the verified route, model calls, copies, waits and complete steps. Freeze the shared boundary only after both pass without rewriting the integrator. This early check leaves formal model qualification to P10 and P12–P14. Check `2n` force uses and `n + 1` evaluations only under the [S10 cold-start assumptions](docs/architecture.md#s10-evidence-and-release-decisions). |
| P07a, P08, M01, M02 | Retain the State handle and reacquire arrays and slices at callback entry, after direct steps, first and segmented runs, prepare, clearing, restoration and rebinding. Compare automatic and explicit preparation, supported public edits and independent snapshots. Check unequal owned counts and relocate atoms by ID after equal-size migration. |
| R07b–R07e | For `auto`, `performance` and `memory`, screen known infeasibility before initialization draws, step-zero history or restore writes. Confirm at binding. Under the same per-GPU budget, track cold start, warmup, capture, ordinary steps, rebuild, save, fresh same-backend and same-layout restart through the first resumed step, clearing, replanning and exit. Count simultaneous allocations per phase, including old and new buffers. Report costs outside the estimate. Verify actual transitions separately from execution policy. Lock after partial failures. Record a safe stop separately from a successful fallback. |
| P18 | Record a decision for each affected combination of model, force backend, precision, ensemble, hardware, topology, execution path, storage plan and enabled optimizations. Verify the actual selected path and each supported restart transition. Preserve the validated reference when a dependent path fails. Follow the [five-stage workflow](CONTRIBUTING.md#coordinate-across-sessions). |
| P05, P06, R05, R06c, P18 | Apply all relevant levels of [scientific acceptance](#scientific-acceptance). Include [both pressure binding phases](#nonhydrostatic-npt-restart) for affected NPT paths. |

## Test Modules

### test_constants.py
Verifies physical constants against CODATA 2018 values and checks unit conversion factors:
- Boltzmann constant (k_B = 8.617333262145e-5 eV/K)
- Planck constants (h, ℏ)
- Energy conversion factors (mv2_to_e, e_to_mv2)
- Pressure-volume conversion (e_to_pV, pV_to_e)
- Magnetic constants (Bohr magneton, gyromagnetic ratio)
- Atomic mass unit
- Mathematical constant (π)
- Roundtrip conversion consistency

### test_state.py
Tests State class functionality:
- State creation and initialization
- Kinetic energy calculations (correct formula, mass-dependence)
- Volume computation (determinant of box matrix)
- Extension registry (register, get, has, remove)
- State copying (independence of arrays)
- Configuration comparison
- Kinetic virial tensor

### test_constraints.py
Verifies constraint behavior:
- RemoveCOMMomentum removes 3 degrees of freedom
- Total momentum is zeroed correctly
- Works with non-uniform masses
- Multiple applications are idempotent
- Center-of-mass velocity calculation

### test_context.py
Verifies simulation context unit handling:
- Target pressure is stored internally in eV/Angstrom^3
- Boundary pressure inputs can be supplied in GPa
- Internal pressure unit aliases are accepted
- Unknown pressure units are rejected

### test_initializer.py
Tests velocity initialization with Maxwell-Boltzmann distribution:
- Distribution statistics (mean ≈ 0, correct variance)
- Temperature dependence (higher T → larger momenta)
- Mass dependence (σ_p ∝ √m)
- Context temperature fallback
- Kinetic energy matches equipartition theorem

### test_simulation.py
Verifies Simulation runner behavior:
- Initialization (calls initializers, observers)
- Ensemble state extension validation during initialization
- Force property validation during initialization
- Stepping (increments counters, calls observers)
- Running for multiple steps
- Finalization (calls observer finalizers)
- Complete simulation workflow
- Idempotent initialization

### test_ensembles.py
Tests ensemble integration:
- Operator metadata (`required_properties`, `required_extensions`, `modifies`)
- Velocity Verlet operator structure and ordering
- Ensemble stepping (position + momentum updates)
- NVT/NPT extension registration and conserved quantities
- Constraint application during stepping
- PositionOp (r' = r + dt*v)
- MomentumOp (p' = p + dt*F)
- Conserved energy and pressure methods

### test_forces.py
Tests force model interface, property routing, and caching:
- Canonical force property names
- Property/result protocol consistency
- Force model initialization
- ForceModel property resolution and compute setup helpers
- Compute execution and result filling
- Result caching (avoid redundant computations)
- Result retrieval with error handling
- Implemented properties tracking
- ForceRegistry property routing
- ForceEvaluator provider validation
- ForceEvaluator result completeness validation
- Abstract method enforcement

### test_minimize.py
Tests minimization architecture:
- Composite DOF state consistency
- Driver convergence uses updated-position forces
- Force property validation for minimization adapters
- FIRE optimizer is independent of force models

### test_plugins.py
Tests plugin registration and retrieval:
- Force and ensemble plugin registration
- Duplicate detection
- Plugin listing and metadata
- Plugin retrieval by name
- Plugin validation
- Registry management

## Force Property And Result Protocol

Force properties are defined in `pydyn.forces.properties`. Every requested
property must use the canonical constant, and every `ForceModel.compute()` call
must write a result with the same key for each explicitly requested property.

| Constant | Request key | Required result key | Meaning | Typical providers |
| --- | --- | --- | --- | --- |
| `FORCES` | `"forces"` | `"forces"` | Cartesian atomic forces in eV/Angstrom | EMT, HOTPP |
| `VIRIAL` | `"virial"` | `"virial"` | Virial tensor in eV | EMT, HOTPP |
| `POTENTIAL_ENERGY` | `"potential_energy"` | `"potential_energy"` | Atomic potential energy in eV | EMT, HOTPP |
| `SPIN_TORQUES` | `"spin_torques"` | `"spin_torques"` | Effective spin field/torque term | HOTPP spin, Heisenberg |
| `MAGNETIC_ENERGY` | `"magnetic_energy"` | `"magnetic_energy"` | Magnetic model energy in eV | Heisenberg |

Protocol rules enforced by tests:
- Force model implementations should use `ForceModel.begin_compute()` to resolve
  `properties=None` and apply cache checks consistently.
- `ForceRegistry.validate_properties()` checks that requested properties can be routed.
- `ForceEvaluator.compute(..., properties=[...])` validates provider capability before compute.
- After each provider compute, `ForceEvaluator` checks that all requested result keys exist.
- `Simulation.initialize()` validates force properties from `Ensemble.required_properties`.
- `Minimization` validates force properties from `DOFAdapter.required_properties`.
- `POTENTIAL_ENERGY` replaces the old ambiguous `"energy"` property name.
- Heisenberg is a magnetic test provider and declares `MAGNETIC_ENERGY`, not `POTENTIAL_ENERGY`.

The protocol is covered in:
- `tests/test_forces.py::TestForceProperties`
- `tests/test_forces.py::TestForceEvaluator`
- `tests/test_simulation.py::TestSimulationInitialize::test_initialize_reports_missing_force_property`
- `tests/test_minimize.py::test_minimization_rejects_missing_force_property`

## Fixtures (conftest.py)

The following pytest fixtures are provided:

- **`mock_state`**: Simple state with 3 atoms, 10×10×10 Å box
- **`mock_context`**: SimulationContext with target_temp=300K
- **`mock_state_with_momentum`**: State with non-zero momentum for KE tests

## Bilingual Documentation

Use bilingual docstrings (English/Chinese) to cover three points.

- What is being tested
- Why it matters (correctness verification)
- Expected behavior

## Directional NPT Matrix

`tests/test_npt_emt.py` runs short deterministic ASE EMT trajectories against
the CuPy NPT implementation:

| Mode | Active components | Pressure DOF | Expected trend |
| --- | --- | ---: | --- |
| `iso` | `x,y,z`, `couple=xyz` | 1 | Positive pressure reduces volume isotropically |
| x-only | `x` | 1 | x changes while y and z remain bitwise fixed |
| slab | `x,y`, `couple=xy` | 1 | x/y scale together and the z vacuum remains fixed |
| planar anisotropic | `x,y`, no coupling | 2 | Different targets produce different x/y strains |
| shear | `xy` | 1 | Cell shape changes without changing volume or z vacuum |
| ramp | scheduled `x,y`, `couple=xy` | 1 | Split and uninterrupted `run()` calls produce the same trajectory |

Run only this physical trend matrix with:

```bash
python -m pytest tests/test_npt_emt.py -q
```

The EMT reference run uses four Cu atoms and 200 steps per case. Representative
results were:

- 20 GPa hydrostatic: volume `50.653 -> 41.720 A^3`.
- 20 GPa x-only: `Lx 3.700 -> 3.033 A`; y and z unchanged.
- 5 GPa coupled slab: `Lx=Ly 3.700 -> 3.296 A`; `Lz=11.100 A` unchanged.
- x=20 GPa, y=-5 GPa: `Lx 3.700 -> 2.606 A`,
  `Ly 3.700 -> 4.550 A`.
- xy=5 GPa shear: `xy 0.000 -> -0.429 A`; volume unchanged to numerical
  precision.

Slab pressure is still a three-dimensional stress normalized by the full cell
volume, including its fixed vacuum layer. Convert a physical two-dimensional
surface stress using the chosen fixed vacuum thickness.

## Test Coverage

Key areas covered:

✅ **Constants**: CODATA values, conversion factors, mathematical constants
✅ **State Management**: Array operations, extensions, energy calculations
✅ **Physics**: Constraints (COM removal), kinetic energy, volume
✅ **Integration**: Velocity Verlet, ensemble operators, stepping
✅ **Forces**: Model interface, canonical properties, routing, caching, result handling
✅ **Initialization**: Maxwell-Boltzmann distribution, temperature coupling
✅ **Simulation**: Full workflow from initialization to finalization
✅ **Plugins**: Registration, retrieval, validation
✅ **Error Handling**: Missing properties, invalid inputs, abstract methods

## Test Results

Record the exact revision, imported package and binaries, environment,
commands, results, skipped cases and unresolved failures in the PR. Keep
machine-specific logs outside the repository.

## Development Notes

- Tests use standard pytest conventions
- Each test file focuses on a single module
- Test classes group related tests
- Clear, descriptive test names
- Comprehensive docstrings with rationale
- Mock objects for isolation (MockForceModel, MockObserver)
- Use the [test environment](#test-environment) for the affected path.
