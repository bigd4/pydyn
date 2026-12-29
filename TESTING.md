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

Allow up to 3600 seconds for the isolated sampling subprocess, including
native spin checks. Run imported pyGAS tests separately with real Torch
(`python -m pytest pydyn/bias/upstream_tests -q`). Isolate
[spin-field tests](tests/gpu_checks/spin_fields) from the shared fixtures too.
For HotPP compare the same weights with independent ASE neighbors and FP64
energy, force and virial references. Keep Flash checks opt-in and separate
from fast and TorchScript. Include numerical options in restart identity.
Graph counts and runtime capacity stay transient.

### Verify an installed wheel

Use a clean Git revision, an active virtual environment with the
[build and runtime dependencies](docs/user_manual.md#native-build-options)
and a new directory outside the checkout. For a local Linux CUDA build,
put the CUDA toolkit's `cuobjdump` on `PATH` for both audit commands.
Pass numeric compute capabilities to `--arch`, for example `89` for
sm_89 or `'86;89'` for two targets. GPU indices such as `0` are invalid.
The device test uses a Si diamond NEP potential and the matching
[external bridge](docs/developer_manual.md#native-nep-backend) with its
JSON manifest. Set `SI_MODEL` and `NEP_LIBRARY` to their absolute paths.

```bash
repo="$PWD"
out=$(mktemp -d)
profile=device
python tools/native_wheel.py build "$out/$profile" --profile "$profile" --arch 89
python -m pip install --force-reinstall --no-deps "$out/$profile"/*.whl
cd "$out"
python -I -m pip check
python -I "$repo/tools/native_wheel.py" verify "$out/$profile"
python -I "$repo/tests/gpu_checks/native_wheel.py" "$profile" \
  --model "$SI_MODEL" --library "$NEP_LIBRARY"
```

Repeat from the repository root for `neighbor` and `npt`. For these two
profiles the last command also works without either NEP argument.
Check the periodic neighbor edges and compare two Cu EMT NPT steps with
checked execution. With the Si inputs also compare two Verlet steps and
require `fallback`, `hybrid` and `resident` respectively for `neighbor`,
`npt` and `device`. These short checks establish execution and agreement
for the fixture only.

The audit builds from a clean Git snapshot in the active environment.
It checks each wheel extension with `cuobjdump --list-elf` before publishing.
The cubin targets must exactly match the request. Any PTX targets listed by
`cuobjdump --list-ptx` must be within that set. The verifier repeats these
checks on the loaded libraries and compares the exact revision, wheel,
installed files, extension hashes and package root. An editable install
fails this check. Keep `build.json`, the wheel and verification output
together outside Git.

If the target check fails, inspect `CUDAFLAGS` and inherited nvcc options.
For example, with a toolkit supporting both targets, an NPT audit for
`--arch 89` with `CUDAFLAGS='-gencode=arch=compute_86,code=sm_86'` must
reject the extra sm_86 cubin. Clear the conflicting flag and repeat with
`--arch 89` and `--arch '86;89'` in separate directories. Compare each
library's listing with `cuda_images` in the receipt. Compiling for a
target does not demonstrate execution on that hardware.

Rebuild and reinstall after changes. For source-tree pytest, first build
the requested extensions in place in the checkout being tested. Exercise
absent and broken installations and the offline checks with
`python -m pytest tests/test_native_install.py tests/test_native_wheel.py -q`.

### Comparing revisions

- Record the imported package root, source revision and native library hashes.
  Build in a fresh directory or force recompilation when older file timestamps
  could hide source changes. Share an untracked binary between checkouts only
  after verifying matching sources.
- Use plain reference callables that release arguments. Recording mocks may
  retain device arrays. Between independent large trajectory cases collect
  finished Python cycles and release unused CuPy and Torch allocator caches
  outside timing windows. Keep fixture sizes and tolerances intact.
- Follow the [GPU schedule](CONTRIBUTING.md#schedule-gpu-validation).
  Measure combined changes directly. Report whole-step, component and
  independent-system measurements separately. A median shift within
  between-run variation does not establish a speedup.

For [thermodynamic integration](tests/gpu_checks/ti_windows.py), keep real
HotPP weights external. Record raw component energies, path direction and
input/model fingerprints. Check each window's Hamiltonian and cadence before
integration. Require two or more retained samples and two or more nonempty
blocks per window, with finite means and standard errors. Reject invalid
statistics before reporting free energy. Distinct seeds and two quadratures
do not establish equilibration, independence or convergence.

### Pinned HotPP Flash inputs

Run these optional single-system checks from a Git checkout outside the
mocked pytest process. Use a separate CUDA environment with compatible
CuPy, PyTorch 2.11.0+cu128 and Triton 3.6.0. Follow the
[upstream installation instructions](https://github.com/tensor4627/HotPP/blob/6533fdb20cc7699089812534ac921fc218e9d7f2/docs/FLASH_QUICKSTART_CN.md)
for this exact revision. In an existing environment, set `HOTPP_SRC` to
a new directory outside the checkout, then select the revision as follows.

```bash
git clone https://github.com/tensor4627/HotPP.git "$HOTPP_SRC"
git -C "$HOTPP_SRC" checkout --detach 6533fdb20cc7699089812534ac921fc218e9d7f2
export PYTHONPATH="$PWD:$HOTPP_SRC${PYTHONPATH:+:$PYTHONPATH}"
```

Set `HOTPP_MODEL` to a **trusted** eager H–He model and `HOTPP_REFERENCE`
to its matching ASE TorchScript export with absolute atomic numbers.
The eager loader can execute Python code. Never use an untrusted file.
Keep both files and all run artifacts outside version control. These are
external inputs. A missing model leaves the corresponding check open.

[The calibration adapter](tools/_hotpp_flash.py) checks a SHA-256 digest
of the installed Python source tree against the pinned revision. It matches
the weights, buffers, dtypes and cutoff before running. Require explicit
`backend="flash"`, actual fused layers and a captured graph. A plain
`PreparedInference` call defaults to fast. Keep FP32 matmul precision at
`highest`, FP64 MD state and FP64 total energy accumulation. Compare
`--radial-table off` (original radial network) and `inline` (interpolation)
independently. Both disable compensated projections. An independent ASE
periodic image list and [CPU FP64 derivatives](tools/_hotpp_reference.py)
check energy, forces and the full virial at identical coordinates.
The ceilings are 1e-4 eV/atom, 1e-3 eV/Å and 1e-3 eV/atom respectively.

Generate the fixed-density He-864 fcc control with the original P05
momentum draw. Preserve the extxyz round trip. Keep the other starting
geometries as separate cases.

```python
from pathlib import Path
import numpy as np
from ase.build import bulk
from ase.io import write
from ase.units import kB

root = Path("benchmarks/flash")
root.mkdir(parents=True, exist_ok=True)
a = (4 * 12.136443054798**3 / 476)**(1 / 3)
atoms = bulk("He", "fcc", a=a, cubic=True) * (6, 6, 6)
p = np.random.default_rng(20261217).normal(size=(len(atoms), 3))
p *= np.sqrt(kB * 300 * atoms.get_masses()[:, None])
atoms.set_momenta(p - p.mean(axis=0))
write(root / "He-864.xyz", atoms, format="extxyz")
```

Name each result by the recorded model, reference, input hashes and
radial mode. Save and restore in separate processes using the same
route. Collecting graphs and comparing with the same weights does not
establish the physical accuracy of the learned potential or qualify a
production default. Keep other HotPP backends and Si results separate.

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
For every PR, including [roadmap](docs/roadmap.md) work,
[choose tests by risk](CONTRIBUTING.md#choose-tests-by-risk). That policy
covers when to run the full suite, how to verify a planned integration
and when to reuse results. The [developer testing matrix](docs/developer_manual.md#testing-matrix)
gives examples.

Use the [review scope and stopping rule](CONTRIBUTING.md#review-scope-and-stopping-rule)
before adding review tests. Tie each check to a current acceptance criterion,
an affected workflow or concrete evidence of a regression. Report any missing
required check separately from tests scheduled for later roadmap tasks.
After a fix, extend coverage only where the change or new evidence warrants it.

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
shared callers, independently of the pytest scope above.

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

### P05. Single-system NVE calibration

Use the corrected `c81e082` physics from P01–P04. This protocol calibrates
independent routes for [S10](docs/architecture.md#s10-evidence-and-release-decisions).
Keep the model, library, device, software flags and full initial state
fingerprints with each result. Recalibrate on a different route, precision
or workload. In particular, a result for HotPP TorchScript does not qualify
other HotPP backends.

Generate the fully periodic diamond cells with ASE. The extxyz round trip
is part of the input definition. The example draws momenta once in ASE
units at 300 K, removes their mean and leaves the sampled temperature
unscaled. Use ASE 3.25.0 and NumPy 2.2.6 to reproduce the original inputs.

```python
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.io import write
from ase.units import kB

root = Path("benchmarks/p05")
root.mkdir(parents=True, exist_ok=True)
for symbol, lattice, repeat in [("Si", 5.43, 8), ("C", 3.567, 6)]:
    atoms = bulk(symbol, "diamond", a=lattice, cubic=True) * ((repeat,) * 3)
    rng = np.random.default_rng(20261217)
    p = rng.normal(size=(len(atoms), 3)) * np.sqrt(kB * 300 * atoms.get_masses()[:, None])
    atoms.set_momenta(p - p.mean(axis=0))
    write(root / f"{symbol}-{len(atoms)}.xyz", atoms, format="extxyz")
```

From the checkout, use the GPUMD `Si_2022_NEP3_3body.txt` potential via
`SI_NEP`, the matching PyDyn native library via `PYDYN_NEP_LIBRARY` and
the bundled carbon TorchScript model. The independent checks also require
PyNEP for Si and a CPU capable of evaluating HotPP in FP64 for carbon.
Use fresh output directories. Run the two models separately on the same
reserved GPU. Add `--nsys` to the timing command for a separate CUDA trace.

```bash
root=benchmarks/p05
run_p05_timing() {
    local label=$1
    shift
    python -m tools.benchmark_nve "$@" --dt 0.0005 --skin 0.3 \
        --warmup 20 --steps 200 --repeats 5 --observe-every 10 --save-every 100 \
        --output "$root/$label-time"
}
run_p05_case() {
    local label=$1
    shift
    python -m tools.validate_large_cell "$@" --dt 0.0005 --skin 0.3 \
        --limits "tools/nve_limits/$label.json" --output "$root/$label-check" || return 1
    run_p05_timing "$label" "$@"
}
run_p05_case nep-si --potential nep --model "$SI_NEP" --structure "$root/Si-4096.xyz"
run_p05_case hotpp-carbon --potential torchscript --model examples/assets/hotpp-carbon/model.pt \
    --structure "$root/C-1728.xyz"
```

A failed numerical check stops that case before timing. Keep the report
and investigate the failed observable. To collect diagnostic costs for a
failed case, invoke `run_p05_timing` separately with the same arguments.
Exclude those timings from speedup, regression and release decisions.

For HotPP artifacts exposing one scalar `site_energy_p` per atom, inspect
the CPU FP32 and FP64 total energies and the reduction of each set of
site energies. This optional check writes `diagnostic-reduction-0.json`
separately. Keep the measured GPU energy, limits and validation outcome
unchanged. A CPU reduction match at one geometry does not establish
the reduction order on the GPU at other geometries.

```bash
python -m tools.diagnose_hotpp_reduction --output "$root/hotpp-carbon-check" \
    --model examples/assets/hotpp-carbon/model.pt --step 0
```

- **Numerics.** Repeat the unmodified route first. Require the same clocks,
  operations, image multiplicities at matched geometries and observation
  cadence. Compare the file boundary at 8, resumed step 9, observation 10
  and endpoint 20 to continuous execution, with independent CPU kick and
  drift checks at startup and on resumption. The [Si](tools/nve_limits/nep-si.json)
  and [carbon](tools/nve_limits/hotpp-carbon.json) profiles use the
  [NEP](tools/validate_nep_backend.py) and [HotPP](tests/gpu_checks/hotpp_consistency.py)
  energy, force and full virial ceilings in eV/atom, eV/Å and eV/atom.
  The independent half-kick momentum bound is the component force limit
  times half the step in ps divided by `1.0364269e-4` in PyDyn units.
  Use twice that for the full kick. Compare positions in Å and same-route
  velocities in Å/ps. Require an unchanged cell.
- **NVE stability.** Fit energy per atom over 0.5 ps at 0.5 and 0.25 fs,
  sampled every 5 fs. Flag absolute slopes above 0.001 eV/atom/ps or
  departures above 0.001 eV/atom. At 10 fs use the RMS differences for
  those two steps and a further halving to 0.125 fs to check second-order
  convergence of positions and momenta. Flag missing orders or values
  outside [1.5, 2.5]. Resolve roundoff or physical discrepancies before
  relying on a failed comparison. These short windows do not qualify
  long production trajectories.
- **Cost.** Interleave five measurements per route and cadence. Count all
  timed steps from 21 through 220, including output and NPZ publications
  at 100 and 200 in both logging modes. Compare with an output-free
  control. Exclude diagnostic and tracing passes from wall time. For a
  future candidate on the reference 12 GiB GPU, the provisional limits per
  workload are a 5% increase in median full-step time, 10% increase in
  peak device footprint and 10 GiB absolute device use. Use a two-sided
  95% interval on the median paired candidate/reference ratio. Require
  its upper endpoint within budget. Missing peak coverage, intrusive
  co-tenants or insufficient pairs leave that decision open. Collect
  more pairs for a decision. Review changes to these limits separately.

#### Additional NVE runs with Flash

Use the [pinned HotPP inputs](#pinned-hotpp-flash-inputs). Run in a fresh
directory per mode. The two measurements use the same He-864 physical
windows and [limits](tools/nve_limits/hotpp-he.json) as the frozen
TorchScript control. To replay that control, use `--potential torchscript`
and `--model "$HOTPP_REFERENCE"` without either Flash-specific option.
Keep Si-4096 and all earlier TorchScript outcomes, including C-1728 and
the rapidly relaxing He-952, in their original reports.

```bash
run_flash_nve() {
    local table=$1 root=benchmarks/flash
    local args=(--potential flash --model "$HOTPP_MODEL" --reference-model "$HOTPP_REFERENCE"
                --structure "$root/He-864.xyz" --radial-table "$table" --dt 0.00005 --skin 0.3)
    python -m tools.validate_large_cell "${args[@]}" --steps 100 --save-at 8 \
        --observe-every 5 --drift-steps 1000 --drift-every 10 \
        --limits tools/nve_limits/hotpp-he.json --output "$root/nve-$table" || return 1
    python -m tools.benchmark_nve "${args[@]}" --warmup 20 --steps 200 --repeats 5 \
        --observe-every 10 --save-every 100 --output "$root/time-$table" --nsys
}
run_flash_nve off
run_flash_nve inline
```

Use Bash and Nsight Systems. Omit `--nsys` if unavailable and report
missing transfer and wait evidence. Inspect each `report.json` before
interpreting `summary.json`. Save after step 8, resume in a fresh process,
check steps 9, 10 and 100. At 0.05 and 0.025 fs sample the same 50 fs every
0.5 fs. Keep the slope and peak ceilings above. Include 0.0125 fs for the
order estimate at 5 fs. Compare the repeat to its uninterrupted control.
Check the control and resumed states against independent CPU derivatives.
Apply the same event and cost rules as above. Report captures and capacity
per leg. Exclude both recaptures and physical neighbor rebuilds from
ordinary steps. Count coincident events in both diagnostic groups and
their elapsed time only once in total cost. Keep cold compilation, motion
during warmup and any preexisting compiler cache distinct from the
measured step window.

### P02. Driver NPZ checkpoints

Use the [driver NPZ](docs/architecture.md#p02-driver-npz-checkpoints)
for enhanced sampling. Test manual `sim.save_checkpoint(path)` and
periodic `sim.checkpoint_every(interval, path)`. After process exit,
rebuild the matching driver and call `sim.restore_checkpoint(path)`
before initialization. Compare to uninterrupted execution on the same
force backend. Check the saved history and the pre-deposition force packet
needed at the next kick. Loading consumes no model evaluation or deposition.
Migrate the supported sampling workflows to NPZ. The retired paired
format requires no compatibility checks. Keep tests for atomic frames
and component companions.

When the change affects result access after restart, restore the same file
into two fresh drivers after process exit. Read an affected quantity before
advancing one driver and advance the other directly. Check the first read
and both continuations against the uninterrupted run, including history
and event counts. Reject genuine configuration mismatches before applying
saved state.

**Pressure control and output.** Schedule an NPZ save at step 4 with
MetaD deposition and a stateful pressure update. Publish after all required
output and deferred checks. Start at 1.0 GPa and increase by 0.5 GPa every
two steps. Recreate the controller and configure the requested target.
At step 4 verify controller index 2, applied 1.5 GPa and requested 2.0 GPa.
Verify application of 2.0 at step 5, a request for 2.5 and a third hill at
step 6, then application of 2.5 at step 7. Separately save after the current
`sim.prepare()` binds 2.0 GPa at step 4. Compare the conditions clock and
reference cell to each case's own control. Register built-in table logs
before and after restore. Read the new segments and verify one row per
due global step with the previous segment unchanged.

**Physical history and bias identity.** Combine a first-frame restraint
with a physical potential and MetaD in NVE. Compare the restored reference
coordinates, next momenta and next deposited CV against the control. Saving
and loading must retain the declared physical history. With MetaD and
WTMetaD, restore both histories in the original hook order. Swap only the
hooks, keeping force routes and weights fixed. Require rejection before
changing progress, arrays, extensions or bias histories.

**Thermostat and piston.** Run the following classical `MTTKNPT` cases
with MetaD. Save the production run at step 4 with deposition every two
steps. Start each run in one of three ways.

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
When one built-in thermostat is registered under two names, register those
names in reverse order on restore. Verify that both refer to the same
object. Omitting one name must fail before applying saved state.

**PIMD identity.** Save four beads with ring reference `T_ref` of 375 K.
Rebuild with an explicit 300 K ring and a 375 K initializer. Reject the
conflict before changing coordinates, bead state, clocks or extensions.
Check matching and unspecified ring references against the saved run.
Skip initialization and preserve the saved reference even if the current
bath has changed.

### Nonhydrostatic NPT restart

**P06 pressure reference.** Follow the
[directional NPT workflow](docs/user_manual.md#directional-npt) with
independent constant x and y targets (`couple="none"`). After the cell
has deformed, at a completed step change only x, for example with
`sim.context.update_target_stress({"x": 5.0}, unit="GPa")` from 1 GPa.
Keep y at −0.5 GPa. Record the two current reference states on disk.
Saving immediately leaves the new target pending. In the existing API
`sim.prepare()` can bind the new load to the current cell before saving.
For each, exit and restore in a fresh process against its own continuous
control. Check the clocks, unchanged y target, load, reference cell,
external-work gradient, first piston half-step, subsequent cell and
one binding per effective change. An equivalent change from 0.3 GPa to
3000 bar preserves the reference. Keep both controls when replacing the
implicit binding.

**R05 and R06c target.** Use the same deformed boundary. In R05 check
the following live states. In R06c save each to disk and resume in a new
process without requiring the caller to recreate the request.

| Action after requesting the change | Expected result |
| --- | --- |
| Save immediately | The previous load and reference remain bound. Apply the pending target at next propagation. |
| Prepare, clear or recapture before saving | Same state, clocks and pending request as immediate save. Repeating preparation changes no scientific value. |
| Explicitly apply the pending load before saving | Bind once against the current cell. Repeating application without another request has no effect. Leave trajectory progress unchanged. |

In R06c save a second time at the same step in a new process and resume
again. For every case keep the request in one run, then in another run
change back to the old pressure before propagation.
Withdrawal before binding retains the original reference. Reversal after
binding starts another load stage. Check boundary revisions, conditions
and binding clocks, untouched axes, applied and requested targets,
reference cell, actual external-work gradient against an independent
calculation, first piston half-step and subsequent cell. Count one binding
per effective change. Check that no old graph applies a stale load.
Compare each case with a continuous control performing the same scientific
actions. An equivalent edit from 0.3 GPa to 3000 bar preserves the
original reference throughout.

**P02 and R06c established masses.** In classical NPH, create the piston
at 300 K, cool the piston bath to zero, then hold at zero or reheat.
Exercise a periodic save and a copied-state production start. For PIMD
NPT and NPH, start with four populated beads, no initializer and no
explicit ring reference. Change the bath from 300 to 600 K. Include
constant-temperature and explicit-reference controls. Save, exit,
resume, advance and save again. Verify the original `W` and `R`, chains,
reference data and first updates against continuous controls. Require a
positive reference for new masses. In R06c verify the binding inputs for
each mass separately, including an absent ring reference.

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
| Recovery | Keep initializers configured where supported. Save to disk, exit and resume in a fresh process. Compare the first resumed update and next random or deposition event with a continuous run. Check for zero startup draws and no repeated step-zero history on resume. |

Use P07c to check scope before startup and restore writes. Separate the
initialization triggered by transitional first entry from resource work.
Verify `start` initializes once. In P08 compare explicit `sim.prepare()`
and implicit planning, clearing, warmup and recapture. On initialized and
resumed drivers verify that resource work preserves scientific fields,
clocks, draws, attempts and history. Include pending targets and pressure
bindings on pressure paths once the corresponding R05 work is in place.
Repeat applicable checks for R06b streams and R06c recovery. In R07b
reject a known infeasible budget before scientific writes or draws.

In M03 exercise two separate failures on two GPUs. First reject one rank
at preflight. Then let all ranks pass preflight but fail an allocation on
one rank during staging while its peer is ready. In both cases verify zero
draws, trajectory writes and step-zero commits on every rank. Check that
all ranks discard staged resources and agree before retry. Compare a safe
retry with a clean start. Lock the trajectory across ranks if cleanup or
the absence of scientific effects is uncertain.

### R06. Self-describing checkpoints

Use [S08](docs/architecture.md#r06-self-describing-checkpoints) for the
target interface. Check deterministic NVE first after R06a and R04.
Compare four paths on real storage with the same inputs and subsequent
external commands. Run continuously, save and continue in process, save
and exit then `resume` in a new process, and repeat the save and restart.
For example, compare 8 + 12 steps with 20 continuous steps, then cut the
last 12 steps again. Verify that saving changes no scientific state or
event and does not evaluate a live model. Preserve MD step, MC sweep and
attempt, and optimizer iteration semantics independently.

#### Reconstruction and evidence

1. Inspect dependencies, budgets and frame data without model or GPU
   imports. Supply only verified bindings and execution settings to
   `resume`. Require a new private driver. Repeat with matching `expect`,
   trajectory ID and generation. Confirm both reconstruct the archived
   program. Repeat the [three NPT production starts](#p02-driver-npz-checkpoints)
   with R06 checkpoints and resume without replaying equilibration.
   Use `fork` to test explicit transfers
   of compatible piston, chain and reference state versus a new piston.
   Check the new trajectory ID, parent and unchanged original.
2. Verify schema and producer versions, units, physical cell, periodicity,
   ordered atom IDs per axis, named slots, aliases and independent storage.
   Compare each required field and operation to an independent list,
   physical formula, event table or continuous reference. Exercise delayed
   reads beyond the first step. Demonstrate equivalent reconstruction or
   complete overwrite before any read for omitted persistent values.
3. Compare the saved boundary, first resumed update, next scheduled event
   and short-window endpoint. Check driver and conditions clocks, counters,
   controls, next draws, histories and first consumption of retained force
   packets. Distinguish loading, preparation, first kick and first commit
   in the model call counts. No startup draws, repeated updates, deposits
   or reevaluation of retained packets. Apply [scientific acceptance](#scientific-acceptance)
   to energy, force, virial and ensemble observables.
4. Try a missing model, changed weights at the same path, a different force
   backend, incompatible chain length, changed fixed weight, missing
   callback implementation or binding, and a wrong replica or generation
   of the same program. Reject mismatches before applying state. Name the
   offending field or operation. Accept identical model content at a new
   path. Reject an attempt to reuse a live mutable plugin. After failed
   reconstruction, verify the caller's objects, streams and outputs remain
   untouched. Qualify execution changes separately from S09 redistribution.

#### Scientific controls and stopping

- Repeat the [stateful pressure updates](#p02-driver-npz-checkpoints) with
  R06 checkpoints. Apply the R05 binding rules, the
  [directional pressure cases](#nonhydrostatic-npt-restart) and the S10
  weight example. Read at 0.2, change to 0.6 and read again before saving.
  With `expect` specifying initial 0.2, resume at 0.6 and check the next
  control. Verify a pending external command and a previously consumed
  command at the same step. Check waiting for missing input and consumption
  exactly once, including after a second restart.
- For P02 and R06c use two embedded MC updaters with different cadences.
  Compare separate samplers and streams, a shared sampler, and only a
  shared attempt stream. Check draws, attempts and acceptance decisions
  against each matching control. Reject accidental sharing or splitting
  before applying state. R06c reconstructs these relationships and saves
  each history once. Check that stored cumulative energy is available
  before the next decision when required.
- For FIRE, save a nonconverged run at iteration 8 with `fmax=0.01`.
  Resume without specifying the threshold again. Match the uninterrupted
  stopping iteration, generalized force, active degrees of freedom, scale,
  units, comparison, optimizer state and stop reason. Use a separate 0.05
  control where that criterion stops earlier. Adding budget after
  convergence must produce zero new iterations. Tighten the criterion
  through an explicit new stage. Also save after a direct `step()` without
  a criterion and require a choice before convergence testing.

#### Publication, output and storage

- On normal files independently recompute byte lengths and digests for
  both metadata and payloads from the specified byte ranges. Compare
  block bytes to manifest entries and manifest bytes to the publication
  record. Observe that candidate validation and reading each perform
  both comparisons. An incomplete transfer must be rejected, but a parse
  error alone cannot establish integrity checking.
- Run [S10 publication failures](docs/architecture.md#s10-evidence-and-release-decisions)
  at validation, writing and final switch. Check locking and recovery of
  the last trusted generation in a fresh process. Separately lose the
  confirmation of a completed switch. Resolve from the authoritative
  record or reject if unverifiable. Test a second queued job with a stale
  generation. No implicit overwrite or rollback.
- With output every 20 steps, save at 900 and finish normally at 980.
  Require four later records while the recovery point stays at 900.
  Separately fail required output at 1000. Resume from 900 with a new
  segment starting at 920. Verify the old files remain intact. Repeat
  explicit rollback twice with distinct published generations. Verify
  the chosen scientific parent, expected current generation, intact
  selected prefix and no missing or duplicate records. During cleanup
  check active readers, pinned and expired references, retained output
  indexes and disk peak with a candidate present.
- Check export declarations before allocating payloads. Measure actual
  staging for static fields and growing histories. Check bounded transfer,
  validation and restore buffers, host and pinned peaks and save stalls under
  the S11 budget. In M07 verify direct assigned reads and a single
  publication after parallel shards. Check generation, clocks, replicated
  fields and partition agreement including empty partitions, exact ID
  coverage and field alignment after migration. A failed shard or final
  publication stops the group. Verify fresh-process recovery on the
  original layout and backend before qualifying layout changes.

### Dynamic edge capacity

Use [S05](docs/architecture.md#dynamic-edge-capacity), S06 and S08–S11.
Apply the [task split](docs/roadmap.md#edge-capacity-across-phases) only
to the affected routes. These checks supplement [scientific acceptance](#scientific-acceptance).
Collect evidence at the stage responsible for the behavior. Reuse it
until a relevant dependency or workload changes.

**P05 reference.** Start with [the pinned Flash inputs](#pinned-hotpp-flash-inputs).
Use He-864 for a short diagnostic. For a larger single system, change
the cubic repeat to `(12, 12, 12)` before drawing momenta, save to
`He-6912.xyz` and read it back. Run one 6,912-atom NVE trajectory at
0.05 fs for 2,000 steps with inline interpolation. Use a fresh process
and record the initial state, model, backend, compiler cache and precision.
For diagnosis only, synchronize after each `sim.run(1)` without scheduled
output. Report first capture, actual edge counts, capacities, candidate
rebuilds, growth and the length of the final interval without recapture.
Do not make observed step numbers or a retrospective reserve into pass
criteria. This 100 fs window does not qualify long-run performance.

**P09 · Demand and coverage.** Exercise cutoff crossings during thermal
motion and a denser configuration through supported inputs. Include a
candidate rebuild within model capacity and a model overflow while the
candidate list remains valid. At matching geometry, compare every active
`(i, j, image)` and per-row count to independent enumeration. Record
candidate counts, physical counts, row maxima and total requirements.
Cover a row limit independently of the total. Verify no lost or duplicate
edge and no out-of-bounds write. Report exact required and available
space on overflow. Freeze the estimate and its inputs before a distinct
validation trajectory. Report maximum demand, underestimation, unused
slots and growth count. Verify a low estimate never limits coverage.

**P12 · Adapter contract.** Request forces and virial through the actual
mapped model entry point. Verify the declared atom layout, capacity,
workspace, input readiness and output lifetime. Change active lengths
in both directions, including an equal-length change of edge identities.
Check active entries, neutral padding and removal of stale tail data.
Match energy, forces and full virial against independent derivatives.
Verify a capacity miss is reported before an unsafe write or model call.
Check supported rebinding or safe refusal. Verify same-backend disk
restart and rejection of incompatible scientific settings. Reconstruct
runtime bindings without depending on a saved graph or capacity counter.

**P14 · Flash execution.** With real weights test each radial mode
separately. Verify actual fused layers and replay. On a prepared graph
with unchanged specialization and bindings, require **zero recompilations
and zero recaptures caused by in-capacity edge changes or a candidate
rebuild**. Show actual edge variation and a rebuild. Count first capture
separately. Exercise a genuine overflow, confirm growth before the
affected evaluation and subsequent reuse. Compare frames before, at and
after growth to a sufficiently provisioned run and the independent FP64
reference at identical geometry. Check derivatives, unchanged event
order and no duplicate evaluation of acquired results. Save near
growth and compare a fresh-process continuation with continuous and
repeat runs. Test pressure changes for supported NPT routes. Verify
cell-specific invalidation separately when applicable.

**R07 · Reserve and lifetime.** Compare growth on demand with a reserve
chosen before the run under the same per-GPU budget. A reserve fitted to the
observed endpoint is a diagnostic control only. For R07b–R07e apply [the
memory-mode checks](#checks-by-task), including ample and tight budgets,
warmup and overlapping old and new allocations. Check actual peaks, padding
cost, completed consumers and safe release. Require revalidation before use
and rejection before mutation for known budget conflicts. If a runtime limit
cannot be resolved, require a safe stop and report required and available
space on the affected device. A partial step cannot be retried. For
distributed qualification, exercise one rank outgrowing local or ghost
storage, then equal-size migration. Verify collective agreement on growth or
stop, owned IDs, communication order, refreshed bindings and no recapture on
unaffected ranks. Account for any wider dependency. Keep single-GPU
acceptance independent of these cases.

**P18 · Release decision.** Predefine a stable interval and an end-to-end
window, the budget and tolerances per combination. Compare matched,
interleaved single-system runs including the three output schedules above.
Report steady steps, growth count and wall-time cost, total time to the same
physical endpoint, dispersion and per-GPU peaks. Include initial preparation
and all stalls in the total. Time fresh recovery through the first continued
step separately. Require P14 for Flash and R07e for automatic memory
planning. Verify long-run science, output completion, two successful
checkpoint publications, restart and rollback before automatic selection.
Keep the validated reference when evidence is missing.

For attribution, record graph invalidation reasons, old and new
capacities, allocation, compilation, warmup, recording, instantiation,
synchronization and replay separately where measurable. Compilation
may occur inside warmup. Report overlapping intervals and profiler gaps.
Never infer compiler time from a gap in CUDA activity. Exclude rebuilds
and graph changes from ordinary-step statistics. Tag coincident events
individually and count their elapsed time only once. Keep instrumented
and compilation-disabled controls separate from throughput runs.

### Checks by task

Apply the [dynamic edge cases](#dynamic-edge-capacity) and the following
cases when their contracts change. Record which public operation is
exercised, its expected outcome, observations and limitations.

| Tasks | Workflow and required checks |
| --- | --- |
| R05 | Attach a stateless momentum control every 100 steps. Check step 81, step 100 and the following force. Verify stable identity, rule version, parameters, phase, relative order and cadence independently of private history. Check repeated registrations of a shared owner, a changed read-only log and checked execution with opaque callbacks. |
| R06c with R05 | Save at 80 and repeat the R05 checks after automatic resume without reattaching. Verify one history save and restore per owner. Reject a missing implementation or explicit `expect` with an omitted control, interval 200 or reordered dependent operations before applying state. Allow a changed read-only log. If effects or required identities are unknown, reject full checkpointing before writing a candidate. |
| P02, R02, R04, P15 | Co-schedule deposition, observation and save. Give updaters and history hooks the candidate step `k + 1`, time `t + dt` and resolved conditions with their own clock. Public progress stays at `k`, `t` until all commits succeed. Verify a single deposition before observation and a single publication after required output. Commit failure suppresses observation and save. Output failure preserves completed progress. Both lock the trajectory and require fresh recovery from the last trusted file. Cover bundled sampling through cutover. Extra NVT logging or a rejected MC trial must leave committed model history unchanged. The rejected attempt still consumes its draws and attempt number. |
| R02, R03, R05, M03, M04, M06 | Verify `sim.get_forces()` returns an independent weighted total on the sole or declared default route. Check explicit `route`, unscaled named `component`, ambiguity rejection and valid pre-deposition packet reuse without reevaluation or deposition. At startup match model identity, numerical settings, timestep and event order across ranks. All ranks join reads that may trigger evaluation in the same order. Move one boundary atom between runs without rebuilding. First use a validated communication reference, then repeat with each real model. Compare owned forces by global ID and global pressure with one GPU for NEP and HotPP separately. A single writer consumes delivered snapshots only. |
| P07a1–P07a5, R06a | Check `state.local.n_owned` for atom storage, `state.n_global` for global normalization and distinct model input counts. Use the core field description for ownership, axes, aliases and cache dependencies. Check one backing store during migration, independent copies with shared slots preserved, binding, invalidation and same-layout restart. Verify the aggregate without forwarding aliases or communication setup. |
| P05, R01, R02, R03 | Run the same single-GPU large-cell NVE Verlet sequence with real NEP and a real HotPP backend. Compare each to its own corrected baseline and independent numerical reference. Include normal output, a save and fresh-process restart on the verified route, model calls, copies, waits and complete steps. Freeze the shared boundary only after both pass without rewriting the integrator. This early check leaves formal model qualification to P10 and P12–P14. Check `2n` force uses and `n + 1` evaluations only under the [S10 cold-start assumptions](docs/architecture.md#s10-evidence-and-release-decisions). |
| P07a, P08, M01, M02 | Retain the State handle within each driver. Reacquire arrays and slices at callback entry, after direct steps, first and segmented runs, prepare, clearing, restoration and rebinding. Compare automatic and explicit preparation, supported public edits and independent snapshots. Check unequal owned counts and relocate atoms by ID after equal-size migration. |
| R07b–R07e | For `auto`, `performance` and `memory`, screen known infeasibility before initialization draws, step-zero history or restore writes. Confirm at binding. Under the same per-GPU budget, track cold start, warmup, capture, ordinary steps, rebuild, save, fresh same-backend and same-layout restart through the first resumed step, clearing, replanning and exit. Count simultaneous allocations per phase, including old and new buffers. Report costs outside the estimate. Verify actual transitions separately from execution policy. Lock after partial failures. Record a safe stop separately from a successful fallback. |
| P18 | Record a decision for each affected combination of model, force backend, precision, ensemble, hardware, topology, execution path, storage plan and enabled optimizations. Verify the actual selected path and each supported restart transition. Preserve the validated reference when a dependent path fails. Follow the [five-stage workflow](CONTRIBUTING.md#coordinate-across-sessions). |
| P05, P06, R05, R06c, P18 | Apply all relevant levels of [scientific acceptance](#scientific-acceptance). Use the [P02 pressure controls](#p02-driver-npz-checkpoints) and [nonhydrostatic pressure cases](#nonhydrostatic-npt-restart) for the relevant stage on affected NPT paths. |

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

### P06 pressure calibration

Run the [nonhydrostatic restart](#nonhydrostatic-npt-restart) controls with
`python -m pytest tests/test_directional_restart.py -q`. The Cu EMT setup
uses 300 K, a 0.5 fs step and damping times of 50 fs (temperature) and
100 fs (pressure). Save at step 6, rebuild the requested load in the new
driver and compare through step 10. P02 still requires the caller to
recreate this request. The fifth control couples x and y while evolving z
independently. Both layouts have two piston thermostat degrees of freedom.

For each diagonal cell the first piston momentum after its half kick is
`W_i log(L_i(7) / L_i(6)) / dt`. The drift holds it constant. Compare
this observable to a separate NumPy calculation with ASE EMT forces and
stress, both chains, active-axis MTK terms and reference-cell work. Check
clock and binding events exactly. Allow two FP64 intervals for pressure
unit conversions, `atol=rtol=2e-12` for the numerical reference and
`atol=1e-10, rtol=0` for same-route short trajectories. Before a candidate
comparison repeat the continuous leg in two empty directories and record
the variation for each case.

```bash
python -m tests.checkpoint_workers.pressure "$first_dir" continuous
python -m tests.checkpoint_workers.pressure "$second_dir" continuous
```

The longer reference needs an external Si NEP model and resident device
support. Run each command separately, with a new output directory outside
the checkout. Retain the model and library fingerprints together with the
raw series and `statistics.json`.

```bash
python -m tools.npt_statistics --model "$SI_NEP" --library "$PYDYN_NEP_LIBRARY" \
    --sample-steps 80000 --output "$output_80ps"
python -m tools.npt_statistics --model "$SI_NEP" --library "$PYDYN_NEP_LIBRARY" \
    --sample-steps 320000 --output "$output_320ps"
```

Use 216 Si atoms at 300 K, a 1 fs step and static x=y=1 and z=−0.5 GPa
with xy coupling. Set the CuPy seed before classical Maxwell initialization.
Repeat the first 100 steps for seed 157. For seeds 157 and 283, discard
20 ps and analyze the next 80 ps or 320 ps at 10-step cadence. The
windows overlap. Report them separately without pooling the samples.
Report temperature, volume, diagonal pressures and their trace divided by
three, positive in compression. Interpret pressure using the reference-cell
work as the cell deforms.

Check both the mean and the variance of all six observables. For the
variance, form the squared deviations from each window's own mean,
including separate centers for its two halves. In `statistics.json`,
`centered_square.mean` is this second central moment (denominator n).
Its `mean_se` and `ess` describe uncertainty in the variance. The raw
series also reports its sample standard deviation (denominator n−1).

For each raw and squared series, report quantiles, lag-one autocorrelation
and integrated autocorrelation time in steps (half the statistical
inefficiency times the stride). Use the larger standard error from the
initial positive monotone sequence of autocorrelation pairs and 20 batch
means. Effective sample size is the squared ratio of the series' standard
deviation to that error, capped at the observation count. Require finite
data and a maximum repeat difference of `1e-10`. For each moment require
at least 50 effective samples per observable per seed and agreement of
window halves and seeds within five combined standard errors. Report
`mean_screen_passed` and `variance_screen_passed` separately. If either
screen fails, the tool saves the statistics and exits with nonzero status.
Agreement of the means alone leaves the distribution check open. Investigate
or extend sampling on failure. Production timing, memory and larger systems
need separate measurements.

#### Additional directional NPT runs with Flash

Use the [pinned HotPP inputs](#pinned-hotpp-flash-inputs) outside pytest.
Run both configurations in separate new directories. Keep the Cu EMT and
Si NEP checks above, including both Si sampling windows.

```bash
for table in off inline; do
    python -m tests.gpu_checks.flash_npt --model "$HOTPP_MODEL" \
        --reference-model "$HOTPP_REFERENCE" --structure benchmarks/flash/He-864.xyz \
        --radial-table "$table" --output "benchmarks/flash/npt-$table"
done
```

The [Flash check](tests/gpu_checks/flash_npt.py) uses MTTK NPT at 300 K,
a 0.05 fs step, 50 and 100 fs damping times, coupled x and y at 74 GPa
and independent z at 72 GPa. Request 76 GPa on z at the deformed step 8
and save immediately. Check the pending request, the previous applied
stress and reference, then the new binding on step 9. Compare an independent
repeat and a new reader against the continuous leg through steps 9, 10
and 20. Changing the radial mode must fail before the reader advances or
loads the state. Preserve the original post-change reference cell.

Inspect the limits in `plan.json` and results in `report.json`. Require
exact clocks and cadence, exact restored state at the file boundary,
the common force and energy checks, pressure within 0.05 GPa and first
piston half-kick error at most `0.5 * dt_ps * N * 0.001 + 1e-9` eV ps.
Use a separate host calculation of work and gradient. Rebuild pressure
from the momenta, volume and independent virial. Record temperature,
pressure, volume and normal components every five steps through 200.
This 10 fs trace only checks finite output and the dynamical response.
Use the Si reference above for the existing long-window statistics.
Keep Flash ensemble qualification open until a separate equilibrated
study. For offline review use `--collect-only`, then `--analyze-only`
with identical arguments and unchanged inputs.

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
