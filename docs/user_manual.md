# PyDyn User Manual

PyDyn requires Python 3.10 or later and a compatible CuPy/CUDA runtime.

## Readable Python frontend and notebooks

Start with the [frontend reference (Chinese)](python_frontend_zh.md) and [executable notebook](../examples/notebooks/md_frontend.ipynb). The default Cu/EMT example needs a CUDA CuPy environment but no private model. Its optional NEP/sampling route loads unchanged model artifacts; EMT is a teaching case, not a resident-backend benchmark.

Register a plain function with `sim.attach(callback, interval=100)`. It receives `callback(sim)` after completed steps 100, 200, etc., after updaters and sampling commit, in registration order. There is no implicit step-zero call. Intervals span multiple `run()` calls. Register before `prepare()`, or prepare again after changing registrations, intervals or callback identities. Existing observer objects remain supported. A known explicit schedule lets resident execution batch until the next callback; opaque legacy observers remain per-step boundaries. Retain `.copy()`/`State.copy()` for array history and notify caches after external numerical edits.


## Reading atomic forces, potential energy and virial

On one GPU, read after initialization, after a successful restore, between
steps or in a `sim.attach` callback. Each call returns a writable, independent
CuPy array. These values keep their original contents across later steps,
array replacements and changes of execution plan.

```python
sim.initialize()
forces = sim.get_forces()
energy = sim.get_potential_energy()
virial = sim.get_virial()
sim.run(10)
```

The shapes are `(N, 3)` in eV/Å, `()` in eV and `(3, 3)` in eV respectively.
Use the trajectory's device and stream. Reads use the current state and
`sim.conditions`. They can run the physical model again. Keep the usual
cache notifications after external edits and follow the model's stream
restrictions. Reading never runs initializers or advances the clock.

Each operator can use its own `ForceEvaluator`. A getter considers the
evaluators of operators requesting that property. If no operator requests
energy or virial, the corresponding getter considers the atomic force routes.
With multiple applicable routes, pass the evaluator instance as
`sim.get_forces(route=evaluator)` or set
`Simulation(..., default_force_route=evaluator)`. A single applicable route
is selected automatically. Registering a second route can make the very
next read ambiguous. Ambiguous or unknown routes, missing properties and
unknown components raise errors. Bead evaluators are unsupported.

Linear combinations can contain force models and other linear combinations.
`ForceEvaluator` instances cannot be components or registry models.
The default result is the weighted total. Every component must support the
requested property, including zero-weight terms. Use
`sim.get_forces(component="bias")` to read a direct component without its
outer weight. If that component is a combination, its own weights still apply.
All three getters accept both keywords.
After switching optional Python outputs between steps, call
`sim.invalidate_caches()` before reading or continuing. When only these
outputs change and the same models still supply the required properties,
the prepared plan remains usable, including after a read in a callback.

`BiasedForceEvaluator(base, bias)` uses the physical evaluator's current
property routes. After changing a prepared route, including one on `base`,
call `prepare()` again before reading. After metadynamics deposition, the
read uses the pre-deposition packet needed for the next momentum update,
including after cache invalidation or restore. An unsupported geometry
change or a model with no safe history read raises an error.

## Explicit preparation (experimental)

Python assembly remains unchanged. After constructing a `Simulation`, call `report = sim.prepare()` before `sim.run(nsteps)` to prepare instance-local operator dispatch and supported normal-only MTTK NPT momentum/position fusion. Existing simulations remain on the generic path unless preparation is requested. `sim.prepare(optimize=False)` clears the plan.

The optional native NPT prototype moves the normal-only momentum/position, cell and second-momentum affine fragments, plus built-in thermostat/barostat chain substep loops, into C++/CUDA executors. Build it with `PYDYN_BUILD_NATIVE_NPT=1 CUDA_ARCHES=80 python -m pip install .` (choose `CUDA_ARCHES` for your GPU/toolkit), then call `sim.prepare()` as before. The report identifies native selection; without the extension, preparation retains CuPy fusion. Generic `run()` remains unchanged. Native chain dispatch has shown a small complete-step gain in paired short tests; gains depend on workload and device, and this prototype remains experimental. This is not a complete native NPT loop: force evaluation, neighbors, sampling and callbacks retain their existing execution. Atomic kinetic energy still uses the original CuPy sum on every substep; custom chain implementations retain Python dispatch. Installed extensions that fail to load raise their build/import error instead of silently falling back.

Preparation initializes an uninitialized simulation using its normal initializers and initialization callbacks. Beyond that initialization it does not advance time, change physical state or commit bias history. Kernel warmup uses unrelated temporary arrays. The returned dictionary contains `prepare_seconds`, `optimized` and `fallbacks`; fallback entries describe unsupported fragments, not failed physics checks. Preparation cost may outweigh savings for short runs. Supported plans also report `Generated fixed operator call sequence`; this removes per-node interpretation and empty request scopes while preserving checked Python callback boundaries. Large plans retain interpreted dispatch.

Prepared execution freezes operator order, time coefficients, timestep, provider routing, callback identities, specialization configuration and state array layouts. After changing these, call `prepare()` again; stale plans raise before continuing. Coordinates, momenta, cell, forces and supported thermodynamic target values remain runtime inputs, including exact validation of in-place geometry changes. Public `run()` validates structure at entry; standalone `step()` validates each call; opaque callback boundaries are checked again. Prefer `run(nsteps)` when measuring prepared throughput.

For `NVTNoseHoover` or `MTTKNPT`, call
`sim.ensemble.get_conserved_energy(sim.state, sim.conditions)` between runs
or inside a registered callback. Reading the value preserves a valid plan
and leaves the step count and sampling history unchanged. With resident NEP,
the first Python read at a new geometry may build a neighbor list and run
the physical model again. Count these evaluations separately from integration.
Changing a callback interval or replacing a neighbor binding still requires
another `prepare()`.

Custom operators, ensemble overrides, shear barostats and unsupported arrays keep generic execution where needed. The first fused fragment requires built-in NEP/EMT providers (optionally wrapped by the built-in sampling bridge); arbitrary Python force providers remain checked barriers. Existing safety checks and sampling commit order are retained. Plans are not serialized: restore a checkpoint into a fresh simulation, then call `prepare()` again. This is an opt-in experimental execution mode, not a general Python JIT or a promise of native performance.

PyDyn requires Python 3.10 or later and a compatible CuPy/CUDA runtime.

English | [中文](user_manual_zh.md)

An optional [accelerated HotPP NVE example](../examples/hotpp_optimized_nve.py)
is available for geometry-only runs without constraints or hooks. Use the
standard ensembles for NVT/NPT, and include virial in HotPP runtime properties
when pressure is required.

PyDyn is a CuPy/CUDA dynamics, Monte Carlo, and minimization framework for atomic,
cell, and spin degrees of freedom. It is currently a research-code style
project: examples are the best starting point, and the public API is still
being tightened.

## Explicit accelerated dynamics

After constructing a `Simulation`, call `sim.prepare()` to enable instance-local operator dispatch and supported NPT/thermostat CUDA fragments. `sim.prepare(backend="device")` requests the experimental resident operator loop; the returned report distinguishes complete `resident` execution, `hybrid` execution with checked Python boundaries, and `fallback`. The default `auto` backend retains the prepared Python/CuPy path. `sim.prepare(optimize=False)` clears a plan. Preparation uses independent warmup arrays and does not advance an initialized trajectory.

For a debugging reference, call `sim.prepare(backend="checked")` before
`sim.run(nsteps)`. The driver calls the original operators in order without
property lookahead, generated dispatch, fusion or graph capture. A custom
whole-step method runs once and controls its own internals. Models keep
their selected force backend and exact cache checks. Clearing the plan
with `sim.prepare(False)` restores ordinary execution, which can combine
property requests. After restoring a checkpoint, select `checked` again
if needed.

The device route requires the optional native extension, a compatible CUDA/Torch build, supported built-in operators and providers, and FP64 device storage. Plain NEP runs do not load the sampling package. Unsupported custom operations keep explicit checked Python execution. Check the report and compare full steps against the ordinary path before interpreting speed measurements; native graph submissions are not kernel counts. Plans and graph pointers are not checkpoints, so prepare again after restoring a simulation.

Operators may own different force evaluators without an ensemble-level evaluator. Hybrid device execution preserves these routes. Full resident execution currently requires one distinct operator evaluator; zero or multiple evaluators produce an explicit resident fallback reason, while a supported hybrid/Python route can still run.

If you override `SimulationContext.resolve`, `prepare(backend="device")`
reports `fallback`. Python dispatch uses the constraints and degrees of freedom
resolved for each step. This lets you delay a projection such as
`RemoveCOMMomentum` until a later step.

After adding or removing a constraint between runs, prepare again.
Berendsen uses the new particle degrees of freedom. If a custom constraint
can change this count during a run, device preparation reports `fallback`.
Each thermostat call uses the constraints in effect at that point.

Device preparation checks the upcoming target for built-in temperature
schedules. An existing atomic Nosé–Hoover chain keeps its masses and momenta.
PyDyn rejects known conflicts in the coupling time, chain length, degrees
of freedom or reference temperature before applying a new pressure stage. For example, after
starting at 300 K, setting a constant 450 K changes the reference too.
To heat with the same chain, use a schedule such as
`LinearRamp(300., 450., 0., 1.)` whose value at time zero remains 300 K.
A custom schedule for this chain uses Python dispatch and is checked at
the thermostat call. A failure after propagation starts requires restoration.

Use `sim.attach(callback, interval=100)` for a callback after completed steps 100, 200, and so on. Registration and ordering are shared by ordinary, prepared and resident execution; there is no automatic step-zero call. Register callbacks before preparation or prepare again after changing them. Explicit supported schedules permit native batching up to the next callback.

The immutable `pydyn.dynamics.compiler` pointwise API can compose supported FP64 state expressions. The [model-free example](../examples/dynamics/operator-compiler/run.py) shows generated regions and compares them with independent kernels. Force requests, geometry publication, reductions and unknown callbacks remain boundaries. Generated coverage alone does not establish complete-step speedup.

## Accelerated HotPP quick start

Use a CUDA PyTorch/CuPy environment with ASE, PyDyn and HotPP's
`hotpp.inference.PreparedInference`. The accelerated adapter needs an **eager**
model saved with `torch.save(model.cpu().eval(), "model.eager.pt")` after loading
the correct trained weights. A `.ckpt` requires its original model configuration;
renaming a checkpoint or TorchScript file does not convert it. Legacy TorchScript
uses `MiaoForceModel`; comparisons require identical weights.

```bash
python examples/hotpp_dynamics.py --model model.eager.pt --structure model.xyz \
  --ensemble nve --steps 20 --dt-fs 0.25 --outdir outputs/hotpp-nve
```

The example starts at 300 K with seed 1234 and newly sampled momenta, runs five
steps per chunk, and pauses one second between chunks. It writes `thermo.csv`
and `final.xyz`. First-call compilation/graph capture can take several minutes.
Use `--pause 0` for uninterrupted MD only after checking the model and timestep.
These defaults are a short-run starting point, not universal production settings.

- `--ensemble nve`: optimized Velocity-Verlet, energy/force graph.
- `--ensemble nvt --t-tau-ps 0.1`: standard Nosé-Hoover chain, same accelerated force backend.
- `--ensemble npt --pressure-gpa 0 --t-tau-ps 0.1 --p-tau-ps 1`: MTTK with coupled `xyz` cell and energy/force/virial graph.

Keep `torch.set_float32_matmul_precision("highest")`, FP64 PyDyn geometry, and a
full directed neighbor list with the model's physical cutoff. When building
a `VerletCudaNeighborList`, pass `state.local.n_owned` as its first argument.
Skin affects candidate reuse. The potential cutoff stays fixed. Select
runtime properties at graph construction and include virial for NPT.
Notify `simulation.invalidate_caches()` after external state edits, and
copy outputs retained across evaluations.

Validate a <=256-atom structure with:

```bash
python tests/gpu_checks/hotpp_consistency.py --model model.eager.pt \
  --structure small.xyz --output outputs/hotpp-check.json --steps 20 --pause 2
```

The checker compares ordinary/compiled inference, an eager FP64 oracle with
independent ASE neighbors, and stepwise NVE/NVT/NPT trajectories. Optional
`--torchscript model.script.pt` uses a real non-frozen legacy export and first
checks every state tensor against the eager model. Without it, the ordinary
adapter uses the same eager weights. This scope is ordinary short-range frozen
MiaoNet, not charge-conditioned, long-range or spin extensions. Short trajectory
agreement does not establish long-term stability or ensemble distributions.
See the [Chinese tutorial](user_manual_zh.md#加速-hotpp-简明教程) for API examples.

## Native GPUMD NEP

`NEPForceModel` evaluates ordinary NEP3/4/5 and ZBL potentials with GPUMD's
native CUDA kernels. Build the optional Linux/WSL library from an external
GPUMD checkout (CUDA `nvcc` required; use your GPU's architecture):

```bash
python tools/build_nep_backend.py --gpumd-source /path/to/GPUMD --arch 89
python examples/nep_nve.py --structure model.xyz --model nep.txt \
  --library build/nep/libpydyn_nep.so --steps 1000
```

```python
from pydyn import NEPForceModel, ForceEvaluator
from pydyn.dynamics import OptimizedVelocityVerlet

model = NEPForceModel("nep.txt", library="build/nep/libpydyn_nep.so", fixed_cell=True)
ensemble = OptimizedVelocityVerlet(ForceEvaluator.from_model(model))
```

`PYDYN_NEP_LIBRARY` can replace the `library` argument. Results are CuPy arrays:
total `potential_energy` (eV), `(N,3)` `forces` (eV/Å), and full `(3,3)` `virial`
(eV, `-volume * stress`). Coordinates must be contiguous FP64 CuPy arrays on the
current device. Use the legacy default CUDA stream. Force arrays borrow backend
storage and are overwritten by the next evaluation; copy them for history.

Ordinary calls now reuse the complete energy/force/virial packet for exactly
unchanged geometry, including across separate property requests. NPT updates
only changed metadata; unchanged species are not downloaded or remapped.
Rebuild with `tools/build_nep_backend.py` to also avoid type uploads on cell changes.
Existing libraries still work using the cached host type map. No sampling or
NPT script changes are needed. `publish_fresh_cache=True` additionally enables
ordinary reads to reuse `compute_fresh` outputs, at the cost of input snapshots.

With a rebuilt library, `neighbor_backend="auto"` selects PyDyn's image-aware
`VerletCudaNeighborList`; an older library falls back to GPUMD's internal search.
Select `neighbor_backend="pydyn"` to require the new interface, or `"gpumd"` for
the native reference. PyDyn supplies directed neighbors and periodic offsets;
GPUMD retains its radial/angular filtering and descriptor/energy/force kernels.
Rebuild the library after updating the bridge.

On the explicit `"gpumd"` route, `device_box=True` means the FP64 contiguous
CuPy cell, its inverse and the small-box expansion stay on the current GPU.
Check `model.uses_device_box`; old libraries automatically retain the host path.
`device_box=False` selects the host path for comparison. The GPU validates the
cell and returns five control integers (20 bytes) for errors, route selection and
neighbor-grid allocation; this is not a synchronization-free backend. PBC and
species transfer only when changed. Cell updates conservatively rebuild neighbors.

`fixed_cell=True` accelerates `compute_fresh` by promising unchanged species,
cell and PBC between ordinary `compute` calls. Keep its default `False` for NPT
or changing metadata. Notify the driver/integrator of external geometry edits.
Each model instance is single-device and must not be evaluated concurrently.
Charge/spin/temperature-dependent NEP and implicit `run.in`/DFT-D3 settings are
not supported. The linked GPUMD backend is GPL-3.0-or-later. See the
[developer contract](developer_manual.md#native-nep-backend).

Older libraries may write `neighbor.out`; rebuilt libraries disable that diagnostic
and its neighbor-count downloads. Model information is still printed when creating
an engine. The repository ignores legacy diagnostic files
and all `benchmarks/` outputs; use a separate run directory for generated files.
The PyDyn neighbor route validates finite coordinates and cells. The native
GPUMD route does not scan coordinates, and neither route scans all outputs for
NaN/Inf; check results as needed.

### Share neighbors between components

Construct every component first, then bind their declared requirements before
any evaluation or simulation initialization:

```python
from pydyn.neighbors import SharedNeighborList

# nep: NEPForceModel(..., neighbor_backend="pydyn")
# hotpp: an ordinary or prepared HotPP provider
neighbors = SharedNeighborList.bind({"nep": nep, "hotpp": hotpp}, skin=0.3)
# Keep the existing force composition and ForceEvaluator setup.
```

Add other providers as entries in that mapping. NEP and ordinary/prepared HotPP
expose `neighbor_request()`; opaque internal-neighbor backends are rejected.
Other components can participate by implementing the same request/list contract.
This changes neighbor ownership, not how physical forces are combined. The
sampling integration and its examples are developed separately on `sampling`.

To size a separate input buffer, call
`demand = neighbors.view("hotpp").edge_demand(state)` on a representative
frame. Read `demand.n_edges` and `demand.max_neighbors` for this view, and
`candidate_edges` and `candidate_max_neighbors` for the shared search.
Pass `edge_capacity=` or `row_capacity=` to check a proposed total or
per-center limit. An undersized limit raises `ValueError` with the required
and available counts. This diagnostic synchronizes the GPU and may refresh
the list. Repeat at the actual input geometry before a bounded write.
A wider manually assigned view can include more edges than the model uses.

Prefer `bind` when models have different cutoffs. For a manual assignment,
check the **view** you pass to each model. A 1.1 Å view cannot serve a 2.3 Å
HotPP model even with a 3.2 Å master list or extra skin. PyDyn rejects the
short view before integration. Rebind using `model.neighbor_request()`,
which includes NEP's rounding allowance. HotPP accepts a wider full list
and filters to the model cutoff. Both models require directed edges with
distinct periodic images. A half list or a sampling-only minimum-image view
is incompatible. The legacy `CudaNeighborList` requires every periodic
height to be at least twice its radius. Use `SmallCellNeighborList` for
HotPP if several images can be in range. Embedded MC energy routes also
need adequate coverage before MD starts, even when MD uses another model.

The service builds one full candidate list at the largest requested cutoff plus
skin. It refreshes geometry once per distinct configuration, filters on GPU for
each cutoff/full-or-half request, and reuses identical views and CSR conversions.
Filtering reuses master distances and compacts each mask once. Rebuild the NEP
library to enable direct candidate CSR consumption: integer periodic images and
rows persist until rebuilding, and NEP applies its original physical cutoffs.
NEP-only queries avoid per-step filtered CSR and Cartesian-offset construction;
other consumers' views are generated on demand. Older libraries still work.
The default Verlet cell policy is now `"lammps"`: box-corner motion reduces the
available skin before checking atom displacement. Both NEP's automatic list and
`SharedNeighborList` use this default. Choose the former affine policy explicitly
with `VerletCudaNeighborList(..., cell_policy="deformation")` or
`SharedNeighborList.bind(components, cell_policy="deformation")`.
The LAMMPS mode retains the affine bound for changing small/multiple-image or
mixed-PBC cells. It adopts a rebuilding rule, not LAMMPS's search code; the CUDA
cell-list search and explicit-image contracts remain PyDyn's implementation.
Verlet safety checks govern rebuilding; "once" does not mean once for the whole
trajectory. Cell deformation, wrapping, PBC, atom count/order and species remain
part of correctness checks. Returned arrays are read-only by contract. Use one
service per trajectory and bind before running; incompatible sampling geometry
or capacity still raises an error rather than silently dropping neighbors.

PyDyn Verlet reads the small box on the host only when it changes, for validation
and deformation bounds; device-resident PBC still needs a host read. Exact GPU
cache comparison and fused neighbor safety checks still detect in-place edits. The NEP
external interface itself needs no host box. Filtering, snapshots and native
layout conversion also cost time, so sharing is not automatically faster than
GPUMD. Widely separated cutoffs increase candidate memory; measure the actual
task before choosing one shared service versus separate groups.

### Neighbor rebuild default

The default `cell_policy` of `SharedNeighborList` and `VerletCudaNeighborList`
has changed from `"deformation"` to `"lammps"`. Large fully periodic cells use
the cell-corner motion skin bound; nonperiodic cells use Cartesian displacement.
Small cells, multiple-image domains and mixed PBC retain the affine safety
fallback. Pass `cell_policy="deformation"` explicitly to retain the previous
policy. Atom windings remain fixed at rebuild, so whole-cell motion is checked.

### Native fallback and failure recovery

Resident NVE/NVT does not require a pressure target. Captured pressure graphs
currently require the verified CuPy 13.6.0 FP64 LU interface. Other versions,
unknown interfaces and explicit linalg error checking retain checked Python/CuPy
execution; ordinary MD remains available.

Retry on the same instance only when the driver rejects a setting during
preflight and can rule out state changes and random draws.
For PIMD MTK with unpopulated beads and no initializers, append
`RingPolymerInitializer()` to `sim.initializer` and retry, including when using
`trajectory_seed`. For standalone MC, set a missing `mc.context.target_temp`
and retry `initialize()`, `step()` or `run(1)`.

Once an MD initializer or MC sampler has been called, a setup failure locks
the instance even at step zero. For example, in NVE, if neither
`MaxwellBoltzmannDistribution()` nor the context specifies a temperature,
the initializer raises before drawing momenta. Set the temperature and
create a fresh simulation.

Once propagation starts, a force, update or history failure leaves
`step_count` and `time` at the previous completed step. If observation, logging,
deferred validation or saving fails after commit, they include the committed
step. Either failure locks the simulation, with or without hooks, on every
execution path. Arrays and histories may already have changed.

After a failed resident chunk, use `sim.step_count` and `sim.time` to diagnose
how far execution progressed. A static bias's Python results and
`bias.runtime.last_step` can still describe the preceding successful chunk.
Only a published checkpoint is suitable for recovery.

After fixing the cause, create a fresh simulation and restore the last
successful checkpoint, or start again from the original inputs if none exists.
The failed instance rejects `run`, `step`, `prepare` (including `prepare(False)`)
and saves. Each registered `on_error(sim, error)` handler receives the original
exception once.

## Dynamics imports

Dynamics drivers, initializers, and ensembles are available from
`pydyn.dynamics`, alongside `pydyn.mc` and `pydyn.minimize`:

```python
from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet, MaxwellBoltzmannDistribution
```

This is a breaking import-path change. Update existing scripts using this map:

| Previous import | Current import |
| --- | --- |
| `from pydyn.simulation import Simulation` | `from pydyn.dynamics import Simulation` |
| `from pydyn.initializer import MaxwellBoltzmannDistribution` | `from pydyn.dynamics import MaxwellBoltzmannDistribution` |
| `from pydyn.ensembles.verlet import VelocityVerlet` | `from pydyn.dynamics import VelocityVerlet` |
| `from pydyn import Simulation, BarostatConfig` | `from pydyn.dynamics import Simulation, BarostatConfig` |

The old modules and top-level dynamics class exports have been removed without
compatibility forwarding. All former `pydyn.ensembles.*` implementation modules
now live under `pydyn.dynamics.ensembles.*`; class names and arguments are
unchanged. Shared objects such as `State`, `SimulationContext`, and
`ForceEvaluator` retain their current imports.

## Custom MD updaters and hooks

Migrate `update(state, conditions, completed_step)` to `update(state, candidate)`
and `after_step(sim)` to `after_step(sim, candidate)`. Both receive the same
`StepCandidate` from `pydyn.dynamics`. Use `candidate.step` and `candidate.time`
for the proposed end of the step, in steps and ps. `candidate.conditions` holds
the propagation targets and `candidate.conditions_clock` gives their
`(step, time)` at the start of propagation.

For example, during step 10 with `dt=0.001` ps, the candidate clock is
`(10, 0.010)` and the conditions clock is `(9, 0.009)`. Public progress remains
at step 9 until every update and history commit succeeds. Use the optional
`on_output(sim)` hook for writing results at step 10, or register an observer
with `sim.attach`. Keep startup work in `on_initialize(sim)`.

## Caching and external state edits

Standard ensembles automatically combine later property requests for the same
configuration and provider. Changes to actual inputs trigger recomputation;
momentum changes do not invalidate geometry-only potentials. Custom updaters
should return persistent changed fields from `update()`, such as `{"r"}` or
`{"spin.spins"}`. Return an empty set for no change; an omitted declaration
refreshes conservatively. Built-in MC updaters report accepted move changes.

After writing arrays outside the simulation, notify the caches before
the next step. Both `{"local.r"}` and the short label `{"r"}` identify a position change.

```python
sim.state.local.r[0, 0] += 0.01
sim.invalidate_caches({"local.r"})
# Unknown changes or model parameters not represented in cache keys:
sim.invalidate_caches()
```

For frequent potential-energy reads after fast MD steps, construct
`OptimizedMiaoForceModel` or `DPA4CForceModel` with `publish_fresh_cache=True`.
Ordinary reads can then reuse validated outputs. It defaults to false to avoid
snapshot copying and validation on every pure MD step. HotPP can reuse energy
already included in its runtime outputs; DPA4C requires `POTENTIAL_ENERGY` in
the fresh request to publish that energy. Reading energy after a force-only
request still computes missing energy. See the developer manual for custom op
planning contracts.

## Start Here

Install one CuPy package matching your CUDA runtime, then install PyDyn in
editable mode from the repository root. For CUDA 12.x:

```bash
pip install cupy-cuda12x
pip install -e .
```

Or use the matching optional extra:

```bash
pip install -e ".[cuda12]"
```

Check that only one CuPy package is installed:

```bash
pip freeze | grep -i cupy
python -c "import cupy as cp; print(cp.__version__); print(cp.cuda.runtime.runtimeGetVersion())"
```

### Native build options

Use Python 3.10+ with its development headers, a compatible C++17 compiler,
nvcc and a driver that supports the target GPU. The default install builds
`libneighbor`. The build environment supplies CMake 3.20+, setuptools 61+,
wheel and pybind11 2.11+. Choose one build from a clean checkout. These Linux
examples target sm_89. Set `CUDA_ARCHES` for your hardware and toolkit.

```bash
# Default neighbor build
CUDA_ARCHES=89 python -m pip install .
# Add native NPT
CUDA_ARCHES=89 PYDYN_BUILD_NATIVE_NPT=1 python -m pip install .
# Add both NPT and the resident runner, using the active CUDA Torch
python -m pip install "setuptools>=61" wheel "cmake>=3.20" "pybind11>=2.11"
CUDA_ARCHES=89 PYDYN_WITH_TORCH=ON python -m pip install --no-build-isolation .
```

Install a compatible CUDA Torch in that environment before the last build.
CPU-only Torch, a toolkit with a different CUDA major/minor version,
disabling NPT with the resident runner enabled, and reusing a resident
binary with a different Torch version or C++ ABI are unsupported. The base
Torch dependency alone does not guarantee LibTorch compatibility.
Use a new interpreter after rebuilding. For wheel comparisons use the
[installed wheel check](../TESTING.md#verify-an-installed-wheel) outside
the checkout. Both audit commands need `cuobjdump` on `PATH`. Pass compute
capabilities such as `--arch 89` or `--arch '86;89'`. Inherited compiler
flags that add a GPU target can cause the audit to reject the wheel.
Build the NEP bridge separately for NEP calculations.

Without `_native_npt`, eligible NPT steps retain CuPy fusion. Without
`_native_device`, an explicit device request reports hybrid execution
where supported or a fallback. Inspect the report from `sim.prepare()`.
An explicit `CudaNeighborList` requires `libneighbor`. If a requested
binary is installed but fails to load, rebuild it in this environment.
Do not compare timings across different execution paths as if they matched.

For editable installs use `-e .` with the same options. To rebuild in
place with the build dependencies already installed, set the same flags
as for your installation. Move disabled extensions out of the checkout
first or use a clean checkout. The default rebuild is

```bash
python setup.py build_ext --inplace
```

Run the test suite on a machine with a working CuPy/CUDA environment:

```bash
python -m pytest -q
```

PyDyn does not use a NumPy fallback for runtime arrays. State arrays are CuPy
arrays; conversion to NumPy is reserved for boundary APIs such as ASE I/O.

## Example Map

Examples are grouped by capability. Each directory has a `run.py` entrypoint
and a short local README.

| Goal | Example | What It Exercises |
| --- | --- | --- |
| Atomic and cell minimization | [atomic-fire](../examples/minimize/atomic-fire/README.md) | FIRE relaxation of atomic positions plus cell vectors |
| Spin-only minimization | [spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md) | FIRE relaxation of VSe2 spin directions |
| NVT dynamics | [nvt-nhc-hotpp-carbon](../examples/dynamics/nvt-nhc-hotpp-carbon/README.md) | Nose-Hoover-chain thermostat with HOTPP carbon |
| 3D NPT checks | [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md) | EMT directional NPT, including hydrostatic and anisotropic modes |
| 2D nonhydrostatic NPT | [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md) | In-plane graphite pressure with fixed vacuum direction |
| Spin dynamics | [llg-vse2](../examples/spin/llg-vse2/README.md) | LLG spin dynamics with the bundled VSe2 magnetic model |
| Magnetic smoke test | [heisenberg-smoke](../examples/spin/heisenberg-smoke/README.md) | Small Heisenberg/LLG interface check |
| Fixed-spin MC paper benchmark | [mc-heisenberg-spirit-paper](../examples/spin/mc-heisenberg-spirit-paper/README.md) | Multi-size comparison with the published Spirit Heisenberg MC result |

Short smoke commands:

```bash
python examples/minimize/atomic-fire/run.py --steps 20
python examples/minimize/spin-fire-vse2/run.py --steps 20
python examples/dynamics/nvt-nhc-hotpp-carbon/run.py --steps 20
python examples/dynamics/npt-emt-3d-hydro/run.py --mode iso --steps 20
python examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py --steps 20
python examples/spin/heisenberg-smoke/run.py --L 4 --steps 20
python examples/spin/llg-vse2/run.py 300 --steps 20
```

## Core Concepts

### Execution scope

`Simulation`, `MonteCarlo` and `Minimization` take the keyword-only argument
`execution_scope="single_gpu"`. This is the default and the only supported
value. Existing single-GPU scripts need no changes. The constructor rejects
`"partitioned"` and unknown scopes before changing the trajectory. Making
more GPUs visible does not join independent runs or set up communication.

The read-only `driver.execution_scope` stays fixed across direct steps, runs
and restore. In MD, `sim.prepare()["execution_scope"]` reports the same scope
for either backend, including fallback. Clearing the plan with
`sim.prepare(optimize=False)` also reports and preserves it.

Custom components must also work with the full system on one GPU.
They need no separate scope declaration. If you change observer registrations
or force provider routes after preparing MD, call `sim.prepare()` again
before continuing.

### State

Read and write the atoms owned by this GPU through `state.local`. The cell
`state.box` (Å), periodic flags `state.pbc` and extensions such as spins and
thermostats remain on `State`.

**Migrating scripts.** Reading or assigning a removed top-level attribute
raises `AttributeError`. Update callbacks and custom operators too.

| Removed attribute on `State` | Current access | Meaning |
| --- | --- | --- |
| `r` | `state.local.r` | Positions in Å |
| `p` | `state.local.p` | Momenta in amu·Å/ps |
| `m` | `state.local.m` | Masses in amu |
| `atomic_number` | `state.local.atomic_number` | Atomic numbers |
| `N` | `state.local.n_owned` | Number of rows for atom arrays and neighbor lists |
| `N` | `state.n_global` | Total atom count for whole-system normalization |

Both counts are read-only and agree on one GPU. Use the model's own
center and input slot counts when sizing model buffers. Keep the original
constructor keywords, for example `State(r=r, p=p, m=m, atomic_number=z)`.
[Driver checkpoints](#save-and-resume-a-complete-run) keep the same field names.

**Renaming custom extensions.** `State.register_extension()` checks the
first segment of the registered name (`name=` overrides `descriptor`).
The namespaces `atom`, `system` and `local` are reserved, including dotted
names such as `atom.anchor`. On conflict, registration leaves the state
unchanged and raises `ValueError` asking you to rename the extension.
If your anchor was named `atom`, register it as `tip` and update lookups,
force dependencies, operator declarations and cache invalidation calls.
Use `tip.position` for the anchor and `atom.position` for `state.local.r`.
See the [spring example](developer_manual.md#state-extensions).

**Keeping a snapshot.** A driver keeps the same `sim.state` object. Borrow
`state.local`, arrays and slices only for the current callback or public
access. Reacquire them on every callback and after each `run()`, `step()`,
`prepare()`, plan clearing, restore, array replacement or rebinding.
This also applies to `backend="auto"`. Old CuPy or DLPack views may still
be readable after the storage has changed. This callback copies the first
atom's position while the view is current.

```python
history = []

def record_first_atom(sim):
    history.append((sim.step_count, sim.state.local.r[0].copy()))

sim.attach(record_first_atom, interval=100)
```

Use `state.copy()` to copy the state and its extensions independently.
After editing coordinates between runs, call `sim.invalidate_caches({"local.r"})`.

If you register one spin extension as both `spin` and `moments`, then
`branch = state.copy()` gives the branch its own extension. Both
`branch.spin` and `branch.moments` reflect accepted spin moves in the
branch. The original spins stay unchanged. Two distinct extensions with
identical values remain independent. Use a driver checkpoint to resume
the trajectory with its clock and sampler history.

Typical construction uses ASE:

```python
from ase.io import read
from pydyn import State

atoms = read("structure.xyz")
state = State().from_atoms(atoms)
```

`State.from_atoms()` converts atomic momenta from ASE units to amu·Å/ps by
default (`momentum_units="ase"`). If the ASE structure has no momenta, the
imported momenta are zero. Remove any manual ASE-to-PyDyn scaling applied
after import. If an older script already stores PyDyn momentum values in the
ASE object, use `State().from_atoms(atoms, momentum_units="pydyn")` to copy
those values directly.

`state.volume` is `abs(det(state.box))` in Angstrom³, returned as a
zero-dimensional CuPy array (or `0.0` when no box is set). Individual neighbor
backends may still require a right-handed, nonsingular cell.

`SpinExtension.magnetic_moment` retains its historical name and returns the
**dimensionless normalized magnetization** `sum(spins) / sum(magnitude)`,
not a total moment in Bohr magnetons or a unit direction. It returns a zero
vector when the total magnitude is zero, and `None` before spins are populated.
For the total moment in Bohr magnetons, use `cp.sum(state.spin.spins, axis=0)`.
The fixed-spin representation sets direction and inverse magnitude to zero
for input magnitudes at or below `0.01` Bohr magnetons, while retaining those
magnitudes in the normalization denominator. ASE input must provide moment
vectors in `atoms.info["spin"]`.

`SpinMTTKNPT.get_spin_temperature` uses the same direction-based estimator as
`SpinExtension.get_spin_temperature`, including returning zero when its
denominator is near zero. Changing only the moment magnitudes in a
direction-only Heisenberg model does not rescale this diagnostic temperature.

#### Choosing the cell basis on import

Use `transform_cell_basis(box, pbc, *, reduce_cell=False, right_handed=False)`
with a NumPy or CuPy cell, or pass the same options to `State.from_atoms`
when importing ASE atoms. The default basis preserves the input cell vectors
in their original order and orientation. By default, `State.from_atoms` returns
the state.

- `reduce_cell=True` preserves handedness. With three periodic vectors it
  performs Niggli reduction. With two it Gauss-reduces the pair in its own
  plane and keeps the nonperiodic vector in its original slot. With one or zero
  periodic vectors it keeps the input basis.
- `right_handed=True` converts a left-handed full-rank cell to a right-handed
  basis. It raises `ValueError` if the three input vectors do not span space.
  A reduced cubic cell can still be left-handed, so request this option if
  your barostat requires a positive determinant.

This tilted film is periodic along the first and third cell vectors. The middle
row spans the vacuum. Both options act on the lattice basis in the laboratory
frame, preserving Cartesian positions (including atoms outside the cell) and
momenta. The input ASE `Atoms` is preserved.

```python
import numpy as np
from ase import Atoms
from pydyn import State

slab = Atoms("Si2", positions=[[0, 0, 0], [9, 1.5, 4.5]],
             cell=[[4, 0, 2], [-6, -2, 12], [7, 3, 4]],
             pbc=[True, False, True])
state, U = State().from_atoms(
    slab, reduce_cell=True, right_handed=True, return_transform=True,
)
np.testing.assert_allclose(state.box.get(), U @ slab.cell.array)
np.testing.assert_array_equal(state.box.get()[1], slab.cell.array[1])
```

`return_transform=True` returns the state together with the total integer
matrix `U` as a NumPy array on the host. For row-vector cells,
`H_new = U @ H_old` and `abs(det(U)) = 1`. A row of fractional coordinates
maps back as `s_old = s_new @ U`. Integer periodic-image rows use the same rule.
Copying the state, restoring a checkpoint and starting or advancing a simulation
use the stored cell directly. Configure direction-dependent barostat settings
for the basis you import.

With array inputs, transform the box before constructing the state. The
function returns a separate `float64` cell and an `int64` matrix `U`. Both are NumPy
arrays for a NumPy box, or CuPy arrays on the box's device for a CuPy box.
Use one PBC flag for all three rows or one flag per row. Here the same film
is constructed directly from its Cartesian coordinates.

```python
import cupy as cp
from pydyn import State, transform_cell_basis

box = cp.array([[4., 0., 2.], [-6., -2., 12.], [7., 3., 4.]])
pbc = cp.array([True, False, True])
new_box, U = transform_cell_basis(box, pbc, reduce_cell=True, right_handed=True)
r = cp.array([[0., 0., 0.], [9., 1.5, 4.5]])
state = State(r=r, p=cp.zeros_like(r), m=cp.full(2, 28.085),
              atomic_number=cp.array([14, 14]), box=new_box, pbc=pbc)
cp.testing.assert_allclose(state.box, U @ box)
```

For 3D reduction, use compatible ASE and NumPy versions. The Niggli routine
in ASE 3.20.0 and 3.20.1 uses `np.int`, removed in NumPy 1.24. Tested combinations
include ASE 3.20.0 with NumPy 1.23.5 and ASE 3.25.0 with NumPy 2.2.6.

### Interfacial DMI and frozen eager SOC fields

`InterfacialDMIForceModel` accepts oriented half `bonds` and optional integer
`images` (r_ij = r_j - r_i + image @ box). Supply either polar `normals` (3,)
or (M,3), or axial `d_vectors` (M,3) in eV. The defaults are J = 0.001 eV and
D0 = 0.00055 eV, with D_ij = D0 * (normalized_normal x rhat_ij). Each image
bond occurs once; reversing it changes both its image and D sign. Distinct
periodic images are retained. Connectivity is explicit, with no cutoff.
Normal-derived D follows current coordinates/cell; update the supplied normals
when the structure's normal changes. In-place normal/parameter changes invalidate
reference results. For O(3), geometry/normals are polar and spins/D/fields axial.

`EagerSOCMiaoForceModel(neighbors, loaded_model, cutoff=3.0)` accepts an already
loaded eager HOTPP SOC model and makes an independent copy. For a trusted
eager model saved with `torch.save(model, path)`, use
`EagerSOCMiaoForceModel(neighbors, model_file=path, cutoff=3.0)`. Both paths
freeze the owned CUDA FP32 model and keep the input moment differentiable.
Supply the original cutoff if the module has no cutoff metadata, and a full
directed neighbor provider covering it.
The adapter keeps edges strictly inside the model cutoff, including distinct
periodic images within that range.
Every request builds fresh owned inputs and a fresh graph; HOTPP's original
feature definitions remain intact. It requests `magnetic_forces`, the full
raw-moment derivative F_m = -dE/dm. It does not use HOTPP's `spin_torques`
direction derivative. Parameters remain frozen without disabling input gradients.

Both providers expose `MAGNETIC_ENERGY` (eV), `MAGNETIC_FORCES` (eV/mu_B), and
`SPIN_TORQUES = nominal_mu * F_m` (eV); the eager provider also exposes total
`POTENTIAL_ENERGY`. They supply fields for spin dynamics. Coupled atomic MD
requires an atomic force provider routed separately. The existing SIB supplies
its own inverse nominal moment and cross products. An optional boolean
`magnetic_mask` must match nominal moments > 0.01 mu_B. Inactive markers require
exactly zero nominal moment and direction, retain their geometry and stay zero.

At a SIB midpoint the direction array may be nonunit: m = fixed_nominal_mu *
vector. Neither adapter nor `SpinExtension.copy()` renormalizes this state.
The DMI reference extends its stated bilinear Hamiltonian off the sphere;
the eager path differentiates the original HOTPP energy at that raw m. These
continuations need not agree even for models fitting the same static labels.

With the TorchScript `MiaoForceModel(..., spin=True)` interface, `SPIN_TORQUES`
requests the direction derivative. An explicit `MAGNETIC_FORCES` request returns
the full raw-moment derivative, including after direction and geometry requests.
Spin-enabled TorchScript calls run with JIT optimization disabled for this
gradient consistency.

The [bounded example](../examples/spin/dmi-soc-sib/README.md) uses the same
SIB with dt = 0.001 ps, alpha = 0.1, T = 0 K and four steps for either path.
State/integration and results are FP64; the eager model is FP32 without
autocast. B in Tesla is F_m / mu_B_eV_per_T, not the eV-valued SPIN_TORQUES.
`python -m tools.validate_spin_fields --help` describes the external loaded-model
factory and ASE full-label inputs. It reports reference/label parity, original
FP32 model parity, an independent ASE/FP64 comparison, fitting errors and short
SIB finiteness separately. It does not train or run a production trajectory.

### Context

`SimulationContext` stores thermodynamic targets and constraints. Pressure and
stress inputs may be supplied in `bar`, `GPa`, or `eV/A^3`; internally PyDyn
uses `eV/A^3`.

```python
from pydyn import SimulationContext, TargetStress
from pydyn.constraints import RemoveCOMMomentum

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 1.0, "y": -1.0}, unit="GPa"),
    constraints=[RemoveCOMMomentum()],
)
```

The resolved context computes particle thermal degrees of freedom after
constraints. This matters for temperature and Nose-Hoover thermostat masses.

### Force Evaluation

PyDyn routes force properties through `ForceEvaluator`. A single force model can
provide all properties:

```python
from pydyn import ForceEvaluator
from pydyn.forces.emt_force import EMTForceModel

force_evaluator = ForceEvaluator.from_model(EMTForceModel())
```

For new models, we recommend subclassing `ForceModel`, which reserves
`self.state` for its input snapshot. For ordinary evaluation you can also
supply a plain Python object with `compute()` and a `results` dictionary.
Implement `invalidate_results()` to clear private caches on external edits.
For a model without this method, `sim.invalidate_caches()` clears `results`
and preserves other fields such as an electronic state label in `self.state`.

More advanced setups can route different properties to different providers via
`ForceRegistry`, for example atomic forces from an ML potential and spin torques
from a magnetic model. Canonical property names live in
[`pydyn/forces/properties.py`](../pydyn/forces/properties.py).

`LinearCombinationForceModel` and `ForceRegistry` now reject instances of
`ForceEvaluator` or its subclasses as providers. This applies to components,
`default_model` (including reassignment), `mapping` values, `register()`,
`ForceRegistry.from_model()` and `ForceEvaluator.from_model()`.
Each operator can still use its own evaluator. `BiasedForceEvaluator(base, bias)`
and `BeadForceEvaluator` still accept a physical evaluator as their first argument.

When you request named properties, explicit registrations take precedence over
the default model. To compute several properties together, register the same
instance for each one. Two instances that compare equal still receive separate
requests and cache invalidations. After changing a prepared simulation's
registrations, call `sim.prepare()` again.

`ForceEvaluator.compute()` and `compute_fresh()` return borrowed values.
Copy arrays you want to keep before another evaluation, input change or
invalidation. You can request forces from A and energy from a sum containing
A together. If you supply A, keep its forces valid when the sum calls A for
energy. Reusing a live force slot for another quantity can silently change
the result. See the [provider contract](developer_manual.md#force-property-protocol).

Only load HotPP model files from a trusted source: the optimized loader uses
Python object deserialization (`torch.load(weights_only=False)`). A checksum
can establish file identity, but does not make an untrusted model safe.

The default `HeisenbergForceModel` neighbor search uses Python pair loops with
O(N²) work and GPU scalar synchronization; use it for small smoke tests.
For larger systems, supply `VerletCudaNeighborList`, or `SmallCellNeighborList`
for periodic cells requiring explicit image enumeration, subject to each
backend's geometry requirements.

### Ensembles

An ensemble advances a `State` by one time step. Common choices:

- `VelocityVerlet`: NVE-like atomic dynamics.
- `NVTNoseHoover`: atomic NVT with a Nose-Hoover chain thermostat.
- `MTTKNPT`: LAMMPS-style directional NPT with selected cell components.
- `MTTKNPH`: classical MTK pressure control with a Nosé–Hoover chain on the piston and freely evolving particle temperature.
- `SpinLLG`: spin dynamics through LLG.

The `Simulation` driver owns initialization, stepping, time, step count, and
observer notification:

```python
from pydyn import SimulationContext
from pydyn.dynamics import Simulation, NVTNoseHoover, MaxwellBoltzmannDistribution

ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator)
sim = Simulation(
    state=state,
    context=SimulationContext(target_temp=300.0),
    dt=0.001,
    initializer=[MaxwellBoltzmannDistribution(300.0)],
    ensemble=ensemble,
    execution_scope="single_gpu",
)
sim.run(10000)
sim.finalize()
```

`MaxwellBoltzmannDistribution` requires a finite, strictly positive temperature;
only `target_temp=None` falls back to the context. Zero, negative, nonfinite,
Boolean and string values are rejected before momenta are changed. It rescales
all `3N` sampled momentum components to `1.5 N kB T`; `Simulation` subsequently
applies constraints. With `RemoveCOMMomentum`, individual projected samples
need not have exactly the target temperature, but the ensemble mean does.
Using the reduced DOF before that projection would lower the mean temperature.

`NVTBerendsen` requires finite positive `t_tau` and target temperature. Its
per-step momentum scale is bounded to `[0.9, 1.1]`, including strong cooling
steps; this bound is applied before taking the square root.

To replay a fresh stochastic run, set `cp.random.seed(seed)` on the simulation
device before initialization and keep the same software and draw order at startup.
Atomic momentum initialization uses CuPy's global stream. Each SIB operator
draws its first noise sample and a seed from that stream, then draws subsequent
LLG noise from its own generator. A complete checkpoint restores this generator.
The same seed can give different trajectories in versions that used the global
stream for every noise sample.

### Minimization

Minimization uses degree-of-freedom adapters instead of ensembles. Choose the
active variables explicitly:

- `AtomDOF`: atomic positions.
- `CellDOF`: cell vectors.
- `SpinDOF`: spin directions.
- `CompositeDOF`: multiple adapters in one optimization.

```python
from pydyn import AtomDOF, CellDOF, CompositeDOF, FIRE, Minimization

dof = CompositeDOF(state, [AtomDOF(state), CellDOF(state)])
optimizer = FIRE(dt_start=0.005, dt_max=0.05)
driver = Minimization(dof, optimizer, force_evaluator, context)
driver.run(max_steps=2000, fmax=0.01)
```

See [atomic-fire](../examples/minimize/atomic-fire/README.md) and
[spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md).

## Directional NPT

`MTTKNPT` and `SpinMTTKNPT` require a right-handed cell with a finite,
positive `det(state.box)`. Exchanging two rows of an 8 Å cubic cell gives
a determinant of −512 Å³ and a physical volume of 512 Å³. Initialization,
public `run()` and direct `step()` raise `ValueError` for this cell,
including when resuming with an existing piston.

NPT uses LAMMPS-style component names for stress in the laboratory Cartesian frame.

- normal components: `x`, `y`, `z`
- shear components: `xy`, `xz`, `yz`
- coupling modes: `none`, `xy`, `xz`, `yz`, `xyz`

In classical `MTTKNPT` and `MTTKNPH`, the piston thermostat counts independent
cell motions. With only `x`, `y`, and `z` active, `couple="xy"` gives **two**
piston degrees of freedom. The x and y lengths share one fractional rate of
change and z has its own. For the same axes, `couple="none"` gives three and
`couple="xyz"` gives one. Each active shear adds one. For comparison, the
LAMMPS 22 Jul 2025 Update 4 piston thermostat counts three for this 3D
`couple xy` case. [LAMMPS implementation](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/fix_nh.cpp#L1857-L1876)

With `couple="xy"`, give x and y the same target pressure at every step.
Their instantaneous measured pressures can differ. If custom schedules first
give different targets during a run, PyDyn raises `ValueError` before advancing
that step. The clock, particles and piston stay at the last completed step.
Use `couple="none"` for independent x and y targets.

For NPT or NPH, call `update_target_stress` between steps to change selected
components. Suppose a slab has independent targets of 1 GPa on x and −0.5 GPa
on y. This update ramps x to 5 GPa over the next 0.1 ps.

```python
from pydyn import LinearRamp

ramp = LinearRamp(1.0, 5.0, sim.time, sim.time + 0.1)
sim.context.update_target_stress({"x": ramp}, unit="GPa")
```

The update takes effect on the next step. The y target stays at −0.5 GPa.
If y already has a ramp, it continues on the original simulation clock.
`unit` applies only to the supplied components. With `couple="xy"`, pass
`{"x": ramp, "y": ramp}` to ramp the coupled axes together.

Assigning `sim.context.target_stress = TargetStress({"x": 1.0, "y": 1.0}, unit="GPa")`
replaces the entire target. Include every controlled component when replacing
it. A missing target raises `ValueError` before the next step changes state.
A new constant target uses the cell at the start of that step as its reference.
Particle and piston momenta and thermostat chains continue from their current values. A change
confined to the uncontrolled z target leaves the pressure stage intact.
If a pressure change releases an `auto` or `device` plan, integration continues
with ordinary stepping. An explicit `checked` plan is rebuilt for the new
pressure stage. Calling `sim.prepare(backend="device")` immediately
after setting the target binds the new load to the current cell before
preparing device execution. The simulation clock stays at the step boundary.

Changing only the unit, for example from 0.3 GPa to 3000 bar, keeps the
original external-work reference. A new driver can also continue a copied
`State` using the equivalent pressure. After conversion to eV/Å³, each
controlled target can differ from its saved value by up to two steps between
adjacent double-precision numbers. Both NPT and NPH use this tolerance.
A larger difference starts a new stage in a running driver and raises
`ValueError` before a new driver writes to the copied state.

For a three-dimensional slab with pressure control only on x and y, the cell
height stays fixed. Both classical NPT and NPH apply the barostat's MTK
momentum correction only to x and y. Atoms can move along z under interatomic
forces, and in NPT the particle thermostat also acts on their z momenta.
LAMMPS 22 Jul 2025 Update 4 (`fix npt` and `fix nph`, `mtk yes`) applies
its barostat correction to all three velocity components in this slab setup.
Expect the out-of-plane velocities to evolve differently across the two engines.
[LAMMPS velocity update](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/fix_nh.cpp#L1938-L1962)

Hydrostatic 3D NPT:

```python
from pydyn import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant(
        {"x": 1.0, "y": 1.0, "z": 1.0},
        unit="GPa",
    ),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig.iso(p_tau=1.0),
    force_evaluator=force_evaluator,
)
```

2D in-plane NPT with fixed vacuum:

```python
context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 2.0, "y": -2.0}, unit="GPa"),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig(("x", "y"), "none", p_tau=0.5),
    force_evaluator=force_evaluator,
)
```

Examples:

- [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md)
- [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md)

For slab systems, reported pressure is still normalized by the full 3D cell
volume, including the vacuum region.

## Classical NPH

Use `MTTKNPH` to apply an external stress while the particle temperature evolves
freely. This example starts from the momenta in `state` and applies +1 GPa to a
right-handed, fully periodic cell. The 300 K reference sets the piston and chain
masses. Particles may start at rest. NPH uses the cell stored in `state`.
To import a left-handed cell from ASE for this simulation, pass
`right_handed=True` to `State.from_atoms`. Cell reduction alone preserves handedness.

```python
from pydyn import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPH, Simulation

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant(dict.fromkeys("xyz", 1.0), unit="GPa"),
)
ensemble = MTTKNPH(BarostatConfig.iso(p_tau=1.0), force_evaluator)
sim = Simulation(state, context, dt=0.0005, initializer=[], ensemble=ensemble)
sim.run(1)
enthalpy_eV = ensemble.get_conserved_energy(sim.state, sim.conditions)
```

For a slab periodic in the laboratory `xy` plane, use
`BarostatConfig(("x", "y"), "xy", p_tau=1.0)` with identical `x` and `y`
targets. PBC flags follow the cell rows. Rows pointing along `x, y, z`
with PBC `(True, True, False)` and the same rows ordered `y, z, x` with
PBC `(True, False, True)` therefore use the same pressure settings. The
two in-plane lengths scale by the same fraction and the cell height
measured perpendicular to the slab stays fixed.

A new piston needs a finite, positive reference temperature. It retains the
reference cell and target stress for static external work. To switch from NPH
to classical NPT with the same pressure settings, pass `sim.state.copy()` to
the new `Simulation`. NPT reuses the copied piston and its chain. A change
from `couple="xy"` to `couple="xz"` raises `ValueError` before the driver writes
to the copied state, even though both groups give two modes under three-axis
control. Older NPT pistons that used three modes for this partially coupled
case also need a fresh piston. A new driver resuming a copied piston checks
whether the controlled pressure is static or scheduled. For a static target,
it also checks the pressure values against the saved reference. A mismatch
raises `ValueError` before initialization writes to the copy.
To start with a fresh piston, copy the state, call
`state_copy.remove_extension("mttk_barostat")`, and construct a new simulation.
NPH can create a piston during initialization. If the piston is removed from
an initialized simulation, the next step
raises an error before step hooks or operators update the particles or cell.

The default NPT and NPH pistons both have three physical Nosé–Hoover chain
links. Switching from NPT to NPH with a copied state preserves the evolved
chain when its length matches. If the source NPT used a two- or four-link
piston chain, the default NPH raises `ValueError` before initialization writes.

For static stress on the controlled components and static piston temperature,
`get_conserved_energy` reports the extended enthalpy in eV, with external work
measured from the reference cell. Compare enthalpy drift within each static
stage, using that stage's initial enthalpy.
For an x/y-controlled slab, omitting the z target, setting it to a constant,
or supplying a z ramp gives the same trajectory and extended enthalpy. If a
controlled stress or the piston temperature varies with time, the method returns `None`.

## Fixed-cell path-integral MD

Use `PIMDNVE` for Hamiltonian ring-polymer dynamics or `PIMDNVT` for PILE-L
temperature control. Both use the ordinary `Simulation` driver. The example
initializes four beads at 300 K in a periodic copper cell with a single root
seed. It reports the centroid-virial kinetic energy and bead-averaged potential
energy in eV.

```python
from ase.build import bulk
from pydyn import (
    EMTForceModel, FORCES, ForceEvaluator, POTENTIAL_ENERGY,
    RingPolymerExtension, SimulationContext, State, VIRIAL,
)
from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, RingPolymerInitializer, Simulation

state = State().from_atoms(bulk("Cu", cubic=True))
state.register_extension(RingPolymerExtension(P=4))
forces = BeadForceEvaluator(
    ForceEvaluator.from_model(EMTForceModel()), (FORCES, POTENTIAL_ENERGY, VIRIAL)
)
ensemble = PIMDNVT(forces, tau=0.1, kind="cayley")
sim = Simulation(
    state, SimulationContext(target_temp=300.0), dt=0.00025,
    initializer=[RingPolymerInitializer()],
    ensemble=ensemble, trajectory_seed=2026,
)
sim.run(4)
values = ensemble.get_estimators(state, sim.conditions)
print(values["K_cv"], values["PE"])
```

For NVE, construct `PIMDNVE(forces, kind="cayley")` and retain the target
temperature. It sets the ring spring frequencies. The default `kind="exact"`
uses harmonic normal-mode rotations. Cayley uses one full-step rotation for
the internal modes. At one bead the springs vanish and NVE reduces to velocity
Verlet. In NVT, `tau` is the centroid damping time in ps.

The optional nonnegative integer `trajectory_seed` supplies separate random
streams for ring-polymer initialization and active PILE-L thermostats. To
repeat a trajectory, build fresh simulation components with the same inputs,
root seed and array backend. An explicit initializer `rng` or thermostat
`seed` or `rng` takes precedence for that component. With default settings on
CUDA, the initializer draws from CuPy's global stream and each PILE-L operator
draws its generator's seed from that stream. The operator owns the subsequent
draws, so trajectories can differ from older global-stream runs with the same seed.

Bead coordinates and momenta have shape `(P, state.local.n_owned, 3)`.
Store each atom's ring in a common unwrapped image. The public
`state.local.r` and `state.local.p` are the means over beads. The initializer
samples internal modes and momenta at the requested temperature.
Use `Thermal(sim).kinetic_energy` for the physical kinetic
estimator and `Thermal(sim).centroid_kinetic_energy` for the instantaneous
energy of the centroid momenta. Check convergence in bead count and timestep
for the observable of interest. Full estimator output also includes
`K_prim`, `K_vir`, `V_spring`, `p_prim`, `p_cv` and `stress_cv`.
Pressure and stress are in GPa and require a positive volume.

With `RemoveCOMMomentum`, both pressure estimators report mechanical pressure
in the center-of-mass frame. At one bead, `p_cv` equals the classical virial
pressure computed from that frame's momenta and forces. The primitive estimator
`p_prim` subtracts one `kB*T/V` for the whole system at any bead count, where
`T` is the target temperature. The two estimators agree in the canonical
average and can fluctuate differently from frame to frame. For a finite,
translationally invariant periodic system, add `kB*T/V` to this average to
obtain the equation-of-state pressure including free center-of-mass translation.

The scalar route evaluates the physical potential on each bead. Eligible
providers may evaluate independent bead graphs in a batch. Each bead checks
its own geometry against the neighbor candidates, including when the usual
safety checks run less often or are disabled. For non-spin HotPP TorchScript, set `bead_batch_size` on
`MiaoForceModel` (default 1). Batching requires a full directed list and an
atomic-number export that accepts independent graphs. The optional
`bead_batch_max_edges` caps the directed edges per forward.

Atomic trajectory frames contain the centroid. To continue with all beads, use the
[complete checkpoint](#save-and-resume-a-complete-run).

### Fixed-cell centroid umbrella sampling

Wrap a physical `BeadForceEvaluator` in `CentroidBiasBeadEvaluator` and give
it to `PIMDNVT`. The wrapper averages each atom's continuous bead positions,
then evaluates a static harmonic window on that geometry. For center `target`
and strength `kappa`, the effective bias is `U_bias = V = 0.5*kappa*(CV-target)**2`.
The ring Hamiltonian gains `P*V`, and all beads receive the same Cartesian bias
force `-grad(V)`. The generic wrapper and Cartesian `HarmonicUmbrella` can run
without Torch. `MolecularCount` and `CoordinationRestraint` use eager Torch on CPU.

The example's `MolecularCount` uses a directed neighbor list rebuilt at the
current centroid and applies the minimum image along the periodic cell axes.
Each atom's coordination `n_i` is the sum of its neighbors' cubic switch
weights. The switch goes from 1 to 0 between `d0` and `dmax`, both in Å.
The CV is `sum_i w(n_i)`, where the Gaussian-smoothed interval weight is
`w(n) = 0.5*(erf((n-lower)/(sqrt(2)*width)) - erf((n-upper)/(sqrt(2)*width)))`
with `lower=0.8`, `upper=1.2` and `width=0.2*(upper-lower)` by default.
The CV and `target` are dimensionless counts and `kappa` is in eV/count².
`normalize=True` reports the mean weight per atom and changes the scale of the window.

Register `ColvarLogger` via `sim.attach`. The interval counts completed steps.
`PE` is the mean physical bead potential in eV. `U_bias` and `CV` are separate
fields in `ensemble.get_estimators(state, sim.conditions)` when the physical
evaluator supplies energies and virials. Use `biased.last_evaluation(sim.state)`
to read those scalars from the evaluated frame without requesting forces, as
the logger does. The PLUMED-style COLVAR fields are `time` in ps, `cnb` in
count units and `umb.bias` in kJ/mol. PyDyn uses eV internally.

Run the [single-window H₂ example](../examples/dynamics/pimd-coordination-umbrella/README.md)
to set the center, strength and reporting interval. Use `--kappa` in eV/count²
or `--sigma` in count units to derive `kappa = kB*T/sigma**2`.
`PIMDMTKNPT` and `PIMDMTKNPH` reject the centroid umbrella before propagation.
Start a fresh simulation and COLVAR file for each window. BZP, variable-cell
umbrellas, dynamic biasing and multi-window analysis are deferred. Continue a
supported fixed-cell umbrella with the [complete checkpoint](#save-and-resume-a-complete-run).

## Variable-cell path-integral MD

`PIMDMTKNPT` uses PILE-L for the beads and an MTK piston with a Nosé–Hoover chain for the
cell. Supply bead forces, potential energies and virials. This four-bead copper example
applies 1 GPa hydrostatic compression. Both damping times and the timestep are in ps.

```python
from ase.build import bulk
from pydyn import (
    EMTForceModel, FORCES, ForceEvaluator, POTENTIAL_ENERGY, RingPolymerExtension,
    SimulationContext, State, TargetStress, VIRIAL,
)
from pydyn.dynamics import (
    BarostatConfig, BeadForceEvaluator, PIMDMTKNPT, RingPolymerInitializer, Simulation,
)

state = State().from_atoms(bulk("Cu", cubic=True))
state.register_extension(RingPolymerExtension(P=4))
forces = BeadForceEvaluator(
    ForceEvaluator.from_model(EMTForceModel()), (FORCES, POTENTIAL_ENERGY, VIRIAL)
)
pressure = TargetStress.constant({"x": 1.0, "y": 1.0, "z": 1.0}, unit="GPa")
ensemble = PIMDMTKNPT(forces, BarostatConfig.iso(p_tau=1.0),
                      tau_t=0.1, kind="cayley")
sim = Simulation(
    state, SimulationContext(target_temp=300.0, target_stress=pressure), dt=0.00025,
    initializer=[RingPolymerInitializer()],
    ensemble=ensemble, trajectory_seed=2026,
)
sim.run(4)
print(ensemble.get_pressure(state, sim.conditions), float(state.volume))  # GPa, Å³
```

Pressure is positive in compression. The piston uses the centroid-virial stress.
`get_pressure` returns one third of its trace in GPa. The cell deforms the centroid of each
atom's ring. Internal modes evolve under the physical forces, ring springs and PILE-L.
`get_conserved_energy` returns `None` because the heat exchanged with PILE-L is untracked.

For an xy-periodic slab use `BarostatConfig(("x", "y"), couple="xy", p_tau=1.0)` with equal
x and y targets. To also impose in-plane shear, include `"xy"` in the components and the
target stress. Slab pressures use the full three-dimensional volume, including vacuum. The
cell must be right-handed and its periodic vectors must span every controlled Cartesian
axis. Use unconstrained particle momenta for this ensemble.

Each component has inertia `P * N * kB * T_ref * p_tau**2`, with `P` beads, `N` atoms and
the physical reference temperature in K. A populated ring supplies `T_ref` when set.
Otherwise the piston uses the initial bath reference. Changing the bath target during a run
preserves this inertia. When switching between classical and ring-polymer pressure control
on an in-memory `State.copy()`, remove the old `mttk_barostat` extension from the copy to
initialize a fresh piston.

When registering only `RingPolymerExtension(P=4)`, include a `RingPolymerInitializer` in
`sim.initializer`. If the preflight check finds missing bead arrays with an empty initializer
list, append the initializer and call `sim.initialize()` again on the same simulation. A state with populated bead
coordinates and momenta can start directly. To resample a copy while keeping its piston,
use the bound reference temperature. The initializer uses its explicit `target_temp`
when supplied and otherwise takes the current bath target.

### Isenthalpic pressure control

`PIMDMTKNPH` keeps the same MTK cell flow and Nosé–Hoover piston chain while the
bead momenta evolve without PILE-L. The target temperature sets the ring spring
frequencies and the piston bath. Both `kind="exact"` (the default) and `kind="cayley"`
are available. Use the initial copper setup above through the definition of `pressure`
to start an NPH run.
In NVE and MTK NPH, the root seed controls ring-polymer initialization alone.

```python
from pydyn.dynamics import PIMDMTKNPH

ensemble = PIMDMTKNPH(forces, BarostatConfig.iso(p_tau=1.0), kind="cayley")
sim = Simulation(
    state, SimulationContext(target_temp=300.0, target_stress=pressure), dt=0.00025,
    initializer=[RingPolymerInitializer()],
    ensemble=ensemble, trajectory_seed=2026,
)
sim.run(4)
print(ensemble.get_conserved_energy(sim.state, sim.conditions))  # eV
```

For static temperature and controlled stress, the extended enthalpy is the
ring-polymer Hamiltonian divided by the bead count, plus piston kinetic energy,
piston chain energy and external work relative to the reference cell. A time-dependent
temperature or controlled stress target makes `get_conserved_energy` return `None`.
A schedule on an uncontrolled axis leaves the extended enthalpy
available. BZP pressure control is deferred. For PIMD NPT/NPH continuation, use
the [complete checkpoint](#save-and-resume-a-complete-run).

## Magnetic Monte Carlo

PyDyn provides a standalone Metropolis Monte Carlo driver and an updater that
can be embedded in `Simulation`. Version 0.1 changes magnetic degrees of
freedom only; atomic positions, momenta, species, cell, and atom count are
fixed.

Build the sampler from a move, energy adapter, target distribution, and seed:

```python
from pydyn import MonteCarlo, SimulationContext
from pydyn.forces import ForceEvaluator, MAGNETIC_ENERGY
from pydyn.mc import (
    CanonicalTarget,
    CartesianSpinMove,
    ForceEvaluatorEnergy,
    MetropolisSampler,
)

evaluator = ForceEvaluator.from_model(model)
sampler = MetropolisSampler(
    moves=[CartesianSpinMove(width=0.25)],
    energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
    target=CanonicalTarget(),
    seed=20260904,
)
mc = MonteCarlo(
    state=state,
    context=SimulationContext(target_temp=500.0),
    sampler=sampler,
)
mc.run(1000)
print(mc.step_count, mc.attempt_count, mc.acceptance_rate)
```

`CartesianSpinMove` adds a symmetric three-dimensional Gaussian displacement
and can change both direction and length. `SpinRotationMove(theta_max=...)`
draws uniformly from a spherical cap and preserves each selected site's
length. Both require active sites in `CanonicalSpinExtension`, leave spin
momenta unchanged, and use only the sampler-injected random generator.

If you load another initial spin configuration on the same lattice after
`mc.initialize()` and before the first attempt, keep inactive spin and spin
momentum rows zero. After loading, call
`sampler.synchronize(mc.state, mc.conditions)` to refresh the energy and
active sites, even when you wrote into existing arrays with `cupy.copyto`.
This preserves the random stream and the sweep size set at initialization.

One attempt is one proposal and acceptance decision. One sweep contains the
configured `attempts_per_sweep`; by default, the magnetic moves request one
attempt per active site. Neither attempts nor sweeps represent physical time.
The canonical target requires a finite, strictly positive static temperature.

The attempt-indexed random stream makes a chain reproducible from its initial
state, seed, move schedule, and move parameters. Save the physical `State`
together with `sampler.state_dict()`. Restore into a matching sampler with:

```python
sampler.load_state_dict(saved_sampler, restored_state, resolved_conditions)
```

Loading verifies the version, move names, normalized weights, move
configuration, counters, and restored state's current energy before the chain
continues. These methods export and load sampler state in memory. To save a
complete supported MC run to disk, use the driver's
[complete checkpoint](#save-and-resume-a-complete-run).

When the sampler is embedded in a `Simulation`, MD steps between MC updates
leave the sampler's cached energy stale, so a plain `sampler.state_dict()`
snapshot can fail the restore-time energy check. Save embedded checkpoints
through the updater, which refreshes the cached energy against the current
state before serializing:

```python
saved_sampler = updater.state_dict(simulation.state, simulation.conditions)
updater.load_state_dict(saved_sampler, restored_state, resolved_conditions)
```

The updater snapshot is versioned and records the cadence (`interval`,
`attempts`) next to the nested sampler state; restoring into an updater with
a different cadence is rejected. The nested sampler snapshot is available as
`saved_sampler["sampler"]` for direct `MetropolisSampler.load_state_dict`
use. Equivalently, pass the state and conditions to
`sampler.state_dict(simulation.state, simulation.conditions)`. The physical
clock (`step_count`, `time`) and the thermostat state live in the MD
checkpoint, not in the sampler snapshot.

For hybrid dynamics, add a step-boundary updater:

```python
from pydyn import MonteCarloUpdater
from pydyn.dynamics import Simulation

simulation = Simulation(
    state=state,
    context=context,
    dt=0.001,
    initializer=initializers,
    ensemble=ensemble,
    updaters=[
        MonteCarloUpdater(sampler=sampler, interval=100, attempts=64)
    ],
    observers=observers,
)
```

After propagation the updater checks `candidate.step` and synchronizes the
sampler energy with the MD-modified state on due steps. MC attempts leave
`Simulation.time` and `Simulation.step_count` unchanged. The next force
evaluation and the observers see accepted spin changes.

The correctness fallback recomputes total energy for every trial. A force
provider may supply an exact local `delta_energy`, as
`LandauHeisenbergForceModel` does for a single canonical spin, but local
differences are optional. Generic ML potentials can therefore be correct but
slow. There is no automatic step-size adaptation, cluster sampling, atomic
move, species exchange, volume move, semi-grand, GCMC, or NPT MC in this
version.

See [mc-landau-heisenberg](../examples/spin/mc-landau-heisenberg/README.md) and
[tspin-mc-hybrid](../examples/spin/tspin-mc-hybrid/README.md). The former
reports block standard errors and a multi-seed MC/TSPIN configurational
comparison; the latter keeps MD physical time separate from MC attempts.

## Observers And Outputs

Observer `interval` must be a positive integer. Boolean and floating-point
values are rejected at construction.

Observers receive either a `Simulation` or a `Minimization` driver.

Common observers:

- `TableLogger`: tab-separated scalar log file.
- `ConsoleLogger`: scalar log to stdout.
- `HistoryRecorder`: in-memory scalar history for diagnostics and tests.
- `StateValidator` raises on NaN or Inf. Its `fields` are attribute paths
  relative to `sim.state`, with defaults `("local.r", "local.p", "box")`.
  Use these paths when selecting fields explicitly.
- `TrajectoryWriter`: append atomic configurations to an ASE-supported file.
- `CheckpointWriter`: overwrite a single-frame checkpoint.

Example:

```python
from pydyn import TableLogger, TrajectoryWriter, StateValidator

observers = [
    StateValidator(fields=("local.r", "local.p", "box"), interval=1),
    TableLogger(
        "outputs/log.txt",
        {
            "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
            "conserveE": lambda sim: sim.ensemble.get_conserved_energy(
                sim.state, sim.conditions
            ),
        },
        interval=100,
    ),
    TrajectoryWriter("outputs/trajectory.xyz", interval=1000),
]
```

## Units

PyDyn keeps one internal convention and converts at boundaries.

| Quantity | Internal Unit |
| --- | --- |
| length | Angstrom |
| time | ps |
| energy | eV |
| mass | amu |
| momentum | `amu * Angstrom / ps` |
| force | `eV / Angstrom` |
| virial | eV |
| pressure/stress | `eV / Angstrom^3` |
| temperature | K |

Use `TargetStress(..., unit="GPa")` or `TargetStress(..., unit="bar")` at the
input boundary when convenient.

## Troubleshooting

- `ImportError` for the CUDA neighbor extension: run
  `python setup.py build_ext --inplace`.
- CuPy cannot find CUDA: install exactly one CuPy package matching the local
  CUDA runtime, for example `cupy-cuda12x` for CUDA 12.x. PyDyn expects CuPy
  arrays during runtime and does not fall back to NumPy.
- NPT rejects a component: the corresponding axis must be periodic. For a 2D
  slab with nonperiodic `z`, only use in-plane components such as `x`, `y`, and
  optionally `xy`.
- Reusing a `State` with a different thermostat or barostat configuration can
  raise a `ValueError`. Remove or recreate the relevant state extension before
  starting a physically different run.


## Native pyGAS sampling

Install the optional workflow dependencies with `pip install -e ".[sampling,cuda12]"`
in a matching Python 3.10+ CUDA environment. PyDyn's base package remains lightweight;
CV/model imports load Torch on demand. This branch bundles pyGAS main, with the exact
source commit in `pydyn/bias/upstream.json`; no sibling checkout is needed.

Define CVs and biases with `pydyn.bias.base` (the upstream Python procedure API).
`PyGASForceModel` accepts a Python `torch.nn.Module`, a `.pt`, a `.pt2`, or a manifest.
Python modules are privately copied, converted to FP64 and scripted in memory;
they do not require an intermediate model file. Export with
`pydyn.bias.base.artifact.export_model_bundle` for deployment. AOTI artifacts
retain their exact Torch/CUDA/C++ ABI/device/shape checks; failures never trigger
an implicit TorchScript fallback.

```python
from pydyn.bias import SamplingConfig, PyGASForceModel
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.neighbors.cuda_neighbor import CudaNeighborList

config = SamplingConfig(mode="static", atomic_numbers=tuple(map(int, atoms.numbers)),
                        cv_size=1, neighbor_rc=cutoff, max_neighbors=capacity)
bias = PyGASForceModel(cv_bias_model, config,
                      CudaNeighborList(len(atoms), capacity, cutoff), log_dir=log_dir)
evaluator = ForceEvaluator.from_model(LinearCombinationForceModel(
    {"physical": physical_model, "bias": bias}))
sim = Simulation(state, context, dt_ps, initializers,
                 VelocityVerlet(evaluator), hooks=[bias])
sim.run(steps)
```

The complete CLI example is `examples/nep_sampling.py`: NEP + a user-defined
mean-directed-neighbor-distance umbrella. Supply structure/model/library/output,
center (angstrom), stiffness (eV/angstrom^2), cutoff (angstrom), temperature (K),
dt (ps), max-neighbors and steps explicitly. This engineering CV has a hard
neighbor cutoff and is not a universal production CV. Physical and bias E/F/virial
are composed; every force consumer must route through the registered bias providers.

The example defaults to `--neighbor-mode shared`. Before initialization, bind
`SharedNeighborList.bind({"nep": physical_model, "sampling": bias}, skin=0.3)`
(import from `pydyn.neighbors`) to share one maximum-cutoff candidate graph.
Use `--neighbor-mode pydyn` or `gpumd` for independent-search comparisons.
Each consumer still validates its geometry and capacity.
The built-in sampling view performs those checks in the shared service. Set
`debug_neighbor_checks=True` on `PyGASForceModel` to also use the strict adapter
and runtime input checks when diagnosing a neighbor mismatch.

Supported modes are cvonly/static/metad/wtmetad/opes with standard NVE,
Nose-Hoover or Berendsen NVT and MTTK NPT. Specify deposit_interval for MetaD/WTMetaD;
OPES pace and parameters belong to the model. Use full PBC, CUDA FP64 geometry,
right-handed cells with heights > 2 * bias cutoff, and at most momentum-only COM
constraints. Legacy `CudaNeighborList` searches in FP32; shared PyDyn Verlet
geometry uses FP64, while native NEP retains its own mixed precision.
Optimized Verlet, spin, embedded MC, stochastic restart, multiple walkers and
native FFS/path stopping are not part of this adapter; monitor construction/export
and GPUMD FFS/path workflows remain available in the bundled upstream tools.

Use the [driver NPZ](#save-and-resume-a-complete-run) for biased MD.
Schedule `sim.checkpoint_every(100, "latest.npz")` before running or call
`sim.save_checkpoint("latest.npz")` between completed steps. The driver
publishes periodic saves after required output and deferred checks. It
saves the committed bias history and the force packet for the next update.
`GASCVlog.txt` keeps bias/CV/mean-force columns;
`GASCVsteps.txt` supplies their step numbers. Hills alone are not a complete restart.

`pydyn-sampling gui` (or `python -m pydyn.bias gui`) launches the bundled graph
editor. The same CLI provides `reweight`, `opes-reweight`, and `opes-flooding`.
The graph editor builds and exports models; execute PyDyn with the Python API above.
Use explicit workspace/output paths, keeping runs under ignored `workspace/<task>/`.
Repository agent workflows live in `agents/skills`: start native MD with
`pydyn-sampling`, model/export/analysis with `pygas-workflow`, and GPUMD deployment
with `gpumd-gpu-sampling-wsl`. Their scripts and templates use the bundled namespace.

### Paired sampling-neighbor short benchmark

Run `python -m tools.benchmark_sampling_pairs --help` from a source checkout on a GPU compute node. The tool compares the current candidate-pairs path with the frozen pre-optimization filtered path in independent processes; it does not add a production neighbor-mode option. Supply your structure, NEP library/potential, saved CV artifact and a JSON object of `SamplingConfig` fields. Atom order is taken from the structure and checked against `atomic_numbers` when provided. The engineering alternative is `--gan-repeat 3 --umbrella 2.0 0.2` instead of `--structure` and `--cv-model`; it requires a Ga/N potential, static mode and one CV, and does not reproduce a production workload.

Use `--comparison geometry` to compare the fused sampling lifecycle guard with its frozen `512adb8` implementation; both paths use candidate pairs. The default `--comparison pairs` continues to compare filtered versus candidate pairs. Each report names its comparison, and the geometry diagnostic measures exact coordinate/cell checks separately from snapshot copying.

```bash
python -m tools.benchmark_sampling_pairs --structure structure.xyz --model nep.txt --library build/nep/libpydyn_nep.so --cv-model bias.pt --sampling-config sampling.json --temperature 300 --dt 0.001 --ensemble npt --t-tau 0.1 --p-tau 1.0 --pressure 0 --skin 0.3 --output benchmarks/pairs-comparison
```

Times and damping constants are in ps, pressure in GPa, temperature in K, and skin/cutoff in angstrom. For a static one-CV model, `sampling.json` can contain `{"mode":"static","cv_size":1,"neighbor_rc":3.0,"max_neighbors":64,"log_interval":100}`; scientific settings must match the actual model. For MetaD/WTMetaD supply `deposit_interval` and enough `history_capacity` for warmup plus measurement; OPES capacities and model parameters must match the artifact. Velocities are generated deterministically from `--seed` and the requested temperature, with COM momentum removed; structure velocities are not used.

Defaults are 20 warmup steps, 200 measured steps and five paired repetitions. The output directory must be new. Sampling file output is disabled unless `--write-logs` is supplied; then the configured log interval applies. Full-step acceptance uses uninstrumented block wall time. Separate diagnostic runs report inclusive/exclusive wall stages, actual candidate-CSR calls, per-step p95 and probe overhead. Diagnostic p95 includes synchronization overhead. Memory fields distinguish sampled device usage, CuPy pools and Torch allocations; they are not an exact per-process total peak. Raw results, identities and background GPU load stay under the ignored output directory. This tool compares PyDyn paths, not standalone GPUMD full-step performance.

`Simulation.prepare(backend="device")` explicitly selects the experimental resident backend. `backend="auto"` keeps the existing prepared execution path. The optional `_native_device` extension links LibTorch from the active Python Torch environment; build `pydyn/dynamics/native` with `-DPYDYN_WITH_TORCH=ON`, the active `Python_EXECUTABLE`, and the target `CUDA_ARCHES`. Rebuild the NEP bridge for candidate ABI version 1. Missing optional extensions retain a reported fallback; installed incompatible binaries are errors. Reports distinguish `resident`, `hybrid`, and `fallback`, and list native segments, Python/readback boundaries, buffers and preparation time.

The native loop supports standard normal MTTK NPT, contiguous FP64 state, full PBC, shared neighbors and original pyGAS `pairs_v1` TorchScript artifacts in static mode, with the configured CV dimension. Load the same original `.pt` used by GPUMD; no model re-export, masked conversion or pyGAS upstream edit is required. PyDyn supplies DLPack-owned position/cell views and a zero-copy slice of valid pairs. C++ reads the edge count to size the Tensor, then calls the original forward/backward without replacing CV, bias or virial formulas. This model segment is dynamic and is not CUDA-graph captured. The verified CuPy 13.6 BLAS/LU restriction remains. Stateful deposition modes, compiled non-TorchScript artifacts, legacy masked artifacts and unsupported configurations retain explicit Python execution.

In device mode `sim.state` keeps its identity, but its arrays are live views of backend-owned storage. Save history with `.copy()` or `State.copy()`. Preparing, preparing again, or `prepare(False)` may rebind arrays; previously saved raw array references are not guaranteed to track current state. Public returns, callbacks and checkpoint boundaries expose valid state with stream dependencies. In-place numeric edits are supported there. Same-layout replacement arrays are imported and rebound at the next entry; normal continuous execution does not import state each step. Changes to shape, dtype, device, species, PBC, operator structure or frozen model/configuration require preparation again. Concurrent edits from other threads/streams are unsupported. Historical results and checkpoints retain independent storage.

Constant and linear temperature/pressure schedules are resolved inside the native loop. Temperature ramps retain the chain masses established from the reference temperature at time zero; each substep uses the current scheduled target. Callbacks registered with `attach` and recognized built-in observers return to Python at their intervals; unknown legacy observers remain per-step Python boundaries. Logs and callbacks preserve commit-before-observation ordering. A failed segment locks the trajectory without replaying a reference step. `prepare(False)` publishes and detaches state before clearing the plan. Graphs, pointers and buffers never enter checkpoints; restore the same model artifact and prepare again. This backend remains explicit and experimental; benchmark complete steps before claiming a throughput improvement.

Reported `buffer_bytes` counts resident CuPy storage and captured CuPy pools only. Torch graph pools, candidate graphs, NEP and driver allocations are excluded; measure peak memory separately.

For native-loop benchmarks, `tools.benchmark_native_execution` additionally accepts `--stepwise` and `--observer-interval N` to measure public-entry and built-in scalar-history handoff costs in separate runs. Fixed-capacity masking can increase model arithmetic and memory despite reducing submissions; resident execution is not a throughput guarantee.

Model-specific umbrella CUDA kernels and recognition have been removed from the MD backend. Existing masked artifacts remain readable through the Python compatibility path; they are never silently converted to original models. Compare engines using the identical original model file and matching LibTorch builds; report model execution and MD/input-handoff costs separately.

### Composable pointwise CUDA compilation

`Simulation.prepare()` now lowers supported operators from `ensemble.op_list` into FP64 CUDA regions. The order and time coefficient of each operator remain authoritative; compilation does not require a named ensemble or a fixed splitting sequence. Original base `PositionOp` and supported `MomentumOp` implementations can participate. To describe a custom component-local update once for both standalone and fused execution:

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp

damping = PointwiseOp(PointwiseProgram((
    Store("p", field("p") * exp(-0.2 * timestep())),
)), label="Example damping")
# Insert damping into ensemble.op_list with the desired time coefficient.
report = sim.prepare()
for region in report["operator_compilation"]:
    print(region["operator_indices"], region["kind"], region["reason"])
```

This damping expression illustrates composition; it is not an equilibrium thermostat. `field("r")` and `field("p")` denote the current Cartesian component, and `field("m")` its atom's mass. Stores execute in order and can update `r` or `p`. Expressions support arithmetic, `exp`, `expm1`, `sqrt` and explicit `fma`. There are no cross-atom accesses or implicit Python tracing. Programs are immutable; replacing a program or changing the operator structure requires preparing again. Standalone `PointwiseOp` requires nonaliasing contiguous FP64 CuPy arrays on the current device.

Reports include generated CUDA source and a hash for each kernel, along with preserved boundaries. Force requests, geometry notifications, unsupported operators and code-size limits split regions. Reductions, NEP, original pyGAS models and Python callbacks retain their existing execution paths. These pointwise regions use the prepared dispatcher; explicit device preparation can instead lower supported NPT compositions to the native operator program described below. Neither coverage nor kernel count alone establishes complete-step acceleration. `prepare(False)` clears the prepared plan. A runnable independent-versus-fused example is [operator-compiler/run.py](../examples/dynamics/operator-compiler/run.py).

### Native NPT programs compiled from operator lists

With `prepare(backend="device")`, supported normal-only MTTK NPT operators now form an ordered native instruction program from `ensemble.op_list`. All ten standard entries are covered: pressure chains, thermostats, pressure drives, momentum, position and box updates. The compiler preserves each entry's time coefficient and inserts explicit force and geometry boundaries. Momentum and position use separate native instructions; the additional fusion did not establish a complete-step benefit. Chains and pressure drives use captured reductions and their existing numerical kernels; they are not collapsed into one global kernel.

The native loop follows the prepared instruction list rather than fixed operator positions. Splitting a momentum, position or drive update into multiple entries, changing coefficients, and changing the number of thermostat entries can therefore remain native when each entry meets the supported contracts. Reordering still defines the user's integration scheme; the compiler does not certify its physical suitability. Changes after preparation require preparing again. `report["operator_compilation"]` shows original indices, instruction kinds and substep lengths. Force requests are coalesced only across declared operations that preserve the known providers' geometry inputs; actual force reuse still checks exact geometry.

This execution IR supports the identified built-in normal NPT primitives, continuous FP64 storage, the checked shared NEP bridge and the original static `pairs_v1` pyGAS artifact. Unknown operators, overridden methods/configuration, shear, custom hooks or unsupported model modes retain explicit fallback paths. Custom observers retain their Python boundaries. Arbitrary Python/CUDA conversion is not provided. Checkpoints contain physical/model state, not compiled instructions or graph pointers. The default `auto` backend retains the local prepared path.

The lowering itself uses operator metadata, but the original pyGAS adapter still validates built-in ensemble types: use a supported built-in NPT container when composing its operator list. A plain `Ensemble` remains rejected at sampling initialization.

### Custom pointwise nodes in resident NPT

Insert an explicit `PointwiseOp` into the built-in NPT `op_list`, then call `prepare(backend="device")`. Supported immutable state-only component expressions become individual native graph instructions, with their own time coefficients and ordered stores. For example, a store of `p * exp(-0.1 * timestep())` to `p` at coefficient 0.3 demonstrates damping; it is not an equilibrium thermostat. The preparation report lists each `pointwise` node's CUDA source, hash and read/write fields.

These nodes cannot call arbitrary Python, providers or cross-atom reductions. Coordinate writes invalidate geometry at the original boundary; momentum-only writes do not add unrelated force requests. A final geometry change must still be followed by an original force request, otherwise the full native route explicitly falls back. No additional physical evaluation is invented for compilation. Programs, metadata and layouts are frozen; numeric edits and same-layout replacements follow the resident boundary contract. Rebuild the optional extension for instruction ABI 4. The original pyGAS model, NEP checks and default auto route remain unchanged.

### Native ordinary atomic MD

`prepare(backend="device")` also accepts the built-in `VelocityVerlet`, `NVTNoseHoover` and `NVTBerendsen` operator lists, including supported reordered/split entries. These lists use the same native instruction loop as NPT, with shared-neighbor NEP and optional original static `pairs_v1` pyGAS. NVE/NVT do not require a pressure-chain extension. Constant and linear temperature schedules remain runtime inputs. `auto` is unchanged; unsupported/custom implementations retain their original dispatch. Rebuild the optional device extension for instruction ABI 4.

The preparation report distinguishes complete resident execution from paths with Python boundaries. Ordinary MD retains exact geometry checks, independent physical/bias forces, callback order and cross-mode sampling checkpoints. A same-layout array replacement at a public boundary is imported into owned storage; replacing a State extension requires preparing again.

### Spin operator plans

`TSPINNVE`, `TSPINNVT`, `SpinLLG`, `SpinNVTNoseHoover` and normal-only `SpinMTTKNPT` can use `prepare(backend="device")` with native numerical nodes and explicit Python provider/RNG boundaries. The report says `hybrid`, identifies each operator and lists boundary reasons; the normal driver still performs completed-step callbacks in their original order. This mode does not extend pyGAS to spin sampling.

Freeze the active spin mask/DOF while a plan is installed. Numeric spins, momenta and valid inertias may change at public boundaries; layout, operator/configuration or extension-object changes require preparation again. SIB preserves its two magnetic requests, one shared noise draw and independent predictor. Prepare the plan again after restoring a [complete checkpoint](#save-and-resume-a-complete-run). Treat this as explicit experimental execution: native node coverage alone does not establish faster full steps.

Spin timing fixtures are explicit: `benchmark_layered_spin --fixture bulk32` uses the 32-site validation system; `--fixture pair` uses a two-site system to bound the reference Heisenberg provider’s expensive axis-unique comparisons. Each paired run uses the same fixture and parameters. Neither tiny-fixture result establishes large-system throughput. The canonical-spin cross-mode plan comparison uses independently owned `State.copy()` snapshots.

### Custom operator registration and local Python boundaries

When upgrading a custom `Operator`, check its `modifies` declaration. The
inherited default changed from `()` to `None`. Unknown writes trigger both
`r` and `box` notifications, which can stop a pyGAS-biased NPT step if a
recorder runs before the first force or virial read. For completed-step
output, use `sim.attach(callback, interval=1)`. For a read-only substep
operator, declare `modifies = ()` and list its State inputs in `reads`.
Declare all actual writes in operators that change State. See the
[migration examples](developer_manual.md#ensemble-and-operator-protocol).

`pydyn.dynamics.compiler.register_pointwise(MyOperator, program)` registers an exact class with a static state-only `PointwiseProgram`. Declare `planning_mode="read_then_write"`, matching `reads` and `modifies`, and empty property and extension requests. Use [physical field IDs](developer_manual.md#core-state-fields) on the operator and short names in `field()` and `Store()`. The registrant guarantees equivalence to `apply()` for every instance. Use individual `PointwiseOp` programs for per-instance parameters. Subclasses do not inherit registration. Overridden implementations or effects fall back, and re-registration invalidates prepared plans. No user CUDA or Python source strings are compiled.

An unknown operator in a device hybrid plan becomes a local Python node while supported neighbors remain native. The node blocks property lookahead, fully invalidates provider results before/after invocation, retains time coefficients and geometry notifications, and imports supported array replacements before resuming. A partial failure locks the trajectory and prevents clearing the plan. Custom whole-step methods, sampling configurations rejected by their adapter, and lists with no native nodes retain their original route. Local fallback is neither arbitrary Python compilation nor a speedup guarantee.

Use `format_execution_plan(sim.prepare(backend="device"))` to inspect native/Python nodes, reasons, provider routes, half-open instruction ranges and graph submission counts. Graph counts are not CUDA kernel counts or timings. Continuous NEP and hybrid execution share the pointwise registry; complex reduction/spin adapters remain built-in. Previously rejected cross-node fusion is not restored.

```python
from pydyn.dynamics import Operator
from pydyn.dynamics.compiler import (
    PointwiseProgram, Store, field, register_pointwise, format_execution_plan,
)

class ScaleMomentum(Operator):
    planning_mode = "read_then_write"
    reads = ("atom.momentum",)
    modifies = ("atom.momentum",)

    def apply(self, state, context, dt):
        state.local.p *= 0.99

register_pointwise(
    ScaleMomentum,
    PointwiseProgram((Store("p", field("p") * 0.99),)),
)
# Insert explicitly at the desired position in your simulation's op_list.
sim.ensemble.op_list.insert(1, (ScaleMomentum(), 1.0))
print(format_execution_plan(sim.prepare(backend="device")))
```
## Uhlenbeck--Ford reference potential

`UFMForceModel` supplies energy, atomic forces and virial for the pair potential
`U(r) = -epsilon * log(1 - exp(-(r/sigma)**2))` inside its cutoff.
It uses eV and Angstrom. Each unordered atomic-number pair needs explicit
parameters; no mixing rule is inferred. Parameters are immutable and positive.

```python
from pydyn import UFMForceModel, UFMParameter, ForceEvaluator
from pydyn.neighbors import SharedNeighborList

ufm = UFMForceModel(None, {
    (1, 1): UFMParameter(epsilon=1.0, sigma=1.4, cutoff=5.6, shifted=True),
})
SharedNeighborList.bind({"reference": ufm}, skin=0.5)
evaluator = ForceEvaluator.from_model(ufm)
```

Alternatively pass a half neighbor list covering every pair cutoff to the
constructor. `UFMParameter.scaled(p=..., temperature=..., sigma=...)` sets
`epsilon = p*kB*temperature` once at construction and defaults to `cutoff=4*sigma`.
The parameter temperature does not follow a thermostat ramp.
The default `shifted=False` uses the unshifted cutoff. `shifted=True` subtracts
`U(cutoff)` so energy approaches zero at the cutoff; the interior force and
virial are unchanged, and the force itself is not smoothed at the cutoff.
The potential diverges logarithmically at zero distance; overlaps are rejected.


## Linear combinations of physical force models

`LinearCombinationForceModel` adds any nonempty number of named physical
providers. The same finite signed coefficients scale energy, forces and virial;
coefficients need not sum to one. Omitted weights default to one. The available
properties are those shared by every declared component. Unknown capability
declarations keep runtime result validation.

```python
from pydyn import LinearCombinationForceModel, ForceEvaluator

mixed = LinearCombinationForceModel({"base": base, "delta": delta})
evaluator = ForceEvaluator.from_model(mixed)
# Between completed steps, change the correction strength:
mixed.set_weights({"base": 1.0, "delta": 0.5})
```

If a component or registry entry only wrapped a single model with
`ForceEvaluator.from_model(base)`, pass `base` directly. Nested combinations keep their original
grouping. Combinations and registries never unwrap evaluators or substitute
their default models.
An outer `ForceRegistry` selects the provider for the entire requested property.
There is no general conversion for property routing inside one component.
In that case, supply a provider that implements those routes and propagates
invalidation, fresh requests and batch boundaries to the underlying providers.

A delta model must predict the residual relative to the baseline. For a TI
coupling window, supply `{"reference": 1-lam, "target": lam}`. Component names
and providers are fixed; `weights` is read-only and `set_weights()` atomically
validates and replaces the full coefficient mapping. It clears the combined
packet, component snapshots and child results. Independent neighbor resources
stay with their providers. Existing
optimized Verlet parameter checks refresh their saved forces automatically.
Update coefficients between completed integration steps; changing a time-dependent
Hamiltonian does work and does not itself constitute equilibrium TI.

Force-only calls compute forces only by default. Set
`retain_component_energy=True` when an observer also needs unscaled component
energies from that force evaluation. Every component, including a zero-weight
one, is evaluated for requested properties. Read unscaled results through
`mixed.component_result(name, property)`; totals and component arrays have owned
storage. Copy arrays before retaining historical values, and treat exposed
results as read-only. Bind shared neighbors explicitly to component models.
The model combines coordinate-independent external coefficients. Coordinate-
dependent weights require extra gradient terms and are outside this interface.


### Bias as an ordinary force component

`pydyn.bias` is the canonical CV/bias package, alongside `pydyn.forces`.
The former `pydyn.sampling` imports and CLI remain compatibility aliases and
resolve to the same module and class objects. Install the `bias` extra for new
workflows (`sampling` remains an alias).

Compose any nonempty number of distinct providers with
`LinearCombinationForceModel`. Weights are finite signed numbers and default
to one; they need not sum to one. For example:

```python
from pydyn.forces import ForceEvaluator, LinearCombinationForceModel

combined = LinearCombinationForceModel(
    {"physical": physical_model, "correction": delta_model, "bias": bias},
    {"physical": 1.0, "correction": 1.0, "bias": 1.0},
)
evaluator = ForceEvaluator.from_model(combined)
sim = Simulation(state, context, dt_ps, [], VelocityVerlet(evaluator), hooks=[bias])
```

Register each bias instance exactly once in `hooks`. Multiple independent bias
providers keep separate histories and commit once per completed MD step. All
force-consuming operators must route through every registered bias; operators
may retain their own evaluator. Querying or invalidating E/F/virial does not
evaluate or deposit again. Coefficients scale the resulting packet; each bias
algorithm retains its own unscaled parameters and history. Update coefficients
between complete steps with `set_weights()` and prepare again if execution was
prepared. `BiasedForceEvaluator(base, bias)` is a compatibility constructor for
this same composition, including force-only physical models for NVE.

Resident bias execution currently accepts exactly one original static
TorchScript bias and one native NEP component, both with unit weights. More
providers, other weights and deposition models use checked Python execution.
Force composition does not imply a native route or a throughput improvement.

### Optional component checkpoint state

Components may implement `state_dict(state, conditions)` and
`load_state_dict(payload, state, conditions)`. The common collector covers the
ensemble, actual operators, registered state extensions, hooks and updaters;
shared objects are collected once. NHC/MTTK extensions retain all chain arrays,
dummy endpoints and reference-target metadata. Bias providers retain committed
histories and the saved pre-deposition force packet.

`CheckpointWriter("latest.xyz", components=True)` publishes an immutable,
checksum-verified frame/component generation and a
`latest.xyz.components.json` manifest. State uses NumPy arrays and typed JSON
without pickle. The atomic frame alone is still not an exact MD restart.
`read_component_checkpoint(manifest)` reads the companion, and
`restore_component_state(sim, saved)` loads configured components after the
matching core state and clock have been restored. It checks component classes,
slot aliases and clock before any load; a partial component-load failure locks
the trajectory. No classes or prepared plans are created from a checkpoint.

### Migrating biased MD to NPZ

Replace the former `pydyn.bias` save and load functions and paired writer
with the driver methods below. The old JSON manifest and its MD/sampling
files cannot be read by the new driver. Keep the matching release for
existing runs or start a new trajectory from trusted inputs. Renaming
the manifest cannot recover missing history.

Recreate the same physical model, biases, hook order, weights, force
backend and scientific callbacks on a fresh driver. Call
`sim.restore_checkpoint(path)` before startup. The driver checks model
identities directly. Custom physical providers declare `checkpoint_identity()`
and export any evolving state. A pressure controller with a private stage
index must export and restore it. Loading restores the bias packet without
another model evaluation or deposition. Logs continue in new segments.

For NPT, configure the pressure requested at the end of the saved step.
If a callback changed the target from 0 to 1 GPa, use 1 GPa even when the
piston still holds the 0 GPa reference. The next step binds the new load.
If `sim.prepare()` already bound it before saving, continuation retains
that reference.

## Save and resume a complete run

[中文](user_manual_zh.md#保存与续跑完整任务)

A supported driver saves its completed state to one `.npz` file. The move to
`state.local` keeps the core field names and units in driver NPZ v1 and v2.
The driver uses v2 when saving physical model history and v1 otherwise.
Offline frame names such as `frame.positions` and `frame.momenta` are unchanged.

Driver checkpoints record `execution_scope`. Older v1 and v2 files without
this field imply `"single_gpu"`. Restore rejects a scope mismatch before
applying saved state.

To roll back, use the previous PyDyn version with its matching script and
last trusted checkpoint. Keep that file separate when trying the new version.

Create a fresh driver with the same scientific configuration, then call
`driver.restore_checkpoint(path)` before initialization, preparation or execution.
Keep the normal initializers in the constructor. Restore uses the saved state and
skips the startup initializers. Omit the restore call for a fresh run.

```python
driver.checkpoint_every(4, "outputs/latest.npz")
driver.restore_checkpoint("outputs/latest.npz")
driver.run(12 - driver.step_count)
driver.save_checkpoint("outputs/latest.npz")
```

If you started an NPT segment with a thermostat copied from NVT or
replaced the piston on a copy of an NPT state, you can restore that segment
directly into a fresh matching NPT simulation. The driver NPZ
recovers the saved thermostat and piston. You can omit
the earlier equilibration run. Preserve any additional extension names and
sharing relationships you configured.

For MD and MC, `run(n)` advances by another `n` steps or sweeps. Subtract the restored `step_count`
when the requested target is a total. `checkpoint_every(interval, path)` saves
at multiples of the global completed-step count. After restoring step 6 at
interval 4, the next automatic save is at step 8. If a callback enables or
changes the interval, it applies at the end of that same step. For example,
enabling interval 3 on step 2 saves at steps 3 and 6. `save_checkpoint(path)`
also saves at a completed boundary between scheduled saves. Every save replaces
the previous file atomically after writing and validating the temporary snapshot.

If validation, writing or replacement fails, the driver stops at the completed
count. This applies to MD, Monte Carlo sweeps and FIRE iterations. Repair the
destination, construct a fresh driver with the original force backend, and
restore the last published file. For example, if step 8 fails to save and
step 4 is the last good file, rerun steps 5–8. Keep the new output segment
for those steps. If no checkpoint was published, start from the original inputs.

The fresh driver must match the saved timestep, scientific configuration,
system layout, and force provider identities, including force routes and
composition weights. Reuse the same model contents. Changing a file's directory
or name is allowed when its contents match. You can change the total target and
the output directory. A mismatch raises an error during restore. If a component
fails after restore begins applying state, create a fresh driver for another
attempt.

For PIMD continued after a bath temperature change, configure the current bath
on the fresh driver. The default ring initializer keeps the original sampling
temperature stored in the checkpoint. An explicitly configured ring reference
temperature must match the saved value. The driver checks both the ring's
`T_ref` and any explicit initializer temperature before changing live state.
Leave the ring reference unspecified to adopt the saved value.

Restored built-in text and trajectory outputs begin a new segment. For example,
`thermo.tsv` and `trajectory.xyz` continue in `thermo.part001.tsv` and
`trajectory.part001.xyz`. Existing segments are kept and subsequent restores
choose the next available part. Observer cadence continues from the restored
global step. A new segment starts with the next scheduled output. You can add a
table log or trajectory writer to `driver.observers` before or after
`restore_checkpoint()`. The writer keeps the same segment across subsequent
`step()` and `run()` calls.

The [copper NVE example](../examples/dynamics/unified-checkpoint/run.py) uses ASE
EMT with Maxwell–Boltzmann initialization, a table log and a trajectory writer.
Run these commands from the repository root.

```bash
PYTHONPATH=. python examples/dynamics/unified-checkpoint/run.py --total-steps 6 --output-dir outputs/resume-cu
PYTHONPATH=. python examples/dynamics/unified-checkpoint/run.py --total-steps 12 --restart outputs/resume-cu/latest.npz --output-dir outputs/resume-cu
```

### Read a structure and velocities for analysis

You can read the atomic frame from a v1 or v2 driver checkpoint on a CPU with
NumPy. The reader opens the file read-only and needs neither a driver nor the
original force model.

```python
from pydyn.checkpoint import read_checkpoint_frame

frame = read_checkpoint_frame("outputs/latest.npz")
positions = frame.positions      # Å
velocities = frame.velocities    # Å/ps, or None
atoms = frame.to_atoms()         # optional ASE conversion
```

`frame.step` is the saved step, sweep or iteration. The frame exposes
`atomic_numbers`, `masses` (amu), `cell` (Å), `pbc` and `momenta` (amu·Å/ps)
alongside the positions. Velocities are the saved atomic momenta divided by each
atom's mass. Missing momenta or masses give `None`. Saved zero momenta give zero
velocities when masses are present. `to_atoms()` requires saved positions and
atomic numbers and builds an independent ASE structure. When both momenta and
masses are available it includes momenta in ASE units.

For PIMD the atomic frame gives the centroid positions and momenta. A FIRE
frame reports atomic momenta from `State`. FIRE keeps its virtual optimization
velocity separately. Use `restore_checkpoint()` to continue with bead,
optimizer or other trajectory history.

`TrajectoryWriter` writes successive structures for visualization. Its output path and
interval are independent of `driver.checkpoint_every(interval, path)`. To share
one saved structure as extended XYZ, use ASE to write the extracted frame.

```python
from ase.io import write

write("frame.extxyz", frame.to_atoms())
```

To use this file as the initial structure for a new PyDyn calculation, call
`State().from_atoms(ase.io.read("frame.extxyz"))`. The default ASE conversion
recovers the saved velocities to the precision of the text file.

### Supported configurations

| Driver | Complete checkpoint support |
| --- | --- |
| `Simulation` | Classical NVE (Verlet and optimized Verlet), Berendsen and Nosé–Hoover NVT, MTK NPT/NPH, and built-in SpinLLG, spin NVT/NPT, and TSPIN NVE/NVT. |
| `Simulation` with PIMD | PIMD NVE/NVT and MTK NPT/NPH, including the ring-polymer state and built-in PILE noise. Fixed-cell centroid umbrella uses the supported harmonic or coordination configuration. Set up the fresh ring-polymer extension with the same bead count. |
| `Simulation` with pyGAS or embedded MC | Supported native pyGAS in classical NVE/NVT/MTK NPT keeps its committed history and force packet. Embedded MC uses the built-in Metropolis sampler and restartable move configuration. |
| `MonteCarlo` | `MetropolisSampler` with `ForceEvaluatorEnergy`, the built-in canonical target and attempt random stream, and `CartesianSpinMove` or `SpinRotationMove`. The progress count is measured in sweeps. |
| `Minimization` | FIRE with matching atomic, cell, spin or composite DOF layouts. Registered State extensions need portable state methods. A call to `run(max_steps, fmax=...)` can stop earlier at convergence. |

An existing MTK piston keeps the masses set when it was built. For example,
classical NPH can continue at a zero piston bath or on a ramp starting at
zero after cooling. Creating a new piston still requires a positive reference
temperature. A pre-filled PIMD ring can keep `T_ref=None` across a bath change.
Complete MTK restarts require the original mass references in the file.

For multiple embedded MC updaters, recreate the same sharing of samplers
and attempt random streams. Two independent samplers must remain independent.
Older checkpoints missing these ownership records or required MTK references
are rejected. For older files verify the original configuration and
restart behavior with the producing revision before continuing.

Use the same CuPy version when restoring a saved CUDA random stream. PILE
supports its built-in seeded stream and supported NumPy or CuPy generators.
For example, `PIMDNVT(forces, rng=np.random.default_rng(42))` draws noise
on the host and applies it on the bead device. Recreate the same generator
type when restoring.
Arbitrary custom PILE RNGs are unsupported. For a fixed-cell centroid umbrella,
supported configurations include `HarmonicUmbrella` and `CoordinationRestraint`
with `MolecularCount`, the built-in switch and a configured `centroid_pairs`.

The built-in force identities cover EMT, UFM, NEP, HotPP, DPA4C, classical spin models
and their linear combinations. For optimized eager HotPP and eager SOC files,
configure `model_file=` so the adapter hashes the artifact it loads. In-memory eager
HotPP/SOC modules need `checkpoint_identity()` for their forward configuration.
PyDyn also hashes their parameter and buffer contents. A custom provider
without an identity raises an error naming that provider. If a custom force
model retains history used by its next evaluation, implement
`state_dict(state, conditions)` and `load_state_dict(payload, state, conditions)`
on the model. This includes models inside a `ForceEvaluator` or a linear
combination. A file that lacks the required model history is rejected. External
model files and other application inputs must still be supplied when constructing
the fresh driver. After restoring prepared MD, call `prepare()` again.

For built-in table logs, trajectory files and COLVAR, the suffix is inserted
before the extension. For pyGAS, the configured log directory receives the
suffix and the normal filenames inside it stay the same. Custom callbacks
manage their own files unless they provide `start_output_segment()`.

A callback object whose history affects the next step must implement
`state_dict(state, conditions)` and `load_state_dict(payload, state, conditions)`.
The driver checks the relative order, shared registrations and intervals of
these stateful callbacks. You can add or remove output-only recorders.
FIRE initializes observers before loading their saved histories.
A custom stateless callable object can declare `checkpoint_stateless = True`.
When a plain function or a stateless callable updates the trajectory, register
it again with the same interval and order. Its continuing scientific state
must live in the driver or a checkpointed component. Output-only histories
may start again in the new segment.

An atomic trajectory frame and its optional component companion use their
existing APIs. Use the complete NPZ to resume the trajectory.

## Absolute free energy by thermodynamic integration

Thermodynamic integration (TI) connects the system of interest to one whose free
energy is known and integrates the derivative of the Hamiltonian along the
artificial path between them:

```
dF = integral_0^1 <dH/dlambda>_lambda dlambda
```

The average is taken **at fixed lambda**, so each lambda is an independent
simulation with its own equilibrium trajectory. PyDyn provides two building
blocks and deliberately nothing more:

* `UFMForceModel`, the Uhlenbeck--Ford reference potential, whose divergence at
  zero separation is logarithmic and whose reference path starts at an ideal gas;
* `LinearCombinationForceModel`, which adds physical potentials with configurable
  weights and exposes each component's **unscaled** energy.

### The two paths

| path | Hamiltonian | integrand | from → to |
|---|---|---|---|
| `reference` | `K + lambda U_ref` | `U_ref` | ideal gas → reference fluid |
| `coupling` | `K + (1-lambda) U_ref + lambda U_target` | `U_target - U_ref` | reference fluid → target |

Each path runs `lambda = 0` on a system whose free energy is known and
`lambda = 1` on the next one, so the contributions add:

```
F_target = F_ideal + dF_reference + dF_coupling
```

Build one model and one trajectory per lambda value:

```python
from pydyn import UFMParameter, UFMForceModel, LinearCombinationForceModel
from pydyn.neighbors import SharedNeighborList

ufm = UFMForceModel(None, {(1, 1): UFMParameter.scaled(
    p=100, temperature=2000, sigma=1.4, cutoff=5.6, shifted=True)})
SharedNeighborList.bind({"target": target, "reference": ufm}, skin=1.0)
mixed = LinearCombinationForceModel(
    {"target": target, "reference": ufm},
    {"target": lam, "reference": 1.0 - lam},     # coupling path
    retain_component_energy=True,
)
```

### What the API does and does not give you

`mixed.results` holds the independently owned scaled totals that drive the
dynamics. The integrand is **not** that; it is the difference of the unscaled
components:

```python
u_target = mixed.component_result("target", "potential_energy")
u_ref = mixed.component_result("reference", "potential_energy")
dH_dlambda = u_target - u_ref
```

Dividing the weighted total back apart would lose all significance near the
endpoints, where one weight approaches zero. Components are therefore evaluated
even at zero weight. All requested component results are owned snapshots
published and invalidated together with the mixed packet. Copy them before
retaining them across later evaluations.

Pair parameters use eV and Angstrom and are explicit for every unordered
atomic-number pair; no implicit mixing rule is applied. The default UFM cutoff
is unshifted, matching LAMMPS `pair_style ufm` without `pair_modify shift yes`.
Set `shifted=True` to subtract the energy at the cutoff, matching LAMMPS with
`pair_modify shift yes`; the TI example uses this continuous-energy option.

Each window writes the direction it actually ran, so an integrator can derive
each path's sign from the metadata (`known_end`) instead of hard-coding it. A
sign that lives outside both integrals cannot be caught by any quadrature,
endpoint or cross-implementation check; recording it per window is what makes it
checkable rather than remembered. Record the mass and the prescribed temperature
alongside the samples for the same reason -- the ideal-gas term depends on both,
and neither can be recovered from the trajectory afterwards.

The result is a **classical fixed-(N, V, T) Helmholtz free energy of the target
model, per atom, in the Stirling convention, relative to that model's energy
zero.** It is not exact at finite `N` (the exact canonical correction is
`ln(N!)/N - ln(N) + 1`), not a Gibbs free energy, and not a quantum-nuclear one.
A single-mass ideal-gas term also describes a one-component system only.

Equilibrium TI holds **lambda fixed within each window**. Parallelize independent
windows across processes and treat
the choice of lambda grid, sampling length and reference parameters as scientific
decisions that this API does not make for you. In particular, quadrature
convergence is not implied by a small statistical error: comparing a trapezoid in
`lambda` against one over an `s = sqrt(lambda)` grid is a diagnostic, not an
error bound or convergence test. Compare a finer grid and test block lengths.

The complete workflow — a window runner and an integrator, with the consistency
checks and the two-quadrature diagnostic — is in
`examples/dynamics/ti-hotpp-ufm-window`; both are example scripts rather than
library APIs, because the statistics and quadrature conventions above are not
universal. The example integrator requires at least two production samples
and two nonempty blocks per window and rejects nonfinite statistics. These
are minimum validity checks; assess independence and block-length sensitivity
with longer trajectories.
