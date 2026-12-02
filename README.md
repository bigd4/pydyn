# PyDyn - GPU-Accelerated Molecular Dynamics

PyDyn is a GPU-accelerated molecular dynamics simulation framework leveraging CUDA and CuPy for high-performance neighbor search and force calculations.

## Prerequisites

The `sampling` branch bundles pyGAS main for native Python CV/bias definitions,
NEP biased MD, paired restart, and `.pt`/`.pt2` deployment. Install
`pip install -e ".[sampling,cuda12]"` in a matching Python 3.10+ CUDA environment.
Start with [the native sampling example](examples/nep_sampling.py),
[the user manual](docs/user_manual.md#native-pygas-sampling), or
the [native sampling agent skill](agents/skills/pydyn-sampling/SKILL.md).
Use `pydyn-sampling gui` for the bundled CV graph editor. Source updates are pinned
and verified by `tools/sync_pygas.py`; ordinary `main` is maintained separately.

- Python 3.10 or higher
- CUDA Toolkit 11.0 or later
- NVIDIA GPU with compute capability 8.0 or higher (Ampere architecture and newer)
- CMake 3.15 or later
- One CuPy package matching your CUDA runtime, for example `cupy-cuda12x`

## Dependencies

The project requires the following Python packages:

- `ase>=3.20` - Atomic simulation environment
- `torch>=1.9` - PyTorch deep learning framework
- `scipy>=1.5` - Scientific computing utilities

CuPy is intentionally not part of the base dependency list because CUDA wheel
names differ by runtime version (`cupy-cuda11x`, `cupy-cuda12x`, etc.). Install
exactly one CuPy package for your environment before running PyDyn.

## Installation

Clone the repository with its submodules:

```bash
git clone --recursive git@gitlab.com:bigd4/pydyn.git
cd pydyn
```

Install in development mode:

```bash
# CUDA 12.x example
pip install cupy-cuda12x
pip install -e .
```

Alternatively, use the matching optional extra:

```bash
pip install -e ".[cuda12]"
```

Check that the environment contains a single CuPy package:

```bash
pip freeze | grep -i cupy
python -c "import cupy as cp; print(cp.__version__); print(cp.cuda.runtime.runtimeGetVersion())"
```

## Dynamics API

Import drivers, initializers, and ensembles from `pydyn.dynamics`:
`from pydyn.dynamics import Simulation, VelocityVerlet`.
The old `pydyn.simulation`, `pydyn.initializer`, `pydyn.ensembles.*`, and
root-level dynamics exports have been removed. See the
[import migration table](docs/user_manual.md#dynamics-imports) for updating scripts.

## Quick Start

Create a simulation with the NVT Nose-Hoover ensemble:

```python
from pydyn.state import State
from pydyn.context import SimulationContext
from pydyn.dynamics import NVTNoseHoover, Simulation, MaxwellBoltzmannDistribution
from pydyn.constraints import RemoveCOMMomentum
from pydyn.forces import ForceEvaluator
from pydyn.forces.hotpp_force import MiaoForceModel
from pydyn.neighbors.cuda_neighbor import CudaNeighborList
from ase.io import read

# Load atomic structure
atoms = read("structure.xyz")
state = State().from_atoms(atoms)

# Setup simulation context
context = SimulationContext(
    target_temp=300,
    constraints=[RemoveCOMMomentum()],
)

# Create neighbor list and force model
nb = CudaNeighborList(len(atoms), 30, 3.0)
force_model = MiaoForceModel(nb, "model.pt")
force_evaluator = ForceEvaluator.from_model(force_model)

# Create ensemble and run simulation
ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator)
sim = Simulation(
    state=state,
    ensemble=ensemble,
    context=context,
    initializer=[MaxwellBoltzmannDistribution(target_temp=300)],
    dt=0.001,
)

sim.run(10000)
```

See `examples/dynamics/nvt-nhc-hotpp-carbon/run.py` for a complete working
example.

## Documentation

- User manual: [English](docs/user_manual.md) |
  [中文](docs/user_manual_zh.md) — installation, concepts, common workflows,
  outputs, units, and troubleshooting.
- Developer manual: [English](docs/developer_manual.md) |
  [中文](docs/developer_manual_zh.md) — architecture, extension points,
  force/ensemble/minimization protocols, examples policy, and testing checklist.
- [Examples index](examples/README.md): runnable minimization, dynamics, NPT,
  and spin examples.
- [Testing guide](TESTING.md): test-suite organization and verification commands.

### Directional NPT

Cell stress control follows LAMMPS-style component names. Components that are
not listed remain fixed. For a slab, control the average in-plane pressure
while keeping the vacuum direction fixed:

```python
from pydyn import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant(
        {"x": 0.0, "y": 0.0},
        unit="GPa",
    ),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig(
        components=("x", "y"),
        couple="xy",
        p_tau=1.0,
    ),
    force_evaluator=force_evaluator,
)
```

Here `z`, `xz`, and `yz` are fixed, so the vacuum layer cannot collapse.

## Path-Integral MD (PIMD)

RPMD with physical bead masses. Five ensembles, all reachable through the standard
`Simulation`:

| Ensemble | Class | Notes |
|---|---|---|
| NVE | `PIMDNVE` | no thermostat; **not in the checkpoint schema** |
| NVT | `PIMDNVT` | PILE-L, seeded noise (checkpoint supported) |
| NPT (BZP) | `PIMDNPT` | isotropic BZP, seeded particle & piston noise (checkpoint supported) |
| NPT (MTK) | `PIMDMTKNPT` | anisotropic / coupled / shear MTK + PILE-L (**not yet in checkpoint schema**) |
| NPH (MTK) | `PIMDMTKNPH` | anisotropic / coupled / shear MTK without particle thermostat (**not yet in checkpoint schema**) |

```python
from pydyn.dynamics import PIMDNVT, RingPolymerInitializer, Simulation

ensemble = PIMDNVT(bead_evaluator, tau=0.1)
simulation = Simulation(
    state, context, dt_ps,
    [RingPolymerInitializer()], ensemble, trajectory_seed=2026,
)
simulation.run(steps)
```

Runnable examples: [pimd-ensembles](examples/dynamics/pimd-ensembles/README.md) covers all
five ensembles as well as checkpoint/resume (`--verify-restart`), and
[pimd-coordination-umbrella](examples/dynamics/pimd-coordination-umbrella/README.md) covers
coordination-number centroid umbrella sampling.

### Checkpoint and resume

```python
from pydyn.dynamics import (capture_simulation, save_checkpoint, load_checkpoint,
                            restore_simulation_checkpoint)

save_checkpoint(capture_simulation(simulation), "run.ckpt")     # after any number of steps

# Rebuild the state, the extension and the ensemble: the checkpoint describes them,
# it does not hand back the live objects.  Reusing a running driver's objects would
# restore into a trajectory that is still being integrated.
# 重建 state、extension 与系综：检查点描述它们，但不返回活对象。复用正在运行的 driver 的
# 对象会恢复进一条仍在积分的轨迹。
resume = Simulation(fresh_state, context, dt_ps, [], fresh_ensemble, trajectory_seed=2026)
restore_simulation_checkpoint(load_checkpoint("run.ckpt"), resume)
resume.run(more_steps)                                          # continues, it does not restart
```

`capture_simulation` and `restore_simulation_checkpoint` both work from the driver, so a
checkpoint cannot silently miss a noise stream. What is guaranteed:

- **Seeded noise sources.** Use `Simulation(..., trajectory_seed=2026)` to derive
  trajectory-local streams, or set component seeds yourself. An explicit component
  seed or generator takes precedence. Checkpoint capture requires restorable noise
  streams for the active thermostat and piston.
- **Model and dynamics identity.** A strict restore checks the integration settings
  and active noise operators. If the checkpoint includes a `model_fingerprint`,
  supply the identity of the model loaded for the new run, or use a provider that
  exposes it. A missing or different identity fails before any target state is written.
- **no unknown dynamical components or bias wrappers.** A driver carrying constraints,
  observers, updaters, hooks, or `CentroidBiasBeadEvaluator` is refused at capture and
  restore time. The v3 writer publishes metadata and arrays together in a
  `checkpoint.snapshot/` subdirectory. The reader also accepts existing v2 directories.
- **the resume driver is built with `initializer=[]`.** A driver that still carries
  initializers would re-run them on the first step and overwrite the restore.
- Restoration owns its arrays and recovers the clock, each active random stream and
  the BZP piston state when present.

Starting a *new* stage from an old state (changing `dt` or `T`) is a different operation
and does not reproduce the original trajectory; construct a fresh stage explicitly.

### Estimating quantum kinetic energy

`get_estimators()` returns `K_cv`, `K_prim`, `K_vir` and the pressure. `K_cv` is the one
to quote; `K_prim` is noisier and may be negative for a few beads. All three carry a
finite-bead discretisation error: the number of beads needed grows with
`beta * hbar * omega`, so a value is only meaningful once a bead-convergence check has
been done for *your* system and temperature. This engine does not decide that for you.
`K_vir` uses bead zero as its reference and includes the free translational term.

### What output is not

`TrajectoryWriter` and `State.to_atoms()` write the **centroid** structure, not the full
bead path. A full PIMD restart needs the dedicated checkpoint above, not an atomic
trajectory file.
