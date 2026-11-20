# PIMD checkpoint and resume

Checkpoint a PIMD run, rebuild the driver, restore, and continue -- then check that the
resumed trajectory really is a continuation of the one that never stopped.

This is an acceptance program, not a demo: a resumed run that diverges, produces a
non-finite value, or carries the wrong clock or noise counters makes it exit non-zero.

Run:

```bash
python examples/dynamics/pimd-restart/run.py \
    --ensemble npt --beads 8 --pressure-gpa 0.5 \
    --run-steps 200 --resume-steps 100 \
    --structure cell.xyz --model-file model.pt
```

What it checks, comparing the resumed path against the continuous one:

- bead positions, momenta and the centroid
- the cell (NPT)
- the clock (step and time)
- both noise counters, and for NPT the piston velocity and mass
- that a driver whose **actual** timestep differs is refused

Both entry points work from the driver, so a checkpoint cannot silently miss a noise
stream:

```python
from pydyn.dynamics import (capture_simulation, save_checkpoint, load_checkpoint,
                            restore_simulation_checkpoint)

save_checkpoint(capture_simulation(simulation), "run.ckpt")

resume = Simulation(state, context, dt_ps, [], ensemble)   # rebuild, no initializers
restore_simulation_checkpoint(load_checkpoint("run.ckpt"), resume)
```

Limits of the guarantee:

- **seeded noise sources only** -- build the ensemble with `seed=`, not `rng=`; an
  opaque generator cannot be restored and `capture_simulation` refuses it at capture
  time;
- **same code, backend and model** -- the engine records what a driver can read and
  refuses a mismatch, but it does **not** hash model weights; keeping the model the same
  is your responsibility (an optional `model_fingerprint=` is recorded verbatim);
- **no unknown dynamical components** -- a driver carrying constraints, observers,
  updaters or hooks is refused, because none of them is captured;
- the resume driver is built with `initializer=[]`, otherwise the first step re-runs the
  initializer over the restored state.

Starting a *new* stage from an old state (changing `dt` or `T`) does not reproduce the
original trajectory; build a fresh stage explicitly.

`TrajectoryWriter` and `State.to_atoms()` write the **centroid** structure, not the bead
path -- a full PIMD restart needs the checkpoint above.
