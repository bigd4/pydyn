# PIMD NVE / NVT / NPT

Path-integral MD (RPMD) in all three ensembles, on any force model the project can load.
Bead masses are the physical masses; `State.r`/`State.p` hold the centroid and the bead
arrays live in the ring-polymer extension.

Run:

```bash
python examples/dynamics/pimd-nvt-npt/run.py \
    --ensemble nvt --beads 8 --temperature 300 \
    --structure cell.xyz --model-file model.pt
```

Use `--ensemble nve|nvt|npt` to switch. NPT additionally takes `--pressure-gpa` and
`--tau-p`; `--seed` seeds both noise streams (needed if you want to checkpoint later).

What it prints: the estimators from `ensemble.get_estimators(...)`. Quote **`K_cv`** --
it is the physical kinetic energy and has the smallest variance. `K_prim` is noisier and
can come out negative with few beads.

Degrees of freedom:

- atomic positions and momenta, plus the internal ring-polymer modes
- NPT: cell and piston

Expected behaviour: `K_cv`, `PE` and the pressure plateau once the run is equilibrated.
The bead count is a discretisation parameter: the value is only meaningful after a
bead-convergence check for **your** system and temperature, because the error grows with
`beta*hbar*omega`. The engine does not decide that for you.

Note `omega_max = 2P/(beta*hbar)`, so the stable timestep shrinks as `1/P`; when
comparing bead counts, hold `omega_max*dt` fixed.

To checkpoint and resume, see [pimd-restart](../pimd-restart/README.md).
