# Hybrid TSPIN / Monte Carlo

This example embeds Cartesian, variable-length spin Monte Carlo moves in a
fixed-lattice TSPIN NVT trajectory:

```bash
python run.py --steps 1000 --dt 0.001 --temperature 300 \
  --interval 100 --attempts 64 --seed 20260904
```

The updater runs after a completed MD step and before observers. `--interval`
counts completed MD steps, and `--attempts` counts individual MC proposals at
each update. Accepted MC jumps do not increment `Simulation.step_count` or
`Simulation.time`; they do not have kinetic or dynamical time meaning. The
next MD force evaluation and all observers see the updated spins.

The report separates MD steps and physical time from MC attempts and acceptance
rate. It also checks that atomic coordinates and the inactive magnetic site do
not change and that spin, canonical momentum, and thermostat arrays stay
finite.
