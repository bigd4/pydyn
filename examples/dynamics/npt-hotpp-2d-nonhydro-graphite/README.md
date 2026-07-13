# HOTPP Graphite 2D Nonhydrostatic NPT

Graphite-like sp2 carbon slab under independent in-plane target pressures.
The vacuum direction is nonperiodic and the z cell length remains fixed.

Run:

```bash
python examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py --steps 200
```

Useful stress test:

```bash
python examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py \
  --steps 2000 --nx 25 --ny 25 --temperature 500 --px 2 --py -2
```

Degrees of freedom:

- atomic positions and momenta
- independent x/y cell lengths
- fixed z cell length

Expected behavior: `Lz` remains fixed, `Pxx` and `Pyy` fluctuate around their
targets after equilibration, and static targets report a finite conserved
quantity.
