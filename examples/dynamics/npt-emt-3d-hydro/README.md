# EMT 3D Hydrostatic NPT

Lightweight directional NPT example using ASE EMT. The default `--mode iso`
controls all three cell directions hydrostatically.

Run:

```bash
python examples/dynamics/npt-emt-3d-hydro/run.py --mode iso --steps 200
```

Additional modes are available for quick protocol checks: `slab`, `aniso`,
`shear`, and `ramp`.

Degrees of freedom:

- atomic positions and momenta
- active cell components selected by `--mode`

Expected behavior: the example logs temperature, cell lengths, pressure
components, target pressures, and the conserved quantity when defined.
