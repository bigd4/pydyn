# HOTPP Carbon NVT

NVT Nose-Hoover-chain molecular dynamics for the bundled carbon structure and
HOTPP carbon model.

Run:

```bash
python examples/dynamics/nvt-nhc-hotpp-carbon/run.py --steps 10000
```

Degrees of freedom:

- atomic positions and momenta
- fixed cell

Expected behavior: the thermostat samples around the requested target
temperature and logs the NHC conserved quantity.
