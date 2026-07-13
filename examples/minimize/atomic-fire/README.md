# Atomic FIRE Minimization

Variable-cell structural optimization of an 8-atom diamond carbon cell using
HOTPP forces and FIRE.

Run:

```bash
python examples/minimize/atomic-fire/run.py --steps 2000
```

Degrees of freedom:

- atomic positions
- cell vectors

Expected behavior: the perturbed cell relaxes back to diamond-like
coordination and writes outputs under `outputs/` by default.
