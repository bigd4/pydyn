# Heisenberg LLG Smoke Example

Fast magnetic interface example using a cubic Heisenberg model with LLG
dynamics. This is intended as a protocol smoke test, not a production
material model.

Run a small check:

```bash
python examples/spin/heisenberg-smoke/run.py --L 4 --steps 100
```

Degrees of freedom:

- classical spin directions
- fixed lattice positions and fixed cell

Expected behavior: the example logs magnetization and effective spin
temperature.
