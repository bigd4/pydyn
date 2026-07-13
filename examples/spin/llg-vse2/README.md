# VSe2 LLG Spin Dynamics

Spin dynamics for VSe2 using LLG and the bundled magnetic HOTPP model.

Run:

```bash
python examples/spin/llg-vse2/run.py 300 --steps 50000
```

Degrees of freedom:

- spin dynamics
- atomic positions and cell from the input structure

Expected behavior: the example logs target temperature, effective spin
temperature, and total magnetic moment.
