# VSe2 Spin FIRE Minimization

Spin-only FIRE relaxation of VSe2 from randomized V magnetic moments.

Run:

```bash
python examples/minimize/spin-fire-vse2/run.py --steps 200
```

Degrees of freedom:

- spin directions on magnetic V atoms
- fixed atomic positions and fixed cell

Expected behavior: the spin state relaxes toward in-plane ferromagnetic order.
Use `convert.py` to convert the dumped spin trajectory for visualization.
