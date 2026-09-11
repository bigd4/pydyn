# VSe2 TSPIN NVT validation

This example starts a periodic VSe2 sheet from random unit moments on V and
uses the bundled magnetic `model.pt` to test whether fixed-lattice TSPIN NVT
dynamics develops the model's in-plane ferromagnetic order at 100 K. Se sites
remain inactive at exact zero.

Run the validation from the repository root:

```bash
python examples/spin/tspin-nvt-vse2/run.py \
  --temperature 100 --dt 0.001 --steps 5000 --repeat 6 --seed 20260903
```

The default system is an ideal 6 x 6 x 1 primitive-cell sheet (108 atoms, 36
active V moments). It is reconstructed from the lattice and majority basis of
the bundled 30 x 30 x 1 trajectory so the real model is exercised without the
much larger 2700-atom inference cost. The source trajectory contains local Se
displacements; those are intentionally not reproduced in this pristine-cell
ordering test.

The reported normalized alignment is

```text
|sum_i S_i| / sum_i |S_i|
```

This is a magnitude-weighted normalized alignment: a common rescaling cancels,
but individual longitudinal moment fluctuations can change it. `in_plane` is
the fraction of the net moment lying in the xy plane. The final
`Ferromagnetic` result only tests alignment, while `In-plane ferromagnetic`
requires both quantities to be at least 0.9. These are observed outcomes rather
than process exit conditions: numerical stability, inactive-site zeros, and
fixed atomic coordinates determine success.

The kinetic spin temperature is an instantaneous value and will fluctuate for
only 36 active moments. The extended-energy deviation checks the integration,
but Nosé-Hoover dynamics conserves the extended energy rather than the magnetic
energy alone.

## Units

| Quantity | Unit |
| --- | --- |
| `dt`, `t-tau`, time | ps |
| temperature | K |
| magnetic and extended energy | eV |
| spin moment | \(\mu_B\) |
| spin inertia | eV ps\(^2\) / \(\mu_B^2\) |
