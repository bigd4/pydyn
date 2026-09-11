# Fixed-lattice TSPIN NVT example

This example thermostats canonical Cartesian spin momenta on a fixed
three-site lattice. Two sites are active magnetic degrees of freedom and the
middle site is inactive, with both its spin and canonical momentum held at
exact zero.

The sampled Hamiltonian is

\[
H(\mathbf S, \boldsymbol\pi) =
\sum_{i\in A}\frac{|\boldsymbol\pi_i|^2}{2\mu_i}
+ \sum_i\left(\frac{\kappa}{2}|\mathbf S_i|^2
+ \frac{b}{4}|\mathbf S_i|^4\right),
\]

and `TSPINNVT` applies the symmetric split

```text
NHC(1/2) -> kick(1/2) -> drift(1) -> kick(1/2) -> NHC(1/2)
```

Run it from the repository root:

```bash
python examples/spin/tspin-nvt/run.py --steps 200 --dt 0.001 \
  --temperature 300 --t-tau 0.05 --seed 20260902
```

The command reports the target temperature, final kinetic spin temperature,
maximum extended-energy deviation, inactive-site norms, and maximum atomic
coordinate change. The last three invariant diagnostics remain exact zero for
the default composition.

## Units

| Quantity | Unit |
| --- | --- |
| time, `dt`, and `t-tau` | ps |
| temperature | K |
| energy | eV |
| magnetic moment | \(\mu_B\) |
| spin momentum | eV ps / \(\mu_B\) |
| spin inertia | eV ps\(^2\) / \(\mu_B^2\) |
| magnetic generalized force | eV / \(\mu_B\) |

The initializer samples each active momentum component independently with
variance `inertia * kB * temperature`. It does not rescale the realization or
remove its mean. `TSPINNVT` contains no atomic position, atomic momentum, or
cell operator; external callbacks that mutate those arrays are outside this
fixed-lattice contract.
