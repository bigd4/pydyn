# Harmonic TSPIN NVE smoke example

This example evolves one unconstrained Cartesian magnetic moment on a fixed,
nonperiodic lattice with the harmonic Hamiltonian

\[
H(\mathbf{S}, \boldsymbol{\pi}) =
\frac{|\boldsymbol{\pi}|^2}{2\mu} +
\frac{\kappa}{2}|\mathbf{S}|^2.
\]

It uses `LandauHeisenbergForceModel(a=kappa, b=0, J=0)` and the symmetric
`TSPINNVE` kick--drift--kick integrator. The initial spin and conjugate momentum
are both placed on the x axis.

Run it from the repository root:

```bash
python examples/spin/tspin-harmonic/run.py --steps 200 --dt 0.005
```

## Units and interpretation

TSPIN uses the following PyDyn units:

| Quantity | Unit |
| --- | --- |
| time and `dt` | ps |
| energy and Hamiltonian | eV |
| magnetic moment `spin` | \(\mu_B\) |
| spin momentum `momentum` | eV ps / \(\mu_B\) |
| spin inertia `inertia` | eV ps\(^2\) / \(\mu_B^2\) |
| magnetic generalized force | eV / \(\mu_B\) |
| harmonic stiffness `kappa` | eV / \(\mu_B^2\) |

The Cartesian spin is deliberately not projected onto a sphere: its magnitude
is a dynamical coordinate and normally changes during this trajectory. The
positive inertia controls a fictitious TSPIN sampling time scale; it is not
automatically a physical LLG inertia.

The command reports the initial and final conserved energies, the largest
absolute energy deviation over the trajectory, and the initial and final spin
magnitudes.
