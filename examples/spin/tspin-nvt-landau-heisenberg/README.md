# TSPIN NVT Landau--Heisenberg validation

This example performs two reference validations without modifying the TSPIN
integrator and without introducing a Monte Carlo implementation.

Layer 1 uses a periodic simple-cubic Landau--Heisenberg model with
`a=0.7 eV/mu_B^2`, `b=0.4 eV/mu_B^4`, and `J=0.25 eV/mu_B^2`. Its uniform
zero-temperature ferromagnetic magnitude is known analytically:

```text
m0 = sqrt((6 J - a) / b) = sqrt(2) mu_B.
```

The script checks the model-force residual at that state, then starts a 100 K
trajectory from random directions and reports whether it recovers alignment
and the analytic magnitude.

Layer 2 sets `a=-1 eV/mu_B^2`, `b=1 eV/mu_B^4`, and
`J=0.001 eV/mu_B^2`. Thus `b/J=1000` and the onsite term closely constrains
each spin to unit length. It measures finite-size magnetization, Binder
cumulant, susceptibility, energy, heat capacity, and moment-length statistics
around the published simple-cubic classical Heisenberg result

```text
J / (kB Tc) = 0.693035(37), or kB Tc / J = 1.4429289.
```

The reference is K. Chen, A. M. Ferrenberg, and D. P. Landau,
[Phys. Rev. B 48, 3249 (1993)](https://doi.org/10.1103/PhysRevB.48.3249),
for the Hamiltonian `H = -J sum_<i,j> S_i . S_j` on a simple-cubic lattice.
This is the same exchange sign, bond-counting convention, and coordination
used here.

Run both layers:

```bash
python examples/spin/tspin-nvt-landau-heisenberg/run.py
```

The default critical benchmark uses `L=6,8,10`, reduced temperatures
`kBT/J=1.30,1.4429289,1.60`, 2000 burn-in steps, and 3000 sampling steps.
The reference timestep is fixed at `0.001 ps`; the CLI intentionally does not
offer a timestep override for this validation result.
These small sizes provide a practical regression benchmark, not a replacement
for the large-lattice finite-size scaling calculation in the literature.
Passing the Binder-crossing check requires every adjacent simulated size pair
to cross within 10% of the reference. A missing crossing is reported as a
physics-criterion failure even when the trajectory remains numerically stable.
In particular, a single short deterministic trajectory per state point can
have substantial burn-in and autocorrelation error near the critical point;
the printed observables and individual criteria should therefore be retained,
not reduced to the final Boolean label.
The two layers use separate dynamical parameters. The `L=4` high-exchange
random ground-state run uses inertia `0.02 eV ps^2/mu_B^2` and thermostat
timescale `0.12 ps`; the critical benchmark uses `0.0002 eV ps^2/mu_B^2` and
`0.05 ps` to accelerate angular equilibration. These parameters change the
dynamics but not the target canonical configurational distribution.

The example supplies immutable analytic nearest-neighbor bonds because the
lattice is fixed and exactly known. This avoids rebuilding and deduplicating
the same periodic neighbor list at every force evaluation.

With seed `20260903`, Layer 1 passes: the uniform force residual is
`3.33e-16 eV/mu_B`; after 5000 steps the normalized alignment is `0.998461`,
the mean local length is `1.449657 mu_B`, and the maximum extended-energy
drift is `4.932%` of `N kB T`.

With seed `20260903`, the measured `L=6/8` Binder crossing is `1.554249`
(7.715% above the reference), while `L=8/10` has no crossing in the sampled
temperature window. The current short critical benchmark is therefore
failed/inconclusive (`Critical benchmark passed: False`) rather than a
reproduction of the published critical temperature. All three sizes
nevertheless have higher magnetization at `kBT/J=1.30` than at `1.60`; the
maximum local-length RMS deviation is 2.12%; and the maximum normalized
extended-energy drift is 0.16%. The separate numerical-integrity result is
`True`.

For numerical integrity, the script inspects the spin coordinates and momenta
and all Nose--Hoover-chain arrays for finite values, checks that atomic
positions remain fixed, and samples the extended Hamiltonian. It requires the
maximum drift to stay below 5% of the extensive thermal scale `N kB T`.
The fixed-length criterion uses the RMS of `|S|-1` over all sites and sampling
times; a mean length near one is not sufficient by itself.

Physical pass/fail labels are reported as observations. The process exit code
indicates numerical integrity: finite physical/NHC arrays, fixed atomic
coordinates, and bounded extended-energy drift. A failed physics criterion
remains available for diagnosis rather than being hidden by an aborted command.
