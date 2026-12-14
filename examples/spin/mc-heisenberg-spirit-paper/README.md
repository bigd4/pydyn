# Fixed-Length Heisenberg MC / Spirit Paper Benchmark

This example validates PyDyn's fixed-length `SpinRotationMove` against the
published Monte Carlo benchmark in G. P. Müller et al.,
[Phys. Rev. B 99, 224414 (2019)](https://doi.org/10.1103/PhysRevB.99.224414).
It does not install or call Spirit.

The reference is a periodic simple-cubic ferromagnet with unit spins and

```text
H = -J sum_<i,j> S_i . S_j
J = 1 meV = 0.001 eV
```

The paper quotes the theoretical `Tc = 16.71 K`, obtains `Tc = 16.60 K` and
critical exponent `b = 0.33` from its MC magnetization fit, and reports a
Binder-cumulant intersection at `16.5 +/- 0.25 K` for
`L = 10, 15, 20, 30`. At each temperature it uses 10,000 thermalization
sweeps followed by 100,000 samples.

## Staged validation

The default screening run retains three moderate sizes and four independent
seeds, but records fewer samples than the paper:

```bash
python examples/spin/mc-heisenberg-spirit-paper/run.py \
  --output-json mc-spirit-screening.json
```

It uses `L = 10, 15, 20`, temperatures from 14 to 19 K concentrated around
the transition, 2,000 burn-in sweeps, 10,000 sampling sweeps, and one recorded
sample per 10 sweeps. This is still a substantial calculation.

After locating the transition, reproduce the paper-like sampling near the
critical region. A single seed matches the per-temperature trajectory count
described in the paper:

```bash
python examples/spin/mc-heisenberg-spirit-paper/run.py \
  --sizes 10 15 20 30 \
  --temperatures 14 14.5 15 15.5 16 16.5 17 17.5 18 18.5 19 \
  --burn-in-sweeps 10000 \
  --sample-sweeps 100000 \
  --sample-interval 1 \
  --seeds 20260905 \
  --require-paper-match \
  --output-json mc-spirit-paper.json
```

The script reports magnetization, susceptibility, specific heat, energy per
site, Binder cumulant, acceptance rate, adjacent-size Binder crossings, and a
fit to `M(T) = A (1 - T/Tc)^b`. Contiguous block estimates are used for
standard errors. The JSON file retains parameters, block-derived results,
reference values, and integrity diagnostics.

Spirit's paper describes visiting every site once in random order per sweep;
PyDyn makes `N` random site selections with replacement. Both kernels obey the
same canonical target but have different autocorrelation and acceptance
histories, so the comparison is made between equilibrium observables rather
than step-by-step trajectories.

## GPU checkerboard accelerator

The example also provides an isolated `checkerboard` engine for paper-scale
fixed-length benchmarks on even periodic cubic cells. It updates the two
independent sublattices in batches on the GPU, while retaining the same
Hamiltonian, spherical-cap proposal, and Metropolis acceptance rule. It does
not replace the generic transactional sampler or add a second public backend.
The scheduling differs from Spirit's random sequential sweep, so validate
equilibrium observables rather than trajectories.

The approved single-size reproduction uses one `L = 30` chain at six
temperatures. Four points below the transition constrain the critical fit,
and two points bracket the transition and disordered phase:

```bash
python examples/spin/mc-heisenberg-spirit-paper/run.py \
  --engine checkerboard \
  --sizes 30 \
  --temperatures 14 15 15.5 16 16.5 18 \
  --burn-in-sweeps 10000 \
  --sample-sweeps 100000 \
  --sample-interval 1 \
  --seeds 20260905 \
  --require-paper-match \
  --output-json mc-spirit-l30.json
```

For a single size, `--require-paper-match` checks the published critical
magnetization fit and fixed-spin invariant. It deliberately does not claim a
Binder-cumulant finite-size crossing, which requires multiple lattice sizes.
Odd periodic sizes remain available through the default `generic` engine but
are rejected by the two-color checkerboard engine.

### Recorded `L = 30` result

The six-temperature command above was run with seed `20260905`. The complete
machine-readable result is in
[`results/l30-six-temperatures.json`](results/l30-six-temperatures.json).
It gave `Tc = 16.8380 K`, `b = 0.33156`, and `A = 1.00373`, compared with the
paper's MC values `Tc = 16.60 K` and `b = 0.33`. The maximum spin-length error
was `2.22e-16`, the final energy-cache discrepancy was `1.00e-12 eV`, and the
atomic coordinates were unchanged.

| Temperature (K) | Magnetization | Binder cumulant | Energy/site (eV) |
| ---: | ---: | ---: | ---: |
| 14.0 | 0.556262 | 0.666444 | -1.51952477e-3 |
| 15.0 | 0.481323 | 0.666138 | -1.35583651e-3 |
| 15.5 | 0.433717 | 0.665781 | -1.26584191e-3 |
| 16.0 | 0.371112 | 0.664760 | -1.16784873e-3 |
| 16.5 | 0.269061 | 0.656227 | -1.05629606e-3 |
| 18.0 | 0.035262 | 0.447325 | -8.29499842e-4 |

## Pass criteria and interpretation

For a complete comparison, every adjacent simulated size pair must have a
Binder crossing. Crossings and the fitted `Tc` must lie within 5% of the
published reference, the fitted exponent must be within 0.15 of `0.33`, and
the maximum spin-length error must be below `2e-12`.

`--require-paper-match` makes an incomplete or failed comparison return a
nonzero exit code. Without that flag, only numerical-integrity failures affect
the exit code, so deliberately short smoke runs can be used without claiming
scientific validation.

Small periodic cells below `L=3` are rejected because periodic images make
nearest-neighbor bond multiplicities ambiguous. A single small lattice can
test numerical behavior, but it cannot establish the bulk critical
temperature; this is why the formal result requires multiple sizes.
