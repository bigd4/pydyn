# Landau--Heisenberg Monte Carlo

This example samples a periodic simple-cubic magnetic lattice with the
standalone `MonteCarlo` driver. `--mode soft` uses the variable-length
Cartesian proposal; `--mode fixed` uses the fixed-magnitude rotation proposal.

```bash
python run.py --mode soft --temperature 500 --size 4 \
  --burn-in-sweeps 500 --sample-sweeps 1000 --sample-interval 5 --seed 20260904

python run.py --mode fixed --temperature 500 --size 4 \
  --burn-in-sweeps 500 --sample-sweeps 1000 --sample-interval 5 --seed 20260904
```

A sweep contains one attempted move per active magnetic site. An attempt is
one proposal plus its Metropolis decision. Neither quantity is physical time.
The fixed-lattice coordinates and the deliberately inactive sentinel site are
reported as invariants.

For the multi-seed MC/TSPIN configurational comparison, use:

```bash
python run.py --mode soft --temperature 500 --size 3 \
  --burn-in-sweeps 100 --sample-sweeps 200 --sample-interval 5 \
  --seed 20260904 --compare-tspin
```

The comparison uses four independent seeds and prints means, block standard
errors, normalized differences, and pass/fail for every observable. TSPIN MD
steps have physical time; MC moves do not. The comparison checks equilibrium
configurational statistics only and does not assign kinetic meaning to MC.
