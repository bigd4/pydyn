# PIMD with a static centroid umbrella

Path-integral MD (RPMD) in fixed-box NVT with a harmonic bias on the **centroid** — route
B in the project's sampling plan.

Run:

```bash
python examples/dynamics/pimd-centroid-umbrella/run.py \
    --structure cell.xyz --model-file model.pt \
    --beads 8 --temperature 300 --steps 1000 \
    --umbrella-k 5.0 --umbrella-center 0 0 0
```

`--umbrella-k` is the spring constant in **eV/Å²** and `--umbrella-center` is in
**Ångström**; `k = 0` disables the bias. The bias is static: this example has no
deposition and no adaptive algorithm.

## What the bias means

The physical coordinate of a ring polymer is the centroid `q_c = mean_b(q_b)`. The
potential added to the ring Hamiltonian is

```
H_bias = P * V(q_c)        every bead feels the same force  -grad V(q_c)
U_bias = H_bias / P = V(q_c)      the effective bias used for reweighting
```

**The force is not divided by `P` a second time.** The chain-rule `1/P` from
`dq_c/dq_b` is already cancelled by the `P` in the ring term; dividing twice would shrink
every bias force by `P` and silently change the sampled distribution.

Consequences worth knowing:

- route B touches only the centroid mode — the bias contributes exactly zero force
  between beads, which a test checks directly;
- the umbrella confines the centroid of **every atom** to the same centre; it is not a
  collective variable in the sampling sense;
- `V(mean_b(s_b))` for a per-bead collective variable is a different quantity and must
  not be confused with this one.

## What it prints

```
PE physical (eV) : bare potential, no bias
U_bias (eV)      : H_bias/P = V(q_c), the quantity for reweighting
PE composed (eV) : physical + U_bias -- not the bare PE
H_bias (eV)      : P * V(q_c), the ring-Hamiltonian term
```

The composed `PE` is what the force packet carries; do not report it as the physical
potential energy.

## Not supported here

- **NPT.** The barostat consumes the force *and* the virial through an affine cell path;
  a biased NPT run needs its own strain derivative and neighbour-timing verification.
- **Checkpoint / restart.** `capture_simulation` refuses the run **at capture time**,
  not at restore: a checkpoint that omits the bias must never be written in the first
  place, or the file could be handed on and the omission discovered much later.
- **Adaptive biasing** (metadynamics, OPES) and **per-bead bias** (route A). Both are
  separate milestones; this example is the static centroid slice only.
- Equilibrium, convergence and any free-energy estimate: those are the user's scientific
  validation, not something this example asserts.
