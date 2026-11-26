# PIMD with a coordination-number umbrella (single window)

Path-integral MD in fixed-box NVT with a harmonic restraint on a **coordination-number**
collective variable evaluated at the ring-polymer **centroid**.

```bash
python examples/dynamics/pimd-coordination-umbrella/run.py \
    --structure model.lammps-data --model-file best.pt \
    --target 180 --sigma 5 --temperature 1400 \
    --beads 8 --dt-fs 0.2 --steps 500
```

`--target` is the restraint centre in CV units (PLUMED's `RESTRAINT AT=`); `--sigma` is
the desired CV width, and the spring constant is derived as `kappa = kT/sigma^2`.

## Why sigma and not kappa

A raw `kappa` is easy to get catastrophically wrong: `kappa=1.0` on a 256-atom system
drives the bias to tens of keV and the run dies in a geometry check far from the actual
mistake. Stating a width in CV units is how windows are planned, so that is what the
example asks for. If the bias energy still exceeds `--energy-limit`, a warning is printed.

## The bias

```
H_bias = P * V(CV(q_c))      V(x) = 0.5 * kappa * (x - target)^2
U_bias = H_bias / P = V(CV(q_c))
```

Every bead receives the same force, and the bias contributes nothing between beads.
The CV is a **count** (0..N), not an average.

## What it prints

```
CV now           : value at the final centroid
bias energy (eV) : 0.5*kappa*(CV-target)^2
|bias force| max : eV/A
```

**This is one window's sampling state, not a free-energy estimate.** A production profile
needs many windows plus reweighting, which this example deliberately does not do.

## Not supported here

- **Free-energy / reweighting** — separate work; `SIGMA` in any downstream analysis must
  match the counting convention (`SIGMA = 0.1*N` for counts, `SIGMA/N` for the 0..1
  average).
- **Multiple windows** — a caller-side loop; each window is an independent `Simulation`.
- **NPT, checkpoint/restart, adaptive biasing** — outside this slice.
- **PLUMED's `MORE_THAN1`** — not included, because the production deck uses
  `ARG=cn.between-1`; `cn.morethan-1` is a different quantity.

## Pair list

`pairs_provider` builds a directed minimum-image list with an O(N²) scan. That is fine for
a demonstration of a few hundred atoms and is **not** production practice: the engine
already builds a cell list, and the provider hook exists so a real run can pass the
engine's pairs without changing the bias. A half (`i<j`) list is refused by the CV,
because it would halve the coordination number silently.
