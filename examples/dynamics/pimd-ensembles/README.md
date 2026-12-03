# PIMD Ensembles & Restart

Unified path-integral MD (RPMD) example covering all available PIMD ensembles and
checkpoint/restart verification through the standard `Simulation` interface:

| `--ensemble` | Class | Description | Checkpoint |
|---|---|---|---|
| `nve` | `PIMDNVE` | Free ring + physical forces | Not in schema |
| `nvt` | `PIMDNVT` | PILE-L thermostat (`seed=`) | Supported |
| `npt` | `PIMDNPT` | Isotropic BZP barostat | Supported |
| `npt-mtk` | `PIMDMTKNPT` | Anisotropic / coupled / shear MTK barostat + PILE-L | Not yet |
| `nph` | `PIMDMTKNPH` | Anisotropic / coupled / shear MTK barostat (no particle thermostat) | Not yet |

## Run an ensemble

The default backend loads an eager MiaoNet through `OptimizedMiaoForceModel`
and requires HotPP's `hotpp.inference.PreparedInference`. The `torchscript`
backend uses `MiaoForceModel` with an atomic-number-indexed HotPP export.
For a non-spin multi-graph export, set `--bead-batch-size` to group beads
in one forward. The default is 1. The optional `--bead-batch-max-edges`
caps directed edges per forward, including a single-bead forward. Strict restart
checks both enabled limits even when only a model fingerprint was supplied.

```bash
# NVT
python examples/dynamics/pimd-ensembles/run.py \
    --ensemble nvt --beads 8 --temperature 300 \
    --structure cell.xyz --model-file model.pt

# NVT with groups of up to four beads in the same HotPP forward
python examples/dynamics/pimd-ensembles/run.py \
    --ensemble nvt --beads 8 --temperature 300 \
    --structure cell.xyz --model-file ase-model.pt \
    --force-backend torchscript --bead-batch-size 4

# Full triclinic MTK NPT with shear stress
python examples/dynamics/pimd-ensembles/run.py \
    --ensemble npt-mtk --barostat tri --pressure-gpa 5.0 --shear-gpa 1.0 \
    --beads 4 --temperature 300 --dt-fs 0.2 --steps 400 \
    --structure cell.xyz --model-file model.pt

# Anisotropic MTK NPH
python examples/dynamics/pimd-ensembles/run.py \
    --ensemble nph --barostat aniso --pressure-gpa 35.0 \
    --beads 4 --temperature 300 --dt-fs 0.2 --steps 400 \
    --structure cell.xyz --model-file model.pt
```

For `npt-mtk` and `nph`, `--barostat` selects `iso`, `aniso`, `tri`, `xy`, `xz`, `yz`,
or `z-only`. Quote **`K_cv`** and **`p_cv`** for physical kinetic energy and pressure.
Note `omega_max = 2P/(beta*hbar)`, so the stable timestep shrinks as `1/P`.

## Checkpoint, resume, and restart verification

For `nvt` and `npt`, you can save and resume explicitly:

```bash
python examples/dynamics/pimd-ensembles/run.py \
    --ensemble npt --beads 8 --pressure-gpa 0.5 --steps 100 \
    --save-checkpoint run.ckpt --structure cell.xyz --model-file model.pt \
    --model-fingerprint "$(sha256sum model.pt | cut -d' ' -f1)"

python examples/dynamics/pimd-ensembles/run.py \
    --ensemble npt --beads 8 --pressure-gpa 0.5 --steps 100 \
    --resume-from run.ckpt --structure cell.xyz --model-file model.pt \
    --model-fingerprint "$(sha256sum model.pt | cut -d' ' -f1)"
```

Each command computes the fingerprint from its own model file. A stamped checkpoint
requires matching model identity on strict resume. Pass the checkpoint directory to
both commands. Existing v2 directories and the v3 snapshot layout use the same CLI.

The self-contained acceptance check (`--verify-restart`) compares a
checkpointed-and-resumed trajectory against an uninterrupted run (bead coordinates,
momenta, cell, clock, noise counters, and mismatched-`dt` refusal):

```bash
python examples/dynamics/pimd-ensembles/run.py \
    --ensemble npt --beads 8 --pressure-gpa 0.5 \
    --steps 100 --resume-steps 20 --verify-restart \
    --structure cell.xyz --model-file model.pt
```
