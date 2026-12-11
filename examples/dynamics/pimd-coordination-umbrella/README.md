# Fixed-cell PIMD with a coordination umbrella

Run a four-bead `PIMDNVT` window on a periodic H₂ dimer with ASE EMT. The
example needs PyDyn's CUDA environment and Torch. It requires no model weights.
Run from the repository root.

```bash
PYTHONPATH="$PWD" python examples/dynamics/pimd-coordination-umbrella/run.py \
  --target 0.8 --kappa 0.2 --beads 4 --temperature 300 --dt-fs 0.2 --seed 2026 \
  --steps 10 --log-every 2 --colvar workspace/pimd-umbrella/COLVAR \
  --trajectory workspace/pimd-umbrella/centroid.extxyz
```

`--target` sets the window center in count units and `--kappa` sets the
spring constant in eV/count². You can supply `--sigma` in count units in
place of `--kappa` to set `kappa = kB*T/sigma**2`. With `--structure`, supply
an ASE-readable configuration with a nonsingular cell, the intended PBC
flags and elements supported by ASE EMT.

The CV sums Gaussian interval weights of the smooth per-atom coordination.
`--d0` and `--dmax` set the bond switch distances in Å, with defaults 0.8
and 1.1. The interval spans 0.8 to 1.2 in coordination units with a Gaussian
width of `0.2*(1.2-0.8)`. The pair list comes from the current unwrapped bead
mean, with the box and periodic axes applied to interatomic displacements.

At the selected step interval, `COLVAR` records `time` in ps, `cnb` in count
units and `umb.bias` in kJ/mol. The optional trajectory records one centroid
frame per row. The terminal outputs `CV`, bead-averaged physical `PE`, and
effective `U_bias` at the final step. Both terminal energies use eV.
`U_bias = 0.5*kappa*(CV-target)**2` and the ring potential gains `P*U_bias`.
The logger starts a new file on its first recorded step. Use a separate path
for each window. Saved centroid frames can initialize a fresh simulation.

[English manual](../../../docs/user_manual.md#fixed-cell-centroid-umbrella-sampling) ·
[中文手册](../../../docs/user_manual_zh.md#固定盒质心伞形采样)
