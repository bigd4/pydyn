# Four PIMD ensembles with Cu and EMT

Run from the repository root in a PyDyn CUDA environment with ASE installed.
ASE builds the four-atom periodic Cu cell with `bulk("Cu", cubic=True)` and
provides EMT through PyDyn's `EMTForceModel`. The example runs offline with
this generated cell and writes its results to the terminal.

```bash
PYTHONPATH=. python examples/dynamics/pimd-ensembles/run.py --ensemble nve --steps 8
PYTHONPATH=. python examples/dynamics/pimd-ensembles/run.py --ensemble nvt --steps 8
PYTHONPATH=. python examples/dynamics/pimd-ensembles/run.py --ensemble npt --steps 8
PYTHONPATH=. python examples/dynamics/pimd-ensembles/run.py --ensemble nph --steps 8
```

The defaults are four beads, 300 K, a 0.25 fs step and trajectory seed 2026.
All four use Cayley propagation for the ring's internal modes. The PILE-L
centroid damping time is 0.1 ps in NVT and NPT. The pressure modes use a static
1 GPa hydrostatic target and a 1 ps piston damping time.

| Mode | Beads and cell | Mode-specific output |
| --- | --- | --- |
| `nve` · `PIMDNVE` | Beads follow Hamiltonian dynamics in a fixed cell. | `H_RP_eV` is the ring-polymer Hamiltonian in eV, including kinetic and potential energies summed over the beads and the ring-spring energy. |
| `nvt` · `PIMDNVT` | PILE-L thermostats the beads in a fixed cell. | Follow `PE_eV` and `K_cv_eV` as the beads exchange heat with the bath. |
| `npt` · `PIMDMTKNPT` | PILE-L thermostats the beads. An isotropic MTK piston with a Nosé–Hoover chain scales all three cell directions together. | `volume_A3` and `pressure_GPa`. |
| `nph` · `PIMDMTKNPH` | The same isotropic MTK piston and its Nosé–Hoover chain control the cell. The beads evolve without a particle thermostat. | `volume_A3`, `pressure_GPa` and the extended enthalpy `H_ext_eV` in eV. |

In NVE and NPH the reference temperature sets the initial bead distribution
and the ring-spring frequencies. In NPH it also sets the piston bath.
At the static temperature and pressure targets used here, the NPH extended
enthalpy includes the ring-polymer Hamiltonian divided by the bead count,
piston kinetic energy, piston-chain energy and external work relative to the
initial cell.

Each mode prints the initial and final step, elapsed time `time_ps` in ps,
bead-averaged physical potential `PE_eV` in eV, centroid-virial kinetic energy
estimate `K_cv_eV` in eV and cell matrix `box_A` in Å. In the pressure modes,
`volume_A3` is the cell volume in Å³ and `pressure_GPa` is the instantaneous
centroid-virial pressure in GPa, positive in compression.
Use these eight-step runs to check that the example runs and the outputs are
finite. Estimating equilibrium pressure requires a longer, equilibrated
trajectory.

[English manual](../../../docs/user_manual.md#fixed-cell-path-integral-md) ·
[中文手册](../../../docs/user_manual_zh.md#固定晶胞路径积分分子动力学)
