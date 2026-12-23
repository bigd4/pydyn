# Ring polymers

## Propagation and pressure

- Evolve [unwrapped beads](../../../docs/developer_manual.md#fixed-cell-ring-polymer-dynamics)
  with physical masses. Publish means to State.
  Centroid mode is `sqrt(P) * mean`. Constrain centroids alone. For Cayley,
  keep one full rotation between half kicks.
- With `RemoveCOMMomentum`, subtract one `kB*T/V` from `p_prim` for the
  whole system at any bead count. Use actual centroid momenta in `stress_cv`.
  One-bead `p_cv` must recover classical mechanical pressure.
- Scalar and batch paths recheck neighbors per bead even with scheduled checks
  off. Keep distinct images and own results and graph inputs before reuse.

## Seeds and restart

- `Simulation.trajectory_seed` separates ring initialization and PILE-L streams.
  Bind PILE-L once per identity from `op_list` before first integration.
  Respect explicit seeds and RNGs. On CUDA by default, the initializer uses
  the CuPy global stream and each PILE-L seeds its checkpointable RNG from
  it. Explicit NumPy RNGs draw on the host.
- For [MTK](../../../docs/developer_manual.md#variable-cell-ring-polymer-dynamics)
  set each inertia to `P * state.n_global * kB * T_ref * tau_i**2`.
  Check populated arrays against `(P, state.local.n_owned, 3)`. Reject
  incompatible mass conventions before initializers change any momenta.
  Check sampling temperature against the piston before drawing noise. Preserve
  binding across copies and bath changes. Restore implicit `T_ref` from the ring.
  Check explicit values against the saved reference.

## Cell and bias

- Apply [MTK checks](../ensembles/AGENTS.md#classical-mtk) to normals and shear.
  Affine flow acts on centroids only. Drive the piston with the public
  centroid-virial numerator, active-normal MTK correction and static work
  gradient or scheduled stress. NPH keeps the Nosé–Hoover piston chain,
  omits PILE-L and reports `H_RP/P + K_piston + E_chain + W_ext` for static
  temperature and active stress. Inactive schedules leave work intact.
- Reject centroid bias in MTK before initialization or propagation. For a
  [fixed-cell umbrella](../../../docs/developer_manual.md#centroid-umbrella-force-and-observation-contracts),
  add `P*V` to the ring and `-grad(V)` per bead. Own merged results. Keep
  physical routes and cache. Use the current centroid and FP64 image
  selection and subtraction. Log `PE`, `U_bias` and `CV` from the evaluated
  frame after exact coordinate, cell and PBC checks without requesting forces.
  Keep generic bias Torch-free.
