"""PIMD with a static centroid umbrella (route B).
带静态质心 umbrella 的 PIMD（路线 B）。

The physical coordinate of a ring polymer is the centroid ``q_c = mean_b(q_b)``.  Route B
adds the bias to the ring Hamiltonian as ``H_bias = P * V(q_c)``, so every bead feels the
same force ``-grad V(q_c)`` and each bead carries energy ``V(q_c)``.  The bead average is
``V(q_c)``, which is the effective bias ``U_bias = H_bias / P``; the bead sum is
``H_bias`` itself.

环聚合物的物理坐标是质心 ``q_c = mean_b(q_b)``。路线 B 以 ``H_bias = P * V(q_c)`` 加入偏置，
因此每个 bead 感受同一个力 ``-grad V(q_c)``，每个 bead 携带能量 ``V(q_c)``。bead 平均是
``V(q_c)``，即有效偏置 ``U_bias = H_bias/P``；bead 求和是 ``H_bias`` 本身。

The force is **not** divided by P again: the chain-rule ``1/P`` from ``dq_c/dq_b`` is
already cancelled by the P in the ring term.
力**不再**二次除以 P：``dq_c/dq_b`` 的链式 ``1/P`` 已被环势里的 P 抵消。

This example is fixed-box NVT only.  Biased NPT is not supported: the barostat consumes
the force *and* the virial through an affine cell path, which needs its own derivative
and neighbour-timing verification.
本示例只做固定盒 NVT。带偏置的 NPT 尚不支持：恒压器在仿射盒子路径下同时消费力与维里，
需要单独的应变导数与邻居时序验证。
"""

import argparse

import cupy as cp
import torch
from ase.io import read

from pydyn import (
    ForceEvaluator,
    OptimizedMiaoForceModel,
    RingPolymerExtension,
    SimulationContext,
    State,
    VerletCudaNeighborList,
)
from pydyn.bias.centroid import CentroidBiasBeadEvaluator, HarmonicUmbrella
from pydyn.constants import Constants
from pydyn.dynamics import (
    BeadForceEvaluator,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--model-file", required=True,
                        help="HotPP model file; the example runs on one such model")
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--umbrella-k", type=float, default=0.0,
                        help="spring constant in eV/Angstrom^2; 0 disables the bias")
    parser.add_argument("--umbrella-center", type=float, nargs=3,
                        default=(0.0, 0.0, 0.0),
                        metavar=("X", "Y", "Z"),
                        help="umbrella centre in Angstrom, applied to every atom")
    args = parser.parse_args()

    if args.beads < 1 or args.steps < 1 or args.dt_fs <= 0.0:
        parser.error("require beads >= 1, steps >= 1 and dt-fs > 0")
    if args.umbrella-k < 0.0:
        parser.error("umbrella-k must be non-negative")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp.random.seed(args.seed)

    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    neighbor = VerletCudaNeighborList(
        atoms.get_global_number_of_atoms(), 64, float(model.cutoff), skin=args.skin
    )
    provider = OptimizedMiaoForceModel(
        neighbor, model, runtime_properties=(POTENTIAL_ENERGY, FORCES, VIRIAL)
    )
    evaluator = ForceEvaluator.from_model(provider)

    state = State().from_atoms(atoms)
    extension = RingPolymerExtension(
        P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
    )
    state.register_extension(extension)
    context = SimulationContext(target_temp=args.temperature, constraints=[])

    inner = BeadForceEvaluator(evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL))
    bias = HarmonicUmbrella(k=args.umbrella_k,
                            center=cp.asarray(args.umbrella_center)[None, :])
    # A zero umbrella is still wrapped: it must reproduce the unbiased run exactly,
    # which is the cheapest check that the merge itself adds nothing.
    # 即使 k=0 也照样包装：它必须与无偏运行逐位相同，这是"合并本身不引入任何东西"的最廉价检验。
    ensemble = PIMDNVT(CentroidBiasBeadEvaluator(inner, bias),
                       tau=args.tau, seed=args.seed)

    simulation = Simulation(
        state, context, args.dt_fs * 0.001,
        [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
        ensemble,
    )
    simulation.run(args.steps)

    # Two packets at the same geometry: the inner one never carries the bias.
    # 同一几何下的两个力包：内层那个永远不含偏置。
    physical = inner.compute(state, context)
    composed = ensemble.force_evaluator.compute(state, context)
    physical_pe = float(cp.mean(physical.energy))
    composed_pe = float(cp.mean(composed.energy))
    u_bias = composed_pe - physical_pe

    centroid = cp.asarray(extension.bead_r).mean(axis=0)
    print(f"beads            : {args.beads}")
    print(f"dt (fs)          : {args.dt_fs}")
    print(f"umbrella k       : {args.umbrella_k:.6f} eV/A^2")
    print(f"umbrella centre  : {tuple(args.umbrella_center)} A")
    print(f"centroid |q_c|   : {float(cp.linalg.norm(centroid)):.6f} A")
    print()
    # The three energies are kept apart on purpose: ``PE`` from the composed packet is
    # not the bare physical potential, and a caller who reweights must use U_bias.
    # 三种能量刻意分开：合成力包的 ``PE`` 不是裸物理势；重加权必须用 U_bias。
    print(f"PE physical (eV) : {physical_pe:.6f}   (bare potential, no bias)")
    print(f"U_bias (eV)      : {u_bias:.6f}   (H_bias/P = V(q_c), for reweighting)")
    print(f"PE composed (eV) : {composed_pe:.6f}   (physical + U_bias; not the bare PE)")
    print(f"H_bias (eV)      : {u_bias * args.beads:.6f}   (P * V(q_c), the ring term)")
    print()
    print(f"checkpoint       : not supported with a bias; see the README")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
