"""PIMD with a coordination-number umbrella on the centroid (single window).

The bias multiplies nothing: it adds ``0.5*kappa*(CV - target)^2`` to the ring
Hamiltonian at the centroid, so every bead receives the same force.  This is the shape of
one umbrella window; a production free-energy run is many of these plus reweighting,
which is not done here.

偏置没有额外因子：它以 ``0.5*kappa*(CV−target)^2`` 在质心处加入环哈密顿量，因此每个 bead
收到同一个力。这是单个 umbrella 窗口的形态；生产的自由能计算是很多个这样的窗口加重加权，
本示例不做重加权。

Anything reported is one window's sampling statistics, never a free-energy estimate.
报告的内容只是单个窗口的采样统计，绝不是自由能估计。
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
from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.centroid import CentroidBiasBeadEvaluator
from pydyn.bias.colvars import CoordinationRestraint, MolecularCount
from pydyn.dynamics import (
    BeadForceEvaluator,
    PIMDNVT,
    RingPolymerInitializer,
    Simulation,
)
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


def directed_pairs(mask, n_atoms):
    """Directed pair list from a (N, N) boolean mask, in torch int64.

    A half list would halve the coordination number silently, so both orientations are
    emitted.

    由 (N,N) 布尔掩码生成有向对表；半表会把配位数静默减半，所以两个方向都发出。
    """
    idx = torch.nonzero(mask, as_tuple=False)
    return idx.to(torch.long)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True)
    parser.add_argument("--model-file", required=True)
    parser.add_argument("--beads", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1400.0)
    parser.add_argument("--dt-fs", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--skin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target", type=float, required=True,
                        help="restraint centre in CV units (PLUMED: RESTRAINT AT=)")
    parser.add_argument("--sigma", type=float, required=True,
                        help="desired CV width; kappa is derived as kT/sigma^2")
    parser.add_argument("--d0", type=float, default=0.8,
                        help="switch lower edge in Angstrom (PLUMED D_0=0.08 nm)")
    parser.add_argument("--dmax", type=float, default=1.1,
                        help="switch upper edge in Angstrom (PLUMED D_MAX=0.11 nm)")
    parser.add_argument("--max-neighbors", type=int, default=256)
    args = parser.parse_args()

    if args.beads < 1 or args.steps < 1:
        parser.error("require beads >= 1 and steps >= 1")
    if args.sigma <= 0.0:
        parser.error("sigma must be positive")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp.random.seed(args.seed)

    model = torch.load(args.model_file, map_location="cuda", weights_only=False)
    atoms = read(args.structure)
    n_atoms = atoms.get_global_number_of_atoms()
    neighbor = VerletCudaNeighborList(
        n_atoms, args.max_neighbors, float(model.cutoff), skin=args.skin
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

    cv = MolecularCount(
        n_atoms, LessThanCubic(args.d0, args.dmax), normalize=False
    )
    restraint = CoordinationRestraint.from_sigma(
        cv, target=args.target, sigma=args.sigma, temperature=args.temperature,
        energy_limit=10.0,
    )

    def pairs_provider(positions, cell):
        """Pairs for one geometry, directed.

        Built from the centroid geometry the bias is evaluated at -- a bead's pair list
        must not be reused, because the centroid has its own neighbours.

        This is an O(N^2) minimum-image scan, which is fine for a demonstration on a few
        hundred atoms and is **not** what a production run should do: the engine's
        neighbour machinery already builds a cell list, and wiring it in here would avoid
        the quadratic cost.  The interface takes pairs from outside precisely so that a
        real run can supply the engine's list without touching the bias.

        由偏置求值所用的质心几何构造；不能复用某个 bead 的对表，因为质心有自己的邻居。

        这是 O(N²) 的最小镜像扫描，几百原子做演示可以，**生产不该这么做**：引擎的邻居机制
        已经建了 cell list，接进来就没有二次开销。接口允许从外部传入对表，正是为了让真实运行
        能提供引擎的列表而不必改动偏置。
        """
        pos = cp.asarray(positions, dtype=cp.float64)
        cell_cp = cp.asarray(cell, dtype=cp.float64)
        lengths = cp.diag(cell_cp)
        delta = pos[:, None, :] - pos[None, :, :]
        delta -= cp.rint(delta / lengths) * lengths
        distance2 = cp.einsum("ija,ija->ij", delta, delta)
        cp.fill_diagonal(distance2, cp.inf)
        mask = distance2 < (args.dmax * args.dmax)
        return directed_pairs(cp.asnumpy(mask), n_atoms)

    ensemble = PIMDNVT(
        CentroidBiasBeadEvaluator(
            BeadForceEvaluator(evaluator, (FORCES, POTENTIAL_ENERGY, VIRIAL)),
            restraint,
            pairs_provider=pairs_provider,
        ),
        tau=args.tau,
        seed=args.seed,
    )
    simulation = Simulation(
        state, context, args.dt_fs * 0.001,
        [RingPolymerInitializer(rng=cp.random.default_rng(args.seed))],
        ensemble,
    )
    simulation.run(args.steps)

    if restraint.warning() is not None:
        print(f"WARNING: {restraint.warning()}")

    centroid = cp.asarray(extension.bead_r).mean(axis=0)
    pairs = pairs_provider(centroid, state.box)
    result = restraint.evaluate(cp.asnumpy(centroid), cp.asnumpy(state.box), pairs)

    print(f"beads            : {args.beads}")
    print(f"temperature (K)  : {args.temperature}")
    print(f"target (CV)      : {args.target}")
    print(f"sigma (CV)       : {args.sigma}")
    print(f"kappa            : {restraint.kappa:.6g} eV/CV^2")
    print()
    print(f"CV now           : {result['cv']:.4f}")
    print(f"bias energy (eV) : {result['energy']:.6f}   (0.5*kappa*(CV-target)^2)")
    print(f"|bias force| max : {abs(result['forces']).max():.6e} eV/A")
    print()
    print("note             : one window only; no free-energy estimate is produced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
