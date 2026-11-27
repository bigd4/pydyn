"""PIMD with a coordination-number umbrella on the centroid (single window).

The bias adds ``H_bias = P * 0.5*kappa*(CV - target)^2`` to the ring Hamiltonian at
the centroid (so the effective physical bias is ``U_bias = H_bias / P = 0.5*kappa*(CV - target)^2``
and every bead receives the same centroid force).  This is the shape of one umbrella
window; a production free-energy run is many of these plus reweighting, which is not done here.

偏置以 ``H_bias = P * 0.5*kappa*(CV−target)^2`` 加入环哈密顿量的质心项（等效物理偏置能为
``U_bias = H_bias / P = 0.5*kappa*(CV−target)^2``，因此每个 bead 收到同一个质心力）。
这是单个 umbrella 窗口的形态；生产的自由能计算是很多个这样的窗口加重加权，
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


def directed_pairs(mask):
    """Directed pair list from an (N, N) boolean array, as torch int64.

    A half list would halve the coordination number silently, so both orientations are
    emitted -- that is what the mask already contains, since the distance test is applied
    to every ordered pair.

    由 (N,N) 布尔数组生成有向对表。半表会静默让配位数减半，所以两个方向都要有——掩码本身
    就是对每个有序对判距离，因此天然满足。
    """
    import numpy as np

    indices = np.argwhere(np.asarray(mask))
    return torch.as_tensor(indices, dtype=torch.long)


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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--target", type=float,
                       help="restraint centre in CV units (PLUMED: RESTRAINT AT=)")
    group.add_argument("--target-offset", type=float,
                       help="centre placed this far (in CV units) from the initial CV. "
                            "Useful when the CV scale of a new system is unknown: aiming "
                            "at an absolute number picked from another system can leave "
                            "the spring at zero bias and verify nothing.")
    parser.add_argument("--sigma", type=float, required=True,
                        help="desired CV width; kappa is derived as kT/sigma^2")
    parser.add_argument("--d0", type=float, default=0.8,
                        help="switch lower edge in Angstrom (PLUMED D_0=0.08 nm)")
    parser.add_argument("--dmax", type=float, default=1.1,
                        help="switch upper edge in Angstrom (PLUMED D_MAX=0.11 nm)")
    parser.add_argument("--energy-limit", type=float, default=10.0,
                        help="warn if initial bias energy exceeds this value (eV)")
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

    import numpy as np
    pbc_arr = np.asarray(atoms.get_pbc(), dtype=bool)
    cell_arr = np.asarray(atoms.cell.array, dtype=float)
    if not bool(np.all(pbc_arr)):
        raise SystemExit(
            "pimd-coordination-umbrella requires full 3D PBC (pbc=[True, True, True])."
        )
    off_diag = cell_arr - np.diag(np.diag(cell_arr))
    if np.max(np.abs(off_diag)) > 1e-8 or np.any(np.diag(cell_arr) <= 0.0):
        raise SystemExit(
            "pimd-coordination-umbrella's O(N^2) pairs_provider only supports orthogonal positive-diagonal cells."
        )

    state = State().from_atoms(atoms)
    extension = RingPolymerExtension(
        P=args.beads, T_ref=args.temperature, nm_factor=cp.ones(args.beads)
    )
    state.register_extension(extension)
    context = SimulationContext(target_temp=args.temperature, constraints=[])

    cv = MolecularCount(
        n_atoms, LessThanCubic(args.d0, args.dmax), normalize=False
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
        return directed_pairs(cp.asnumpy(mask))

    if args.target is None:
        # Resolve the offset against the initial *centroid*.  ``bead_r`` is not populated
        # until the simulation initializes, and the restraint has to exist before that, so
        # the centroid comes from ``state.r`` -- which is exactly the centroid the bias
        # will evaluate at.
        # 用初始**质心**解析偏移量。``bead_r`` 在模拟初始化前尚未填充，而 restraint 必须在那
        # 之前存在，因此质心取自 ``state.r``——正是偏置将来求值的位置。
        initial = cp.asarray(state.r)
        initial_pairs = pairs_provider(initial, state.box)
        initial_cv = float(
            cv(
                torch.as_tensor(cp.asnumpy(initial), dtype=torch.float64),
                torch.as_tensor(cp.asnumpy(state.box), dtype=torch.float64),
                torch.as_tensor(initial_pairs, dtype=torch.long),
            )
        )
        if initial_cv <= 0.0:
            # A coordination-number CV needs neighbours inside the switch window.  On a
            # perfect lattice with nearest neighbours beyond D_MAX the CV is identically
            # zero, and building a target from it produces a meaningless number instead of
            # an error -- so say what is wrong.
            # 配位数 CV 需要 switch 窗口内有邻居。最近邻超过 D_MAX 的理想晶格上 CV 恒为零，
            # 据此构造 target 只会得到一个无意义的数而不是报错，所以这里明说。
            raise SystemExit(
                "the coordination CV is zero on the initial centroid, so this restraint "
                "would do nothing. Two different causes look identical here: (a) no "
                f"neighbour within the switch upper edge {args.dmax} A, or (b) neighbours "
                "present but each atom's coordination number falls outside the bead "
                "window lower=0.8 upper=1.2. Check both -- a dense lattice fails (b) "
                "while a perfect molecular crystal can fail (a)."
            )
        target = initial_cv + args.target_offset
        print(f"initial CV       : {initial_cv:.4f}  -> target {target:.4f}")
    else:
        target = args.target

    restraint = CoordinationRestraint.from_sigma(
        cv, target=target, sigma=args.sigma, temperature=args.temperature,
        energy_limit=args.energy_limit,
    )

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
    print(f"target (CV)      : {target:.4f}")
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
