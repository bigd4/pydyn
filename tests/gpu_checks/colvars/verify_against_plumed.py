"""Check our coordination CV against PLUMED's ``cn.between-1`` on real frames.

The reference data lives with the sampling project that owns it and is **not** copied into
this repository: 31 frames of 1024 atoms plus the COLVAR column PLUMED produced from them.
Run this by pointing ``--frames`` and ``--colvar`` at that directory.

参照数据留在拥有它的采样项目里，**不**复制进本仓库：31 帧 × 1024 原子，以及 PLUMED 在这些
帧上产出的 COLVAR 列。运行时用 ``--frames`` 与 ``--colvar`` 指向那个目录。

What this validates is not the interface but our reading of PLUMED's semantics: the bead
window is a difference of two erf terms with width ``SMEAR*(UPPER-LOWER)``, and the
quantity is a count.  A centred Gaussian is the mistake this is designed to catch.

这里验证的不是接口，而是我们对 PLUMED 语义的理解：bead 窗口是两个 erf 之差、宽度为
``SMEAR*(UPPER-LOWER)``，且该量是计数。中心高斯正是它要抓的错误。
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from ase.io import read

from pydyn.bias.base.colvar import CoordNum
from pydyn.bias.base.neighbor import PCVectorLB
from pydyn.bias.base.switch import LessThanCubic
from pydyn.bias.colvars import MolecularCount


def read_colvar_named(path):
    """Read a PLUMED COLVAR by column **name**. / 按列**名**读取 PLUMED COLVAR。

    Reading by index is how a sign gets flipped: ``cn.between-1`` is not column 2.
    按序号读是符号被弄反的原因：``cn.between-1`` 并不是第 2 列。
    """
    with open(path) as fh:
        first = fh.readline()
        names = first.split("FIELDS", 1)[1].split() if "FIELDS" in first else []
        rows = [[float(x) for x in line.split()] for line in fh if line.strip()]
    array = np.asarray(rows)
    return {name: array[:, i] for i, name in enumerate(names)}


def directed_pairs(pos, cell, cutoff):
    """Directed minimum-image pairs. / 有向最小镜像对表。"""
    pos = np.asarray(pos, dtype=float)
    lengths = np.diag(np.asarray(cell, dtype=float))
    n = pos.shape[0]
    delta = pos[:, None, :] - pos[None, :, :]
    delta -= np.rint(delta / lengths) * lengths
    distance2 = np.einsum("ija,ija->ij", delta, delta)
    np.fill_diagonal(distance2, np.inf)
    mask = distance2 < cutoff * cutoff
    return np.argwhere(mask).astype(np.int64)


class CentredGaussian(torch.nn.Module):
    """The wrong implementation, kept to show it is detectably wrong."""

    def __init__(self, n_atoms):
        super().__init__()
        self.vectors = PCVectorLB(internal_dtype=None)
        self.coord = CoordNum(n_atoms, LessThanCubic(0.8, 1.1), internal_dtype=None)

    def forward(self, pos, cell, pairs):
        cn = self.coord(self.vectors(pos, cell, pairs), pairs)
        return torch.exp(-0.5 * ((cn - 1.0) / 0.2) ** 2).sum().reshape(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", required=True, help="frames_A.xyz in Angstrom")
    parser.add_argument("--colvar", required=True, help="PLUMED COLVAR")
    parser.add_argument("--cutoff", type=float, default=1.1,
                        help="pair cutoff in Angstrom (>= D_MAX)")
    args = parser.parse_args()

    frames = read(args.frames, index=":")
    n_atoms = len(frames[0])
    colvar = read_colvar_named(args.colvar)
    reference = colvar["cn.between-1"]

    cv = MolecularCount(
        n_atoms, LessThanCubic(0.8, 1.1), lower=0.8, upper=1.2, smear=0.2,
        normalize=False, internal_dtype=None,
    ).double()
    wrong = CentredGaussian(n_atoms).double()

    rows = []
    for index, atoms in enumerate(frames):
        pos = torch.tensor(atoms.get_positions(), dtype=torch.float64)
        cell = torch.tensor(np.asarray(atoms.cell), dtype=torch.float64)
        pairs = torch.tensor(
            directed_pairs(pos.numpy(), cell.numpy(), args.cutoff), dtype=torch.long
        )
        ours = float(cv(pos, cell, pairs))
        theirs = float(wrong(pos, cell, pairs))
        rows.append((index, float(reference[index]), ours, theirs))

    ours = np.array([r[2] for r in rows])
    ref = np.array([r[1] for r in rows])
    bad = np.array([r[3] for r in rows])

    absolute = np.abs(ours - ref)
    relative = absolute / np.maximum(np.abs(ref), 1.0)
    centred = np.abs(bad - ref) / np.maximum(np.abs(ref), 1.0)

    print(f"  frames              : {len(rows)}  (N={n_atoms})")
    print(f"  max |ours - plumed| : {absolute.max():.6e}")
    print(f"  max relative        : {relative.max():.6e}")
    print(f"  reference range     : {ref.min():.1f} .. {ref.max():.1f}")
    print()
    print(f"  centred Gaussian would give relative {centred.max():.4f} "
          f"(max), i.e. it is detectably wrong")
    print()

    ok = relative.max() < 1e-5
    print("  RESULT:", "PASS" if ok else "FAIL")
    if not ok:
        worst = int(np.argmax(relative))
        print(f"  worst frame {worst}: plumed {ref[worst]:.6f} vs ours {ours[worst]:.6f}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
