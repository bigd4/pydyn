"""Neighbor list for small cells where cell edge < 2 * cutoff.
小胞近邻列表，适用于晶胞边长小于两倍截断半径的情况。

For small periodic cells, a single atom can appear as its own neighbor
through periodic images. This implementation explicitly enumerates all
image cells within cutoff range, making it correct for any cell size.
/ 对于小周期胞，一个原子可以通过周期镜像成为自身的近邻。
此实现显式枚举截断范围内的所有镜像胞，对任意胞大小均正确。

The algorithm:
1. Determine the number of image replicas needed in each lattice direction
   so that all atoms within cutoff are covered.
2. For each image (n1, n2, n3), compute r_j + n·cell - r_i for all (i, j).
3. Keep pairs with distance < cutoff (excluding self-image at origin with i==j).
"""

import cupy as cp
import math

from .._state_fields import model_atoms


def _pairs_within_cutoff(r, cutoff_squared, shift=None, *, exclude_self=True):
    displacement = r[None, :, :] - r[:, None, :]
    if shift is not None:
        displacement += shift
    distance_squared = cp.sum(displacement * displacement, axis=2)
    if exclude_self:
        cp.fill_diagonal(distance_squared, cp.inf)
    return cp.where(distance_squared < cutoff_squared)


class SmallCellNeighborList:
    """Neighbor list for Cartesian geometry and periodic cells of any size.
    支持笛卡尔几何和任意大小周期胞的近邻列表。

    Usage:
        nb = SmallCellNeighborList(cutoff=3.0)
        idx_i, idx_j, offsets = nb.find_neighbor(state)

    Args:
        cutoff: Neighbor search cutoff in Angstroms. / 近邻搜索截断半径（埃）。
    """

    list_type = "full"

    def __init__(self, cutoff: float):
        self.cutoff = cutoff

    def find_neighbor(self, state):
        """Find all directed neighbor pairs within cutoff.
        在截断半径内查找所有有向近邻对。

        Args:
            state: State or flat model input with positions, cell and periodicity.
                / 提供位置、晶胞和周期性的 State 或扁平模型输入。

        Returns:
            (idx_i, idx_j, offsets):
                idx_i: Atom index i for each pair. / 每对的原子索引 i。
                idx_j: Atom index j for each pair. / 每对的原子索引 j。
                offsets: PBC image shift vectors to add to r_j - r_i,
                    shape (n_pairs, 3).
                    / 加到 r_j - r_i 上的 PBC 镜像平移量，形状 (n_pairs, 3)。
        """
        import numpy as np

        atoms, n_centers = model_atoms(state)
        r = cp.asarray(atoms.r, dtype=cp.float64)
        pbc_np = cp.asnumpy(cp.asarray(state.pbc, dtype=cp.bool_))
        if pbc_np.shape != (3,):
            raise ValueError("state.pbc must have shape (3,)")
        rc = self.cutoff
        rc_sq = rc * rc

        if n_centers == 0:
            empty = cp.array([], dtype=cp.int32)
            return empty, empty, cp.zeros((0, 3), dtype=cp.float64)

        periodic_axes = np.flatnonzero(pbc_np)
        if periodic_axes.size == 0:
            ii, jj = _pairs_within_cutoff(r, rc_sq)
            offsets = cp.zeros((len(ii), 3), dtype=cp.float64)
            return ii.astype(cp.int32), jj.astype(cp.int32), offsets

        if state.box is None:
            raise ValueError("periodic neighbor search requires state.box")
        box = cp.asarray(state.box, dtype=cp.float64)
        box_np = cp.asnumpy(box)
        if box_np.shape != (3, 3) or not np.isfinite(box_np).all():
            raise ValueError("state.box must be a finite (3, 3) matrix for periodic neighbor search")
        volume = abs(float(np.linalg.det(box_np)))
        if not math.isfinite(volume) or volume == 0.0:
            raise ValueError("state.box must be nonsingular for periodic neighbor search")

        # Wrap periodic coordinates into [0, 1) without mutating the input.
        # Image-stencil bounds assume atoms lie within one primary cell; track integer
        # windings so returned offsets remain exact for unwrapped coordinates.
        pbc_mask = cp.asarray(pbc_np, dtype=cp.bool_)
        fractional = r @ cp.linalg.inv(box)
        atom_images = cp.where(
            pbc_mask[None, :], cp.floor(fractional), 0
        ).astype(cp.int64)
        r_wrapped = r - atom_images.astype(cp.float64) @ box

        replicas = [0, 0, 0]
        for axis in periodic_axes:
            other = box_np[(axis + 1) % 3], box_np[(axis + 2) % 3]
            area = float(np.linalg.norm(np.cross(*other)))
            if area == 0.0 or not math.isfinite(area):
                raise ValueError("state.box must have finite, positive periodic cell heights")
            height = volume / area
            if height == 0.0 or not math.isfinite(height):
                raise ValueError("state.box must have finite, positive periodic cell heights")
            replicas[axis] = math.ceil(rc / height)

        ranges = [np.arange(-n, n + 1, dtype=np.int64) for n in replicas]
        g0, g1, g2 = np.meshgrid(*ranges, indexing="ij")
        image_indices_np = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=1)
        image_indices = cp.asarray(image_indices_np, dtype=cp.int64)
        n_images = len(image_indices_np)
        shifts = image_indices.astype(cp.float64) @ box

        idx_i_list = []
        idx_j_list = []
        offset_list = []
        for s in range(n_images):
            ii, jj = _pairs_within_cutoff(
                r_wrapped, rc_sq, shifts[s], exclude_self=not image_indices_np[s].any()
            )

            if len(ii) > 0:
                idx_i_list.append(ii.astype(cp.int32))
                idx_j_list.append(jj.astype(cp.int32))
                pair_images = (
                    image_indices[s][None, :] + atom_images[ii] - atom_images[jj]
                )
                offset_list.append(pair_images.astype(cp.float64) @ box)

        if len(idx_i_list) == 0:
            empty = cp.array([], dtype=cp.int32)
            return empty, empty, cp.zeros((0, 3), dtype=cp.float64)

        idx_i = cp.concatenate(idx_i_list)
        idx_j = cp.concatenate(idx_j_list)
        offsets = cp.concatenate(offset_list)

        return idx_i, idx_j, offsets
