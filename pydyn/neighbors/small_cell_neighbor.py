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


class SmallCellNeighborList:
    """Neighbor list supporting cells of any size with periodic boundaries.
    支持任意大小周期胞的近邻列表。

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
        """Find all neighbor pairs within cutoff under PBC.
        在周期边界条件下查找截断半径内的所有近邻对。

        Args:
            state: Simulation state with r, box, pbc attributes.
                / 具有 r, box, pbc 属性的模拟状态。

        Returns:
            (idx_i, idx_j, offsets):
                idx_i: Atom index i for each pair. / 每对的原子索引 i。
                idx_j: Atom index j for each pair. / 每对的原子索引 j。
                offsets: PBC image shift vectors to add to r_j - r_i,
                    shape (n_pairs, 3).
                    / 加到 r_j - r_i 上的 PBC 镜像平移量，形状 (n_pairs, 3)。
        """
        import numpy as np

        r = cp.asarray(state.r, dtype=cp.float64)
        box = cp.asarray(state.box, dtype=cp.float64)
        pbc_np = cp.asnumpy(cp.asarray(state.pbc, dtype=cp.bool_))
        if pbc_np.shape != (3,):
            raise ValueError("state.pbc must have shape (3,)")
        N = int(state.N)
        rc = self.cutoff

        if N == 0:
            empty = cp.array([], dtype=cp.int32)
            return empty, empty, cp.zeros((0, 3), dtype=cp.float64)

        # Wrap periodic coordinates into [0, 1) without mutating state.r.
        # Image-stencil bounds assume atoms lie within one primary cell; track integer
        # windings so returned offsets remain exact for unwrapped coordinates.
        if bool(pbc_np.any()):
            pbc_mask = cp.asarray(pbc_np, dtype=cp.bool_)
            inv_box = cp.linalg.inv(box)
            fractional = r @ inv_box
            atom_images = cp.where(
                pbc_mask[None, :], cp.floor(fractional), 0
            ).astype(cp.int64)
            r_wrapped = r - atom_images.astype(cp.float64) @ box
        else:
            atom_images = cp.zeros((N, 3), dtype=cp.int64)
            r_wrapped = r

        box_np = cp.asnumpy(box)
        a0, a1, a2 = box_np[0], box_np[1], box_np[2]
        vol = abs(float(np.linalg.det(box_np)))

        h0 = vol / float(np.linalg.norm(np.cross(a1, a2)))
        h1 = vol / float(np.linalg.norm(np.cross(a2, a0)))
        h2 = vol / float(np.linalg.norm(np.cross(a0, a1)))

        n0 = math.ceil(rc / h0) if pbc_np[0] else 0
        n1 = math.ceil(rc / h1) if pbc_np[1] else 0
        n2 = math.ceil(rc / h2) if pbc_np[2] else 0

        range0 = np.arange(-n0, n0 + 1, dtype=np.int64)
        range1 = np.arange(-n1, n1 + 1, dtype=np.int64)
        range2 = np.arange(-n2, n2 + 1, dtype=np.int64)

        g0, g1, g2 = np.meshgrid(range0, range1, range2, indexing="ij")
        image_indices_np = np.stack([g0.ravel(), g1.ravel(), g2.ravel()], axis=1)
        image_indices = cp.asarray(image_indices_np, dtype=cp.int64)
        n_images = len(image_indices_np)
        shifts = image_indices.astype(cp.float64) @ box

        idx_i_list = []
        idx_j_list = []
        offset_list = []
        rc_sq = rc * rc

        for s in range(n_images):
            shift = shifts[s]
            dr = r_wrapped[None, :, :] - r_wrapped[:, None, :] + shift[None, None, :]
            dist_sq = cp.sum(dr * dr, axis=2)

            is_zero_image = (
                image_indices_np[s, 0] == 0
                and image_indices_np[s, 1] == 0
                and image_indices_np[s, 2] == 0
            )
            if is_zero_image:
                cp.fill_diagonal(dist_sq, rc_sq + 1.0)

            mask = dist_sq < rc_sq
            ii, jj = cp.where(mask)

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
