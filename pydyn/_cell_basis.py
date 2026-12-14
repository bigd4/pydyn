"""Integer changes of lattice basis in laboratory coordinates."""

import sys
import numpy as np
from ase.cell import Cell
from ase.geometry import minkowski_reduce


def _integer_determinant(matrix):
    # Use Python integers so neither floating-point cancellation nor int64
    # overflow can turn a non-unimodular result into an accepted transform.
    (a, b, c), (d, e, f), (g, h, i) = matrix.tolist()
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def transform_cell_basis(box, pbc, *, reduce_cell=False, right_handed=False):
    """Return a new FP64 cell and an int64 matrix U with new_box = U @ box.

    The input cell contains three real Cartesian row vectors. A scalar PBC
    flag applies to all rows; otherwise supply three flags in row order.
    Reduction uses the Niggli metric for three periodic rows, in-plane Gauss
    reduction for two, and the original basis for zero or one. Reduction
    preserves handedness. Independently, right_handed requests a positive
    determinant and requires a full-rank cell.

    Both outputs are independent arrays on the box's NumPy or CuPy backend.
    For a CuPy box, the small basis calculation runs on the host and both
    results return to the input device. Neither input is modified.
    """
    # A CuPy array already has its module loaded. NumPy callers need no CUDA stack.
    cupy = sys.modules.get("cupy")
    device_array = getattr(cupy, "ndarray", ())
    on_device = isinstance(box, device_array)
    if not on_device:
        box = np.asarray(box)
    if box.shape != (3, 3):
        raise ValueError("box must have shape (3, 3)")
    if box.dtype.kind not in "iuf":
        raise TypeError("box must contain real numbers")

    if isinstance(pbc, device_array):
        with pbc.device:
            pbc = pbc.get()
    flags = np.asarray(pbc)
    if flags.shape not in ((), (3,)):
        raise ValueError("pbc must be a scalar or have shape (3,)")
    if flags.dtype.kind not in "biu":
        raise TypeError("pbc must contain boolean or integer flags")
    if flags.dtype.kind != "b" and not np.all((flags == 0) | (flags == 1)):
        raise ValueError("integer pbc flags must be zero or one")
    flags = np.broadcast_to(flags.astype(bool, copy=False), (3,))

    if on_device:
        with box.device:
            new_box, transform = _transform_host_cell(box.get(), flags, reduce_cell, right_handed)
            return cupy.asarray(new_box), cupy.asarray(transform)
    return _transform_host_cell(box, flags, reduce_cell, right_handed)


def _transform_host_cell(cell, pbc, reduce_cell, right_handed):
    cell = np.asarray(cell, dtype=np.float64)
    periodic = np.flatnonzero(pbc)
    dimension = len(periodic)
    transform = np.eye(3, dtype=np.int64)
    if not right_handed and (not reduce_cell or dimension < 2):
        return cell.copy(), transform
    if not np.isfinite(cell).all():
        raise ValueError("Cell basis conversion requires finite cell vectors")

    # Rank depends on vector directions, including for slabs with a very
    # different vacuum length. Rescale rows only for this independence test.
    scales = np.max(np.abs(cell), axis=1)
    directions = cell / np.where(scales > 0, scales, 1)[:, None]
    required_parity = 1
    if right_handed or dimension == 3:
        if np.linalg.matrix_rank(directions) < 3:
            raise ValueError("Right-handed conversion and 3D reduction require a full-rank cell")
        if right_handed:
            required_parity = np.linalg.slogdet(directions)[0]

    if reduce_cell and dimension == 3:
        # ASE returns a canonical Cartesian orientation and a column-basis
        # map. Use the transposed map on the original laboratory vectors.
        _, columns = Cell(cell).niggli_reduce()
        transform = np.asarray(columns.T, dtype=np.int64).copy()
    elif reduce_cell and dimension == 2:
        if np.linalg.matrix_rank(directions[periodic]) < 2:
            raise ValueError("2D reduction requires two independent periodic cell vectors")
        reduced, transform = minkowski_reduce(cell, pbc=pbc)
        transform = np.asarray(transform, dtype=np.int64).copy()
        # ASE may put the shorter Gauss vector in either periodic slot.
        first, second = periodic
        if np.linalg.norm(reduced[first]) > np.linalg.norm(reduced[second]):
            transform[periodic] = transform[periodic[::-1]]

    sign = _integer_determinant(transform)
    if abs(sign) != 1:
        raise ValueError("Cell reduction produced a non-unimodular integer transform")
    if sign != required_parity:
        if reduce_cell and dimension == 3:
            transform *= -1  # Preserve all angles of the Niggli metric.
        else:
            transform[periodic[0] if dimension else 0] *= -1
    return transform @ cell, transform
