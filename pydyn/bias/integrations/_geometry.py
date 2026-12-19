"""Exact lifecycle guard for the CuPy sampling bridge."""
import cupy as cp

from pydyn._geometry_equal import contiguous_geometry_equal


def geometry_matches(state, snapshot):
    """Compare owned snapshots exactly, with one host read for normal FP64 storage.

    Keep array_equal semantics for unsupported layouts/dtypes. Never use object
    identity or step counters to accept coordinates modified in place.
    """
    if snapshot is None:
        return False
    positions, box = state.local.r, state.box
    arrays = (positions, snapshot[0], box, snapshot[1])
    device = cp.cuda.runtime.getDevice()
    if (all(type(a) is cp.ndarray and a.dtype == cp.float64
            and a.flags.c_contiguous and a.device.id == device for a in arrays)
            and positions.shape == snapshot[0].shape
            and positions.ndim == 2 and positions.shape[1] == 3
            and box.shape == snapshot[1].shape == (3, 3)):
        return contiguous_geometry_equal(*arrays)
    return (bool(cp.array_equal(positions, snapshot[0]))
            and bool(cp.array_equal(box, snapshot[1])))
