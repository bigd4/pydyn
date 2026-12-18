"""Fused exact geometry equality; unsupported storage retains generic matching."""
import cupy as cp

from pydyn._geometry_equal import contiguous_geometry_equal


def geometry_equal(old, state):
    """Return bool, or None to request the general exact comparator."""
    atoms = getattr(state, 'local', None)
    count = state.N if atoms is None else atoms.n_owned
    if atoms is None:
        atoms = state
    if count < 1 or set(old) != {'N', 'r', 'box', 'atomic_number', 'pbc'}:
        return None
    if type(old['N']) is not type(count) or old['N'] != count:
        return False
    if any(getattr(state, 'has_extension', lambda name: False)(name)
           for name in ('r', 'box', 'atomic_number', 'pbc')):
        return None
    device = cp.cuda.runtime.getDevice()
    for name, right, shape in [('r', atoms.r, (count, 3)), ('box', state.box, (3, 3)),
                               ('atomic_number', atoms.atomic_number, (count,))]:
        left = old[name]
        if type(left) is not cp.ndarray or type(right) is not cp.ndarray:
            return None
        if left.dtype != right.dtype or left.shape != right.shape or left.device.id != right.device.id:
            return False
        if (left.shape != shape or left.device.id != device
                or not left.flags.c_contiguous or not right.flags.c_contiguous):
            return None
        if (name != 'atomic_number' and left.dtype != cp.float64
                or name == 'atomic_number' and left.dtype.kind not in 'iu'):
            return None
    return contiguous_geometry_equal(atoms.r, old['r'], state.box, old['box'],
                                     atoms.atomic_number, old['atomic_number'])
