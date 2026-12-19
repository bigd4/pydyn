"""Checked single-GPU model inputs and conversion to ordinary force results."""

from dataclasses import dataclass
from typing import Literal

from ._validation import validate_physical_packet
from .properties import FORCES, POTENTIAL_ENERGY, VIRIAL


@dataclass(frozen=True, slots=True, kw_only=True)
class ResultScope:
    """Declare the rows of a model's raw outputs before publishing results.

    Forces are physical forces in eV/Å, including their sign. Each derivative
    row contributes to one slot. Center energies and full configurational
    virials in eV sum to the respective totals for this provider.
    """

    forces: Literal["derivative", "owned"]
    potential_energy: Literal["center", "global"]
    virial: Literal["center", "global"]

    def __post_init__(self):
        if self.forces not in ("derivative", "owned"):
            raise ValueError("forces scope must be 'derivative' or 'owned'")
        for name in (POTENTIAL_ENERGY, VIRIAL):
            if getattr(self, name) not in ("center", "global"):
                raise ValueError(f"{name} scope must be 'center' or 'global'")


def _array(name, value, shape, *, integer=False):
    import cupy as cp

    if (not isinstance(value, cp.ndarray) or value.device.id != cp.cuda.Device().id
            or value.shape != shape
            or not (value.dtype.kind in "iu" if integer else value.dtype == cp.float64)):
        dtype = "integer" if integer else "FP64"
        raise ValueError(f"{name} requires {dtype} CuPy data of shape {shape} on the current device")


def _indices(name, values, bound):
    import cupy as cp

    if getattr(values, "ndim", None) != 1:
        raise ValueError(f"{name} must be a one-dimensional index array")
    _array(name, values, values.shape, integer=True)
    if values.size and bool(((values < 0) | (values >= bound)).any()):
        raise ValueError(f"{name} indices must be in [0, {bound})")
    return values.astype(cp.int64, copy=True)


def _check_edges(centers, neighbors, images, pbc):
    import cupy as cp

    if not centers.size:
        return
    if bool(((images != 0) & ~pbc).any()):
        raise ValueError("images must be zero on nonperiodic axes")
    if bool(((centers == neighbors) & (images == 0).all(axis=1)).any()):
        raise ValueError("zero-image self edge")
    # Identify directed edges by physical rows even if two slots share an owner.
    keys = cp.stack((centers, neighbors, *images.T))
    ordered = keys[:, cp.lexsort(keys)]
    if bool((ordered[:, 1:] == ordered[:, :-1]).all(axis=0).any()):
        raise ValueError("duplicate directed image edge")


class ModelInput:
    """Gather a read-only model view for one provider call on the current GPU.

    Build a new view from the current State for each evaluation. All indices
    are zero-based CuPy vectors. ``slot_owners`` maps each input row to an
    owned atom. ``center_slots`` selects one slot per contributing center,
    unique by owner. ``derivative_slots`` names a slot for each force row.
    Both slots and derivatives may repeat an owner.

    Each directed edge uses a center ordinal in ``edge_centers``, a neighbor
    slot in ``edge_slots`` and a signed integer row in ``images``. Supply
    active edges only. Slot positions are unshifted. ``displacements`` is
    neighbor position plus image @ box minus center position, in Å.
    """

    def __init__(self, state, *, slot_owners, center_slots, derivative_slots,
                 edge_centers, edge_slots, images):
        import cupy as cp

        self._state = state
        self._local = state.local
        self.n_owned = self._local.n_owned
        self.slot_owners = _indices("slot_owners", slot_owners, self.n_owned)
        self.n_slots = self.slot_owners.size
        self.center_slots = _indices("center_slots", center_slots, self.n_slots)
        self.n_centers = self.center_slots.size
        self.derivative_slots = _indices("derivative_slots", derivative_slots, self.n_slots)
        self.n_derivatives = self.derivative_slots.size
        self.edge_centers = _indices("edge_centers", edge_centers, self.n_centers)
        self.edge_slots = _indices("edge_slots", edge_slots, self.n_slots)
        self.n_edges = self.edge_centers.size
        if self.edge_slots.size != self.n_edges:
            raise ValueError("edge_centers and edge_slots must have the same length")
        _array("images", images, (self.n_edges, 3), integer=True)
        if images.dtype.kind != "i":
            raise ValueError("images must be signed integers")
        self.images = images.copy()

        owners = self.slot_owners[self.center_slots]
        if cp.unique(owners).size != self.n_centers:
            raise ValueError("each contributing center must have a unique owner")
        self.r, self.atomic_number, self.box, self.pbc = self._inputs()
        _check_edges(owners[self.edge_centers], self.slot_owners[self.edge_slots],
                     self.images, self.pbc)
        self.displacements = (self.r[self.edge_slots] + self.images.astype(cp.float64) @ self.box
                              - self.r[self.center_slots[self.edge_centers]])
        if not (bool(cp.isfinite(self.r).all()) and bool(cp.isfinite(self.box).all())
                and bool(cp.isfinite(self.displacements).all())):
            raise ValueError("model input geometry must be finite")

    def _inputs(self):
        import cupy as cp

        state = self._state
        atoms = state.local
        if atoms is not self._local or self.slot_owners.device.id != cp.cuda.Device().id:
            raise ValueError("ModelInput layout or device changed")
        _array("positions", atoms.r, (self.n_owned, 3))
        _array("atomic_number", atoms.atomic_number, (self.n_owned,), integer=True)
        _array("box", state.box, (3, 3))
        if isinstance(state.pbc, cp.ndarray) and state.pbc.device.id != cp.cuda.Device().id:
            raise ValueError("pbc must reside on the host or current device")
        pbc = cp.asarray(state.pbc)
        if pbc.shape != (3,) or pbc.dtype != cp.bool_:
            raise ValueError("pbc must contain three boolean flags")
        return (atoms.r[self.slot_owners], atoms.atomic_number[self.slot_owners],
                state.box.copy(), pbc.copy())

    def resolve(self, results, scope: ResultScope):
        """Return an independent dictionary of owned forces and global totals.

        Resolve only the requested physical properties. Raw arrays must use
        FP64 CuPy storage on the view's GPU. Discard the view after the call.
        """
        import cupy as cp

        if not isinstance(scope, ResultScope):
            raise TypeError("scope must be a ResultScope")
        gathered = (self.r, self.atomic_number, self.box, self.pbc)
        if not all(a.dtype == b.dtype and cp.array_equal(a, b)
                   for a, b in zip(gathered, self._inputs())):
            raise ValueError("ModelInput dependencies changed during evaluation")
        packet = {}
        borrowed = []
        for prop, value in results.items():
            if prop == FORCES and scope.forces == "derivative":
                _array(prop, value, (self.n_derivatives, 3))
                force = cp.zeros((self.n_owned, 3), dtype=cp.float64)
                cp.add.at(force, self.slot_owners[self.derivative_slots], value)
                packet[prop] = force
            elif prop in (POTENTIAL_ENERGY, VIRIAL) and getattr(scope, prop) == "center":
                tail = () if prop == POTENTIAL_ENERGY else (3, 3)
                _array(prop, value, (self.n_centers, *tail))
                packet[prop] = value.sum(axis=0)
            elif prop in (FORCES, POTENTIAL_ENERGY, VIRIAL):
                packet[prop] = value
                borrowed.append(prop)
            else:
                raise ValueError(f"unsupported model result {prop!r}")
        if packet:
            validate_physical_packet(packet, tuple(packet), self._state, provider_name="ModelInput")
        for prop in borrowed:
            packet[prop] = packet[prop].copy()
        return packet
