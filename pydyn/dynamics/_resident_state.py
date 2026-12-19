"""Owned storage for the explicit device-mode state contract."""
import cupy as cp

from .._state_fields import RESIDENT_FIELDS, extension_owners


def _owned_copy(value):
    if type(value) is not cp.ndarray or not value.flags.c_contiguous:
        raise ValueError('Resident state requires contiguous CuPy arrays')
    return value.copy()


class ResidentState:
    def __init__(self, state):
        self.state = state
        self.import_count = 0
        self.closed = False
        self.extensions = tuple((name, id(ext)) for name, ext in state.iter_extensions())
        # Allocate once per owner before publishing any replacement arrays.
        self._local = state.local
        self.bindings = [
            (field.resolve_owner(state), field.name, _owned_copy(field.read(state)))
            for field in RESIDENT_FIELDS
        ]
        for extension, _ in extension_owners(state):
            for name, value in vars(extension).items():
                if isinstance(value, cp.ndarray):
                    self.bindings.append((extension, name, _owned_copy(value)))
        self.species = state.local.atomic_number.copy()
        self.pbc = state.pbc.copy()
        for owner, name, owned in self.bindings:
            setattr(owner, name, owned)

    @property
    def buffer_bytes(self):
        return sum(a.nbytes for _, _, a in self.bindings) + self.species.nbytes + self.pbc.nbytes

    def _current_bindings(self):
        # A same-layout ASE import replaces LocalAtoms. Keep captured buffers
        # stable and resolve the new owner only when the container changes.
        local = self.state.local
        if local is not self._local:
            self.bindings = [
                (local if owner is self._local else owner, name, owned)
                for owner, name, owned in self.bindings
            ]
            self._local = local
        return self.bindings

    def rebind(self):
        if tuple((name,id(ext)) for name,ext in self.state.iter_extensions()) != self.extensions:
            raise RuntimeError("Device state extensions changed; call prepare() again")
        replacements = []
        for owner, name, owned in self._current_bindings():
            live = getattr(owner, name)
            if (type(live) is not cp.ndarray or live.shape != owned.shape
                    or live.dtype != owned.dtype or not live.flags.c_contiguous
                    or live.device.id != owned.device.id):
                raise RuntimeError('Device state layout changed; call prepare() again')
            if live is not owned:
                replacements.append((owner, name, owned, live))
        if (not bool(cp.array_equal(self.state.local.atomic_number, self.species))
                or not bool(cp.array_equal(cp.asarray(self.state.pbc), cp.asarray(self.pbc)))):
            raise RuntimeError('Device species/PBC changed; call prepare() again')
        # Copy through independent temporaries if multiple replacement arrays
        # overlap resident storage. Boundary imports must be simultaneous.
        copies = [(o, n, a, b.copy()) for o, n, a, b in replacements]
        for owner, name, owned, value in copies:
            cp.copyto(owned, value)
            setattr(owner, name, owned)
        self.import_count += len(copies)

    def close(self):
        if self.closed:
            return
        cp.cuda.get_current_stream().synchronize()
        detached = [(o, n, getattr(o, n).copy()) for o, n, _ in self._current_bindings()]
        for owner, name, value in detached:
            setattr(owner, name, value)
        self.closed = True
