"""Core scientific fields shared by State consumers and offline frame readers.

Only descriptions live here. Resolve values at a public boundary, never retain
the arrays or a State instance in the table. This module has no GPU imports.
"""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StateField:
    """A stable physical identity and its current spelling on the owner.

    The name is also the current cache dependency. Aliases denote additional
    paths to the same field, not distinct fields that happen to share memory.
    """

    field_id: str
    name: str
    unit: str
    axes: tuple[str, ...]
    geometry: bool = False
    persistent: bool = True
    version: int = 1
    owner: str = "state"
    aliases: tuple[str, ...] = ()

    @property
    def atom_axis(self) -> int | None:
        return self.axes.index("atom") if "atom" in self.axes else None

    def read(self, state):
        """Borrow the current value, including None before initialization."""
        return getattr(state, self.name)


# Keep the driver NPZ field order. State owns both atom rows and global
# metadata today. Its single-GPU count is reconstructed from the layout.
CORE_FIELDS = (
    StateField("atom.position", "r", "angstrom", ("atom", "cartesian"), geometry=True),
    StateField("atom.momentum", "p", "amu*angstrom/ps", ("atom", "cartesian")),
    StateField("atom.mass", "m", "amu", ("atom",)),
    StateField("atom.atomic_number", "atomic_number", "1", ("atom",), geometry=True),
    StateField("system.cell", "box", "angstrom", ("cell_vector", "cartesian"), geometry=True),
    StateField("system.periodicity", "pbc", "1", ("cell_vector",), geometry=True),
    StateField("system.atom_count", "N", "1", (), persistent=False),
)
PERSISTENT_FIELDS = tuple(field for field in CORE_FIELDS if field.persistent)
GEOMETRY_FIELDS = frozenset(field.name for field in CORE_FIELDS if field.geometry)
CACHE_ROOTS = frozenset(field.name for field in CORE_FIELDS)


def extension_owners(state):
    """Group current extension slots by object identity in registration order."""
    records = {}
    for name, component in state.iter_extensions():
        records.setdefault(id(component), (component, []))[1].append(name)
    return list(records.values())
