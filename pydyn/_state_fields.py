"""Core scientific fields shared by State consumers and offline frame readers.

Only descriptions live here. Resolve values at a public boundary, never retain
the arrays or a State instance in the table. This module has no GPU imports.
"""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StateField:
    """A stable physical identity and its current spelling on the owner.

    Persistent names are also NPZ keys. Paths and aliases are relative to
    State. They can change without changing the field's physical identity.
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

    @property
    def path(self) -> str:
        return f"local.{self.name}" if self.owner == "state.local" else self.name

    def read(self, state):
        """Borrow the current value, including None before initialization."""
        owner = state.local if self.owner == "state.local" else state
        return getattr(owner, self.name)


# Keep the driver NPZ field order. Only the integration branch retains
# top-level aliases. The single-GPU count is reconstructed from the layout.
CORE_FIELDS = (
    StateField("atom.position", "r", "angstrom", ("atom", "cartesian"), geometry=True,
               owner="state.local", aliases=("r",)),
    StateField("atom.momentum", "p", "amu*angstrom/ps", ("atom", "cartesian"),
               owner="state.local", aliases=("p",)),
    StateField("atom.mass", "m", "amu", ("atom",),
               owner="state.local", aliases=("m",)),
    StateField("atom.atomic_number", "atomic_number", "1", ("atom",), geometry=True,
               owner="state.local", aliases=("atomic_number",)),
    StateField("system.cell", "box", "angstrom", ("cell_vector", "cartesian"), geometry=True),
    StateField("system.periodicity", "pbc", "1", ("cell_vector",), geometry=True),
    StateField("system.atom_count", "n_global", "1", (), persistent=False, aliases=("N",)),
)
PERSISTENT_FIELDS = tuple(field for field in CORE_FIELDS if field.persistent)
GEOMETRY_FIELDS = frozenset(field.name for field in CORE_FIELDS if field.geometry)
# Existing operators and providers use short dependency names until P07a4.
# Map only the declared spellings so that unknown paths stay conservative.
CACHE_ALIASES = {field.path: field.aliases[0] for field in CORE_FIELDS if field.aliases}
CACHE_ROOTS = frozenset(CACHE_ALIASES.get(field.path, field.name) for field in CORE_FIELDS)


def extension_owners(state):
    """Group current extension slots by object identity in registration order."""
    records = {}
    for name, component in state.iter_extensions():
        records.setdefault(id(component), (component, []))[1].append(name)
    return list(records.values())
