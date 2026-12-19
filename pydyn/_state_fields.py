"""Core scientific fields shared by State consumers and offline frame readers.

Only descriptions live here. Resolve values at a public boundary, never retain
the arrays or a State instance in the table. This module has no GPU imports.
"""
from dataclasses import dataclass
from functools import lru_cache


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
    host_metadata: bool = False
    match_on_restore: bool = False
    layout_if_absent: "StateField | None" = None

    @property
    def atom_axis(self) -> int | None:
        return self.axes.index("atom") if "atom" in self.axes else None

    @property
    def path(self) -> str:
        return f"local.{self.name}" if self.owner == "state.local" else self.name

    def resolve_owner(self, state):
        """Resolve again after a layout change, even for the same State handle."""
        return state.local if self.owner == "state.local" else state

    def read(self, state):
        """Borrow the current value, including None before initialization."""
        return getattr(self.resolve_owner(state), self.name)

    def restore_layout(self, state):
        """Find the array supplying the expected shape, dtype and device."""
        value = self.read(state)
        if value is None and self.layout_if_absent is not None:
            return self.layout_if_absent.read(state)
        return value


# Keep the driver NPZ field order. The single-GPU count comes from the layout.
_POSITION = StateField("atom.position", "r", "angstrom", ("atom", "cartesian"),
                       geometry=True, owner="state.local")
CORE_FIELDS = (
    _POSITION,
    StateField("atom.momentum", "p", "amu*angstrom/ps", ("atom", "cartesian"),
               owner="state.local", layout_if_absent=_POSITION),
    StateField("atom.mass", "m", "amu", ("atom",),
               owner="state.local", match_on_restore=True),
    StateField("atom.atomic_number", "atomic_number", "1", ("atom",), geometry=True,
               owner="state.local", match_on_restore=True),
    StateField("system.cell", "box", "angstrom", ("cell_vector", "cartesian"), geometry=True),
    StateField("system.periodicity", "pbc", "1", ("cell_vector",), geometry=True,
               host_metadata=True, match_on_restore=True),
    StateField("system.atom_count", "n_global", "1", (), persistent=False),
)
PERSISTENT_FIELDS = tuple(field for field in CORE_FIELDS if field.persistent)
RESIDENT_FIELDS = tuple(field for field in PERSISTENT_FIELDS if not field.host_metadata)
GEOMETRY_FIELDS = frozenset(field.name for field in CORE_FIELDS if field.geometry)
# Cache declarations and operator effects share the same physical identity.
# Keep the short hook/cache keys independent of the current storage layout.
CACHE_FIELDS = {key: field for field in CORE_FIELDS
                for key in (field.field_id, field.name, field.path)}
CACHE_ALIASES = {key: field.name for key, field in CACHE_FIELDS.items()}
CACHE_ROOTS = frozenset(CACHE_ALIASES.values())
# Reserve the first segment of every dotted core ID and storage path.
# An extension slot there would give the same dependency key two owners.
CORE_FIELD_NAMESPACES = frozenset(key.partition(".")[0] for key in CACHE_FIELDS if "." in key)


@lru_cache(maxsize=256)
def _canonical_effects(fields):
    # Cache only immutable names. Never retain an operator, owner or array.
    ordered = {}
    for name in fields:
        field = CACHE_FIELDS.get(name)
        if field is None:
            if not name or ("." in name and name.partition(".")[0] in CORE_FIELD_NAMESPACES):
                return None
            ordered[name] = name  # Extension slot or an extension subfield.
        else:
            ordered[field.field_id] = field.name
    return tuple(ordered), tuple(ordered.values())


def _effects(fields):
    # One-shot iterators would turn an unknown effect into an empty declaration
    # on the next inspection. Accept only reusable collections of names.
    if not isinstance(fields, (tuple, list, set, frozenset)):
        return None
    if not all(isinstance(name, str) for name in fields):
        return None
    return _canonical_effects(tuple(fields))


def effect_ids(fields):
    """Ordered physical IDs for direct State reads or writes, or None if unknown."""
    pair = _effects(fields)
    return None if pair is None else pair[0]


def effect_names(fields):
    """Translate a declaration to existing hook and pointwise names."""
    pair = _effects(fields)
    return None if pair is None else pair[1]


def model_atoms(source):
    """Borrow the current atom fields and input row count for one evaluation.

    On a single GPU all owned rows participate. Flat model inputs such as
    BeadView supply their own rows. Neither count includes edge capacity.
    """
    local = getattr(source, "local", None)
    if local is None:
        return source, source.N
    return local, local.n_owned


def extension_owners(state):
    """Group current extension slots by object identity in registration order."""
    records = {}
    for name, component in state.iter_extensions():
        records.setdefault(id(component), (component, []))[1].append(name)
    return list(records.values())
