"""Ordered, read-only route mappings keyed by object identity.
按对象身份查找的有序只读路由映射。
"""
from collections.abc import Mapping


class IdentityMap(Mapping):
    """Keep keys alive for as long as their IDs are in use.
    在使用对象 ID 期间保留相应对象，避免 ID 复用。
    """

    def __init__(self, items=()):
        self._entries = {id(key): (key, value) for key, value in items}

    def __getitem__(self, key):
        return self._entries[id(key)][1]

    def __iter__(self):
        return (key for key, _ in self._entries.values())

    def __len__(self):
        return len(self._entries)

    def __eq__(self, other):
        # Mapping.__eq__ converts to dict, which could merge equal routes.
        if not isinstance(other, Mapping):
            return NotImplemented
        return len(self) == len(other) and all(
            key in self and self[key] == value for key, value in other.items()
        )
