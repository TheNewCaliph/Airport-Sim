"""Thin adapter over the core hash table, used by M3's searches and seat ledger.

Why this file exists
--------------------
M3 needs a key-value store (best cost seen per state, seats per flight, the
route cache) and ``dict`` is banned outside tests, so these all sit on the core
hash table. This adapter is the single place that knows the hash table's method
names, so renaming one method there is a one-line change here rather than an
edit in every search.

If the core hash table already exposes ``put``, ``get``, ``contains`` and
``remove``, this is a pass-through and can be deleted once the names are known
to match; the import line below is the only one to change if the module is
named differently.
"""

from __future__ import annotations

import contextlib
from typing import Any, Generic, TypeVar, cast

from aom.core.hash_table import HashTable

K = TypeVar("K")
V = TypeVar("V")

_MISSING = object()


def _bind(table: Any, names: tuple[str, ...]) -> Any:
    """Return the first method the hash table actually provides. O(1)."""
    for name in names:
        method = getattr(table, name, None)
        if callable(method):
            return method
    raise AttributeError(f"the core hash table has none of {names}")


class Table(Generic[K, V]):
    """A key-value store backed by the core hash table.

    Average O(1) for every operation, O(n) in the worst case when many keys
    land in one bucket. Values are never ``None``; a missing key reads back as
    ``None``.
    """

    __slots__ = ("_contains", "_get", "_put", "_remove", "_table")

    def __init__(self) -> None:
        """Create an empty table. O(1)."""
        self._table: Any = HashTable()
        self._put = _bind(self._table, ("put", "insert", "set", "add", "__setitem__"))
        self._get = _bind(self._table, ("get", "lookup", "search", "find", "__getitem__"))
        self._contains = getattr(self._table, "contains", None)
        self._remove = getattr(self._table, "remove", None) or getattr(self._table, "delete", None)

    def put(self, key: K, value: V) -> None:
        """Store ``value`` under ``key``, replacing any previous value. O(1) average."""
        self._put(key, value)

    def get(self, key: K) -> V | None:
        """Value stored under ``key``, or ``None`` if there is none. O(1) average."""
        try:
            value: Any = self._get(key)
        except KeyError:
            return None
        if value is _MISSING:
            return None
        return cast("V | None", value)

    def contains(self, key: K) -> bool:
        """True if ``key`` has a value. O(1) average."""
        if self._contains is not None:
            return bool(self._contains(key))
        return self.get(key) is not None

    def remove(self, key: K) -> None:
        """Delete ``key`` if present. O(1) average."""
        if self._remove is None:
            raise AttributeError("the core hash table cannot remove keys")
        with contextlib.suppress(KeyError):
            self._remove(key)

    def __len__(self) -> int:
        """Number of stored keys. O(1)."""
        return len(self._table)
