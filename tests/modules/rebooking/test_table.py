"""Tests for the hash-table adapter M3 stores its lookups in.

The adapter is thin on purpose, so these check the contract the searches and
the seat ledger rely on: a missing key reads back as ``None``, writing twice
replaces rather than duplicates, and tuple keys work, since states are keyed by
``(airport, ready)``. The oracle is Python's ``dict``, which is allowed here and
banned in the module itself.
"""

from __future__ import annotations

import random

import pytest

from aom.modules.rebooking.table import Table


def test_a_missing_key_reads_back_as_none() -> None:
    table: Table[str, int] = Table()
    assert table.get("nobody") is None
    assert table.contains("nobody") is False
    assert len(table) == 0


def test_put_then_get() -> None:
    table: Table[str, int] = Table()
    table.put("a", 1)
    table.put("b", 2)
    assert table.get("a") == 1
    assert table.get("b") == 2
    assert table.contains("a") is True
    assert len(table) == 2


def test_writing_again_replaces_the_value() -> None:
    table: Table[str, int] = Table()
    table.put("a", 1)
    table.put("a", 99)
    assert table.get("a") == 99
    assert len(table) == 1  # replaced, not duplicated


def test_tuple_keys_work_because_states_are_pairs() -> None:
    """Searches key the best cost seen by ``(airport, ready)``."""
    table: Table[tuple[int, int], float] = Table()
    table.put((3, 840), 12.5)
    table.put((3, 900), 7.0)
    assert table.get((3, 840)) == 12.5
    assert table.get((3, 900)) == 7.0
    assert table.get((4, 840)) is None  # a different airport is a different state


def test_values_of_several_types() -> None:
    table: Table[int, object] = Table()
    table.put(1, [10, 20])
    table.put(2, (1, 2, 3))
    table.put(3, "route")
    assert table.get(1) == [10, 20]
    assert table.get(2) == (1, 2, 3)
    assert table.get(3) == "route"


def test_removing_a_key() -> None:
    table: Table[str, int] = Table()
    table.put("a", 1)
    try:
        table.remove("a")
    except AttributeError:  # pragma: no cover - depends on the core hash table
        pytest.skip("the core hash table has no delete operation")
    assert table.get("a") is None
    assert table.contains("a") is False
    table.remove("a")  # removing what is not there changes nothing


def test_matches_a_dict_over_many_random_operations() -> None:
    """Oracle: a plain dict given the same writes and reads."""
    rng = random.Random(11)
    table: Table[int, int] = Table()
    oracle: dict[int, int] = {}
    for _ in range(4000):
        key = rng.randrange(300)
        if rng.random() < 0.65:
            value = rng.randrange(10_000)
            table.put(key, value)
            oracle[key] = value
        else:
            assert table.get(key) == oracle.get(key)
            assert table.contains(key) == (key in oracle)
        assert len(table) == len(oracle)
    for key in range(300):
        assert table.get(key) == oracle.get(key)


def test_it_grows_well_past_its_starting_size() -> None:
    """Many keys, so the core table has to resize underneath."""
    table: Table[int, int] = Table()
    for i in range(1000):
        table.put(i, i * i)
    assert len(table) == 1000
    for i in range(1000):
        assert table.get(i) == i * i
    assert table.get(1000) is None
