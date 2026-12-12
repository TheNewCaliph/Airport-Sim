"""Data-structure experiments (Scope 10.1): BST vs AVL, sorting, hashing.

python -m aom.experiments.dsa
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from typing import Any

from aom.core.avl import AVLTree
from aom.core.bst import BinarySearchTree
from aom.core.hash_table import HashTable, hash_key
from aom.core.sorting import bubble_sort, insertion_sort, merge_sort, quick_sort, selection_sort
from aom.experiments.harness import SEEDS, figure, finish, save, summarise
from aom.model.generator import DayConfig, generate_day


def bst_vs_avl(sizes: tuple[int, ...] = (100, 200, 400, 800, 1600, 3200)) -> list[dict[str, Any]]:
    """Insert departure times in time order (the realistic order): heights and lookups."""
    rows = []
    for seed in SEEDS:
        rng = random.Random(seed)
        for n in sizes:
            keys = sorted((rng.randrange(0, 1440), f"F{i}") for i in range(n))
            bst: BinarySearchTree[tuple[int, str], int] = BinarySearchTree()
            avl: AVLTree[tuple[int, str], int] = AVLTree()
            start = time.perf_counter()
            for k in keys:
                bst.insert(k, 0)
            bst_insert = time.perf_counter() - start
            start = time.perf_counter()
            for k in keys:
                avl.insert(k, 0)
            avl_insert = time.perf_counter() - start
            probe = rng.sample(keys, min(200, n))
            start = time.perf_counter()
            for k in probe:
                bst.search(k)
            bst_lookup = (time.perf_counter() - start) / len(probe)
            start = time.perf_counter()
            for k in probe:
                avl.search(k)
            avl_lookup = (time.perf_counter() - start) / len(probe)
            rows.append(
                {
                    "seed": seed,
                    "n": n,
                    "bst_height": bst.height(),
                    "avl_height": avl.height(),
                    "bst_insert_s": bst_insert,
                    "avl_insert_s": avl_insert,
                    "bst_lookup_us": bst_lookup * 1e6,
                    "avl_lookup_us": avl_lookup * 1e6,
                    "rotations": avl.rotations.total(),
                }
            )
    summary = summarise(
        rows, ["n"], ["bst_height", "avl_height", "bst_lookup_us", "avl_lookup_us", "rotations"]
    )
    # the real day: one generated schedule's departures, in time order
    state = generate_day(7, DayConfig(n_flights=400))
    bst2: BinarySearchTree[tuple[int, str], int] = BinarySearchTree()
    avl2: AVLTree[tuple[int, str], int] = AVLTree()
    for f in sorted(state.departures(), key=lambda f: (f.sched_dep, f.flight_id)):
        bst2.insert((f.sched_dep, f.flight_id), 0)
        avl2.insert((f.sched_dep, f.flight_id), 0)
    summary.append(
        {"n": "400-flight day", "bst_height": bst2.height(), "avl_height": avl2.height()}
    )
    save("bst_vs_avl", rows, summary)
    fig, ax = figure("bst_vs_avl")
    ns = [r["n"] for r in summary if isinstance(r["n"], int)]
    ax.plot(
        ns, [r["bst_height"] for r in summary if isinstance(r["n"], int)], marker="o", label="BST"
    )
    ax.plot(
        ns, [r["avl_height"] for r in summary if isinstance(r["n"], int)], marker="o", label="AVL"
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("flights inserted in time order")
    ax.set_ylabel("tree height")
    ax.set_title("BST height grows with n; AVL stays logarithmic")
    ax.legend()
    finish(fig, "bst_vs_avl")
    return summary


class Counted:
    """A value that counts every comparison made on it."""

    count = 0
    __slots__ = ("v",)

    def __init__(self, v: int) -> None:
        self.v = v

    def __lt__(self, other: Counted) -> bool:
        Counted.count += 1
        return self.v < other.v

    def __le__(self, other: Counted) -> bool:
        Counted.count += 1
        return self.v <= other.v

    def __gt__(self, other: Counted) -> bool:
        Counted.count += 1
        return self.v > other.v

    def __ge__(self, other: Counted) -> bool:
        Counted.count += 1
        return self.v >= other.v


SORTS: dict[str, Callable[..., None]] = {
    "insertion": insertion_sort,
    "selection": selection_sort,
    "bubble": bubble_sort,
    "merge": merge_sort,
    "quick": quick_sort,
}


def sorting(sizes: tuple[int, ...] = (100, 200, 400, 800, 1600)) -> list[dict[str, Any]]:
    """Comparisons and time for every sort, on random and nearly sorted input."""
    rows = []
    for seed in SEEDS:
        rng = random.Random(seed)
        for n in sizes:
            random_input = [rng.randrange(10 * n) for _ in range(n)]
            nearly = sorted(random_input)
            for _ in range(max(1, n // 100)):  # swap 1% of neighbours
                i = rng.randrange(n - 1)
                nearly[i], nearly[i + 1] = nearly[i + 1], nearly[i]
            for shape, data in (("random", random_input), ("nearly sorted", nearly)):
                for name, sort in SORTS.items():
                    items = [Counted(v) for v in data]
                    Counted.count = 0
                    start = time.perf_counter()
                    sort(items)
                    seconds = time.perf_counter() - start
                    assert all(items[i].v <= items[i + 1].v for i in range(n - 1))
                    rows.append(
                        {
                            "seed": seed,
                            "n": n,
                            "input": shape,
                            "sort": name,
                            "comparisons": Counted.count,
                            "ms": seconds * 1000,
                        }
                    )
    summary = summarise(rows, ["input", "sort", "n"], ["comparisons", "ms"])
    save("sorting", rows, summary)
    for shape in ("random", "nearly sorted"):
        fig, ax = figure("sorting")
        for name in SORTS:
            points = [r for r in summary if r["input"] == shape and r["sort"] == name]
            ax.plot(
                [r["n"] for r in points], [r["comparisons"] for r in points], marker="o", label=name
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("n")
        ax.set_ylabel("comparisons")
        ax.set_title(f"Sorting {shape} input")
        ax.legend()
        finish(fig, "sorting_" + shape.replace(" ", "_"))
    return summary


class FixedTable(HashTable[str, int]):
    """Our hash table with a fixed bucket count and resizing switched off."""

    def __init__(self, buckets: int) -> None:
        super().__init__()
        self._buckets.clear()
        for _ in range(buckets):
            self._buckets.append(None)

    def _resize(self) -> None:
        return


def hashing(
    buckets: int = 1024, loads: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
) -> list[dict[str, Any]]:
    """Chain lengths and lookup time against the load factor; then with resizing on."""
    rows = []
    for seed in SEEDS:
        rng = random.Random(seed)
        for load in loads:
            n = int(load * buckets)
            letters = "ABCDEFGHJK"
            keys = [
                f"{rng.choice(letters)}{rng.choice(letters)}{rng.randrange(100, 10_000)}-{i}"
                for i in range(n)
            ]
            table = FixedTable(buckets)
            for k in keys:
                table.put(k, 1)
            chains = list(table.chain_lengths())
            used = [c for c in chains if c]
            probe = rng.sample(keys, min(500, n))
            start = time.perf_counter()
            for _ in range(5):
                for k in probe:
                    table.get(k)
            lookup = (time.perf_counter() - start) / (5 * len(probe))
            rows.append(
                {
                    "seed": seed,
                    "load": load,
                    "mean_chain": sum(used) / len(used),
                    "longest_chain": max(chains),
                    "empty_share": chains.count(0) / buckets,
                    "lookup_us": lookup * 1e6,
                }
            )
    summary = summarise(rows, ["load"], ["mean_chain", "longest_chain", "empty_share", "lookup_us"])
    resizing = HashTable[str, int]()
    loads_seen = []
    for i in range(20_000):
        resizing.put(f"k{i}", i)
        loads_seen.append(resizing.load_factor())
    summary.append(
        {
            "load": "with resizing, 20000 keys",
            "max_load_seen": round(max(loads_seen), 4),
            "buckets": len(list(resizing.chain_lengths())),
        }
    )
    # how evenly the base-31 polynomial hash spreads real flight ids
    state = generate_day(7, DayConfig(n_flights=400))
    spread = [0] * 64
    for f in state.flights:
        spread[hash_key(f.flight_id) % 64] += 1
    summary.append(
        {
            "load": "flight ids into 64 buckets",
            "max_bucket": max(spread),
            "ideal": len(state.flights) / 64,
        }
    )
    save("hashing", rows, summary)
    fig, ax = figure("hashing")
    points = [r for r in summary if isinstance(r["load"], float)]
    ax.plot(
        [r["load"] for r in points],
        [r["mean_chain"] for r in points],
        marker="o",
        label="mean chain (non-empty)",
    )
    ax.plot(
        [r["load"] for r in points],
        [r["longest_chain"] for r in points],
        marker="o",
        label="longest chain",
    )
    ax.axvline(0.75, color="#999", linestyle="--", label="resize threshold")
    ax2 = ax.twinx()
    ax2.plot(
        [r["load"] for r in points],
        [r["lookup_us"] for r in points],
        color="#dc2626",
        marker="s",
        label="lookup (us)",
    )
    ax2.set_ylabel("lookup time (microseconds)")
    ax.set_xlabel("load factor (entries per bucket)")
    ax.set_ylabel("chain length")
    ax.set_title("Separate chaining against the load factor")
    ax.legend(loc="upper left", fontsize=7)
    finish(fig, "hashing")
    return summary


def main() -> int:
    """Run every DSA experiment."""
    for name, run in (("BST vs AVL", bst_vs_avl), ("sorting", sorting), ("hashing", hashing)):
        start = time.perf_counter()
        run()
        print(f"{name}: {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
