"""A CART decision tree written from scratch (Scope 5.8).

Each node chooses the binary split ``feature <= threshold`` with the largest
drop in Gini impurity::

    G(S) = 1 - sum_k p_k^2
    dG = G(S) - |S_L|/|S| G(S_L) - |S_R|/|S| G(S_R)

and the tree is grown recursively until the maximum depth, a minimum leaf size,
or a node that no split improves. Leaves store class frequencies, so the tree
gives probabilities, not just a class. Optional class weights count rare
classes more, as in the logistic regression.

For speed, each feature's candidate thresholds at a node are found in one pass:
sort the node's values once, take running class counts, and score every cut.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class Node:
    """A split (``feature`` >= 0) or a leaf (``feature`` == -1)."""

    probabilities: np.ndarray
    samples: int
    feature: int = -1
    threshold: float = 0.0
    left: Node | None = None
    right: Node | None = None
    gain: float = 0.0


def gini(counts: np.ndarray) -> float:
    """Gini impurity of a vector of (weighted) class counts. O(k)."""
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts / total
    return float(1.0 - (p * p).sum())


@dataclass(slots=True)
class DecisionTree:
    """CART classifier."""

    classes: int = 3
    max_depth: int = 8
    min_leaf: int = 200
    class_weight: np.ndarray | None = None
    max_thresholds: int = 64  # candidate cut points per feature per node
    root: Node | None = None
    importances: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def fit(self, x: np.ndarray, y: np.ndarray) -> DecisionTree:
        """Grow the tree. About O(F * N log N * depth)."""
        weights = (
            self.class_weight[y] if self.class_weight is not None else np.ones(len(y), dtype=float)
        )
        self.importances = np.zeros(x.shape[1])
        self.root = self._grow(x, y, weights, depth=0)
        total = self.importances.sum()
        if total > 0:
            self.importances /= total
        return self

    def _counts(self, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        return np.bincount(y, weights=w, minlength=self.classes)

    def _grow(self, x: np.ndarray, y: np.ndarray, w: np.ndarray, depth: int) -> Node:
        counts = self._counts(y, w)
        node = Node(counts / counts.sum(), len(y))
        if depth >= self.max_depth or len(y) < 2 * self.min_leaf or gini(counts) == 0.0:
            return node
        best = self.best_split(x, y, w)
        if best is None:
            return node
        feature, threshold, gain = best
        mask = x[:, feature] <= threshold
        node.feature, node.threshold, node.gain = feature, threshold, gain
        self.importances[feature] += gain * w.sum()
        node.left = self._grow(x[mask], y[mask], w[mask], depth + 1)
        node.right = self._grow(x[~mask], y[~mask], w[~mask], depth + 1)
        return node

    def best_split(
        self, x: np.ndarray, y: np.ndarray, w: np.ndarray
    ) -> tuple[int, float, float] | None:
        """(feature, threshold, Gini drop) of the best split, or None. O(F * n log n)."""
        parent_counts = self._counts(y, w)
        parent = gini(parent_counts)
        total = parent_counts.sum()
        onehot = np.zeros((len(y), self.classes))
        onehot[np.arange(len(y)), y] = w
        best: tuple[int, float, float] | None = None
        for feature in range(x.shape[1]):
            values = x[:, feature]
            order = np.argsort(values, kind="stable")
            sorted_values = values[order]
            running = np.cumsum(onehot[order], axis=0)  # class counts left of each cut
            # A cut is allowed only between different values, leaving min_leaf each side.
            valid = np.nonzero(sorted_values[:-1] < sorted_values[1:])[0]
            valid = valid[(valid + 1 >= self.min_leaf) & (len(y) - valid - 1 >= self.min_leaf)]
            if len(valid) == 0:
                continue
            if len(valid) > self.max_thresholds:
                pick = np.linspace(0, len(valid) - 1, self.max_thresholds).astype(int)
                valid = valid[pick]
            left = running[valid]
            right = parent_counts - left
            left_total = left.sum(axis=1)
            right_total = right.sum(axis=1)
            gl = 1.0 - ((left / left_total[:, None]) ** 2).sum(axis=1)
            gr = 1.0 - ((right / right_total[:, None]) ** 2).sum(axis=1)
            drop = parent - (left_total / total) * gl - (right_total / total) * gr
            k = int(np.argmax(drop))
            if drop[k] > 1e-12 and (best is None or drop[k] > best[2]):
                cut = valid[k]
                threshold = (sorted_values[cut] + sorted_values[cut + 1]) / 2
                best = (feature, float(threshold), float(drop[k]))
        return best

    def _leaf(self, row: np.ndarray) -> Node:
        node = self.root
        assert node is not None
        while node.feature >= 0:
            assert node.left is not None and node.right is not None
            node = node.left if row[node.feature] <= node.threshold else node.right
        return node

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Class frequencies of each row's leaf. O(n * depth)."""
        return np.vstack([self._leaf(row).probabilities for row in x])

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Most likely class. O(n * depth)."""
        chosen: np.ndarray = np.asarray(self.predict_proba(x).argmax(axis=1))
        return chosen

    def depth(self) -> int:
        """Depth of the grown tree. O(nodes)."""

        def walk(node: Node | None) -> int:
            if node is None or node.feature < 0:
                return 0
            return 1 + max(walk(node.left), walk(node.right))

        return walk(self.root)

    def rules(self, names: list[str], limit: int = 12) -> list[str]:
        """Readable root-to-leaf rules for the leaves with most severe delays. O(nodes)."""
        found: list[tuple[float, int, str]] = []

        def walk(node: Node | None, path: list[str]) -> None:
            if node is None:
                return
            if node.feature < 0:
                text = " AND ".join(path) or "(all flights)"
                found.append((float(node.probabilities[-1]), node.samples, text))
                return
            name = names[node.feature]
            walk(node.left, [*path, f"{name} <= {node.threshold:g}"])
            walk(node.right, [*path, f"{name} > {node.threshold:g}"])

        walk(self.root, [])
        found.sort(key=lambda item: -item[0])
        return [f"{text} -> P(severe)={p:.2f} ({n} flights)" for p, n, text in found[:limit]]
