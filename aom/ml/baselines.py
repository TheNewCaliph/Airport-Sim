"""Baselines every model must beat (Scope 5.8): majority class, and class
frequencies by hour of the day."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class MajorityClass:
    """Always predicts the training class shares (so it always picks the commonest class)."""

    classes: int = 3
    shares: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def fit(self, y: np.ndarray) -> MajorityClass:
        """Count each class. O(n)."""
        counts = np.bincount(y, minlength=self.classes).astype(float)
        self.shares = counts / counts.sum()
        return self

    def predict_proba(self, n: int) -> np.ndarray:
        """The same shares for every flight. O(n)."""
        return np.tile(self.shares, (n, 1))


@dataclass(slots=True)
class HourlyFrequency:
    """Class shares among training flights scheduled in the same hour (Laplace-smoothed)."""

    classes: int = 3
    table: np.ndarray = field(default_factory=lambda: np.zeros((24, 3)))

    def fit(self, hours: np.ndarray, y: np.ndarray) -> HourlyFrequency:
        """Count classes per hour. O(n)."""
        counts = np.ones((24, self.classes))
        np.add.at(counts, (hours.astype(int), y), 1.0)
        self.table = counts / counts.sum(axis=1, keepdims=True)
        return self

    def predict_proba(self, hours: np.ndarray) -> np.ndarray:
        """Each flight gets its hour's shares. O(n)."""
        out: np.ndarray = self.table[hours.astype(int)]
        return out
