"""Turn the feature table into numbers the models can use.

* :class:`OneHotEncoder` (logistic regression): numeric columns standardised
  with the training mean and spread, categorical columns one-hot encoded with
  the categories seen in training. Unseen categories map to "other".
* :class:`OrdinalEncoder` (trees): numeric columns as they are, categories as
  integer codes ordered by how often each was seen in training.

Both are fitted on the training months only, so nothing about the validation
or test months leaks in through the scaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from aom.ml.features import CATEGORICAL, NUMERIC, OTHER, check_no_leakage

FEATURES: tuple[str, ...] = NUMERIC + CATEGORICAL


@dataclass(slots=True)
class OneHotEncoder:
    """Standardised numbers plus one-hot categories."""

    means: dict[str, float] = field(default_factory=dict)
    scales: dict[str, float] = field(default_factory=dict)
    categories: dict[str, list[str]] = field(default_factory=dict)

    def fit(self, frame: pd.DataFrame) -> OneHotEncoder:
        """Learn means, spreads and categories from training rows. O(n * f)."""
        check_no_leakage([c for c in frame.columns if c != "label"])
        for column in NUMERIC:
            values = frame[column].to_numpy(dtype=float)
            self.means[column] = float(values.mean())
            self.scales[column] = float(values.std()) or 1.0
        for column in CATEGORICAL:
            seen = sorted(set(frame[column].astype(str)) | {OTHER})
            self.categories[column] = seen
        return self

    @property
    def names(self) -> list[str]:
        """Column names of the design matrix. O(width)."""
        out = list(NUMERIC)
        for column in CATEGORICAL:
            out.extend(f"{column}={c}" for c in self.categories[column])
        return out

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """The design matrix for ``frame``. O(n * width)."""
        n = len(frame)
        blocks = []
        numeric = np.empty((n, len(NUMERIC)))
        for j, column in enumerate(NUMERIC):
            values = frame[column].to_numpy(dtype=float)
            numeric[:, j] = (values - self.means[column]) / self.scales[column]
        blocks.append(numeric)
        for column in CATEGORICAL:
            cats = self.categories[column]
            index = {c: k for k, c in enumerate(cats)}
            other = index[OTHER]
            codes = np.fromiter(
                (index.get(v, other) for v in frame[column].astype(str)), dtype=np.int64, count=n
            )
            block = np.zeros((n, len(cats)))
            block[np.arange(n), codes] = 1.0
            blocks.append(block)
        return np.hstack(blocks)


@dataclass(slots=True)
class OrdinalEncoder:
    """Numbers as they are; categories as frequency-ranked integer codes."""

    codes: dict[str, dict[str, int]] = field(default_factory=dict)

    def fit(self, frame: pd.DataFrame) -> OrdinalEncoder:
        """Rank each category by training frequency. O(n * f)."""
        check_no_leakage([c for c in frame.columns if c != "label"])
        for column in CATEGORICAL:
            counts = frame[column].astype(str).value_counts()
            ranked = [str(c) for c in counts.index if c != OTHER]
            self.codes[column] = {c: k + 1 for k, c in enumerate(ranked)}
        return self

    @property
    def names(self) -> list[str]:
        """Column names, in matrix order. O(f)."""
        return list(FEATURES)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Numeric matrix with categories coded (0 means other/unseen). O(n * f)."""
        n = len(frame)
        out = np.empty((n, len(FEATURES)))
        for j, column in enumerate(NUMERIC):
            out[:, j] = frame[column].to_numpy(dtype=float)
        for k, column in enumerate(CATEGORICAL):
            mapping = self.codes[column]
            out[:, len(NUMERIC) + k] = np.fromiter(
                (mapping.get(v, 0) for v in frame[column].astype(str)), dtype=float, count=n
            )
        return out
