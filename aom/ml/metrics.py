"""Evaluation: accuracy, macro-F1, Brier score, log loss, confusion matrix,
calibration and permutation importance (Scope 5.8)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def accuracy(y: np.ndarray, p: np.ndarray) -> float:
    """Share of flights whose most likely class is right. O(n)."""
    return float((p.argmax(axis=1) == y).mean())


def confusion(y: np.ndarray, p: np.ndarray, classes: int = 3) -> np.ndarray:
    """Rows: true class; columns: predicted class. O(n)."""
    out = np.zeros((classes, classes), dtype=int)
    np.add.at(out, (y, p.argmax(axis=1)), 1)
    return out


def macro_f1(y: np.ndarray, p: np.ndarray, classes: int = 3) -> float:
    """F1 of each class, averaged with equal weight, so rare classes count. O(n)."""
    m = confusion(y, p, classes)
    scores = []
    for k in range(classes):
        tp = m[k, k]
        precision = tp / m[:, k].sum() if m[:, k].sum() else 0.0
        recall = tp / m[k, :].sum() if m[k, :].sum() else 0.0
        scores.append(
            0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        )
    return float(np.mean(scores))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    """Multiclass Brier score: mean over flights of sum over classes of (p - o)^2. O(n)."""
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    """Mean negative log probability of the true class. O(n)."""
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[tuple[float, float, int]]:
    """Reliability of P(delayed 15+ min): (mean forecast, observed share, count) per bin. O(n)."""
    late = p[:, 1:].sum(axis=1)
    observed = (y >= 1).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for k in range(bins):
        mask = (late >= edges[k]) & (late < edges[k + 1] if k < bins - 1 else late <= 1.0)
        if mask.any():
            out.append((float(late[mask].mean()), float(observed[mask].mean()), int(mask.sum())))
    return out


DECISION_GRID: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


def tune_decision(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Class weights m for the rule "predict argmax_k m_k * p_k" that maximise macro-F1.

    This is how class imbalance is handled without distorting the probabilities:
    the model stays calibrated (good Brier score), and the rare classes are
    favoured only when a single class has to be chosen. Tuned on validation
    months only. O(grid^2 * n).
    """
    best = (-1.0, np.ones(p.shape[1]))
    for a in DECISION_GRID:
        for b in DECISION_GRID:
            weights = np.array([1.0, a, b])
            score = macro_f1(y, p * weights)
            if score > best[0]:
                best = (score, weights)
    return best[1]


def report(y: np.ndarray, p: np.ndarray, decision: np.ndarray | None = None) -> dict[str, object]:
    """Every metric at once. Probability scores use ``p`` as it is; class choices use
    ``decision`` weights if given. O(n)."""
    chosen = p if decision is None else p * decision
    return {
        "accuracy": accuracy(y, chosen),
        "macro_f1": macro_f1(y, chosen),
        "raw_accuracy": accuracy(y, p),
        "brier": brier(y, p),
        "log_loss": log_loss(y, p),
        "confusion": confusion(y, chosen).tolist(),
        "calibration": calibration(y, p),
        "decision_weights": None if decision is None else decision.tolist(),
    }


def permutation_importance(
    predict: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    names: list[str],
    groups: dict[str, list[int]] | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Drop in macro-F1 when one feature (or group of columns) is shuffled. O(f * predict)."""
    rng = np.random.default_rng(seed)
    base = macro_f1(y, predict(x))
    columns = groups or {name: [j] for j, name in enumerate(names)}
    out = {}
    for name, cols in columns.items():
        shuffled = x.copy()
        order = rng.permutation(len(x))
        shuffled[:, cols] = x[order][:, cols]
        out[name] = base - macro_f1(y, predict(shuffled))
    return out
