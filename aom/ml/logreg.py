"""Multinomial logistic regression written from scratch with NumPy (Scope 5.8).

    P(y = k | x) = exp(w_k . x + b_k) / sum_j exp(w_j . x + b_j)        (softmax)
    L = -(1/N) sum_i alpha_{y_i} log P(y_i | x_i) + lambda * ||W||^2   (cross-entropy + L2)

Gradients::

    dL/dW = (1/N) X^T (alpha * (P - Y)) + 2 lambda W
    dL/db = (1/N) sum_i alpha_i (P_i - Y_i)

Training is mini-batch gradient descent with a fixed seed. NumPy is used only
for array arithmetic: no library's learning code is involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax, shifted by each row's maximum so exp never overflows. O(n * k)."""
    shifted = z - z.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    out: np.ndarray = e / e.sum(axis=1, keepdims=True)
    return out


def balanced_weights(y: np.ndarray, classes: int) -> np.ndarray:
    """alpha_k = N / (classes * count_k): rare classes count for more. O(n)."""
    counts = np.bincount(y, minlength=classes).astype(float)
    counts[counts == 0] = 1.0
    weights: np.ndarray = len(y) / (classes * counts)
    return weights


@dataclass(slots=True)
class SoftmaxRegression:
    """The model and its training settings."""

    classes: int = 3
    learning_rate: float = 0.1
    l2: float = 1e-4
    epochs: int = 8
    batch_size: int = 512
    class_weight: str | None = "balanced"
    seed: int = 0
    weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    bias: np.ndarray = field(default_factory=lambda: np.zeros(0))
    alpha: np.ndarray = field(default_factory=lambda: np.ones(3))
    history: list[float] = field(default_factory=list)

    def loss_and_gradients(
        self, x: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Weighted cross-entropy with L2, and its gradients. O(n * f * k)."""
        n = len(y)
        p = softmax(x @ weights + bias)
        a = self.alpha[y]
        loss = float(-(a * np.log(p[np.arange(n), y] + 1e-12)).sum() / n)
        loss += self.l2 * float((weights**2).sum())
        diff = p.copy()
        diff[np.arange(n), y] -= 1.0
        diff *= a[:, None]
        grad_w = x.T @ diff / n + 2 * self.l2 * weights
        grad_b = diff.sum(axis=0) / n
        return loss, grad_w, grad_b

    def fit(self, x: np.ndarray, y: np.ndarray) -> SoftmaxRegression:
        """Mini-batch gradient descent. O(epochs * n * f * k)."""
        rng = np.random.default_rng(self.seed)
        n, f = x.shape
        self.weights = np.zeros((f, self.classes))
        self.bias = np.zeros(self.classes)
        self.alpha = (
            balanced_weights(y, self.classes)
            if self.class_weight == "balanced"
            else np.ones(self.classes)
        )
        self.history = []
        for epoch in range(self.epochs):
            rate = self.learning_rate / (1 + 0.5 * epoch)
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = order[start : start + self.batch_size]
                _, gw, gb = self.loss_and_gradients(x[batch], y[batch], self.weights, self.bias)
                self.weights -= rate * gw
                self.bias -= rate * gb
            sample = order[: min(n, 50_000)]
            loss, _, _ = self.loss_and_gradients(x[sample], y[sample], self.weights, self.bias)
            self.history.append(loss)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Class probabilities, one row per flight. O(n * f * k)."""
        return softmax(x @ self.weights + self.bias)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Most likely class. O(n * f * k)."""
        chosen: np.ndarray = np.asarray(self.predict_proba(x).argmax(axis=1))
        return chosen


def numerical_gradient(
    model: SoftmaxRegression,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """dL/dW by central differences, to check the analytic gradient. O(f * k * n)."""
    grad = np.zeros_like(weights)
    for i in range(weights.shape[0]):
        for j in range(weights.shape[1]):
            up = weights.copy()
            down = weights.copy()
            up[i, j] += eps
            down[i, j] -= eps
            plus, _, _ = model.loss_and_gradients(x, y, up, bias)
            minus, _, _ = model.loss_and_gradients(x, y, down, bias)
            grad[i, j] = (plus - minus) / (2 * eps)
    return grad
