"""M8's from-scratch models, metrics and baselines, on small synthetic data."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("sklearn")

import numpy as np
from sklearn.linear_model import LogisticRegression

from aom.ml.baselines import HourlyFrequency, MajorityClass
from aom.ml.logreg import SoftmaxRegression, balanced_weights, numerical_gradient, softmax
from aom.ml.metrics import (
    accuracy,
    brier,
    calibration,
    confusion,
    log_loss,
    macro_f1,
    permutation_importance,
)
from aom.ml.tree import DecisionTree, gini


def synthetic(n: int = 6000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    logits = np.stack([0.5 * x[:, 0], x[:, 1] - 0.5, 1.5 * x[:, 0] + x[:, 2] - 1.0], axis=1)
    p = softmax(logits)
    y = np.array([rng.choice(3, p=row) for row in p])
    return x, y


def test_softmax_rows_sum_to_one_and_survive_huge_inputs() -> None:
    p = softmax(np.array([[1000.0, 1000.0, -1000.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.allclose(p[1], 1 / 3)


def test_analytic_gradient_matches_numerical_gradient() -> None:
    x, y = synthetic(200)
    model = SoftmaxRegression(l2=0.01)
    model.alpha = balanced_weights(y, 3)
    rng = np.random.default_rng(1)
    w = rng.normal(scale=0.1, size=(4, 3))
    b = rng.normal(scale=0.1, size=3)
    _, analytic, _ = model.loss_and_gradients(x, y, w, b)
    numeric = numerical_gradient(model, x, y, w, b)
    assert np.allclose(analytic, numeric, atol=1e-6)


def test_our_logistic_regression_is_within_one_point_of_scikit_learn() -> None:
    x, y = synthetic(8000)
    x_test, y_test = synthetic(4000, seed=9)
    ours = SoftmaxRegression(class_weight=None, l2=1e-5, epochs=20, learning_rate=0.2).fit(x, y)
    library = LogisticRegression(max_iter=500, C=1e4).fit(x, y)
    a = accuracy(y_test, ours.predict_proba(x_test))
    b = accuracy(y_test, library.predict_proba(x_test))
    assert abs(a - b) <= 0.01


def test_training_loss_goes_down_and_is_reproducible() -> None:
    x, y = synthetic(3000)
    a = SoftmaxRegression(seed=3).fit(x, y)
    b = SoftmaxRegression(seed=3).fit(x, y)
    assert a.history[-1] < a.history[0]
    assert np.array_equal(a.weights, b.weights)


def test_class_weights_favour_rare_classes() -> None:
    w = balanced_weights(np.array([0, 0, 0, 0, 0, 0, 1, 1, 2]), 3)
    assert w[2] > w[1] > w[0]
    assert np.isclose((w[np.array([0, 0, 0, 0, 0, 0, 1, 1, 2])]).sum(), 9)


def test_gini_examples() -> None:
    assert gini(np.array([10.0, 0, 0])) == 0.0
    assert gini(np.array([5.0, 5.0, 0])) == pytest.approx(0.5)
    assert gini(np.array([1.0, 1.0, 1.0])) == pytest.approx(2 / 3)


def test_tree_finds_a_known_split() -> None:
    # Class 2 exactly when feature 1 > 5; feature 0 is noise.
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(size=400), np.repeat(np.arange(10), 40).astype(float)])
    y = np.where(x[:, 1] > 5, 2, 0)
    tree = DecisionTree(max_depth=1, min_leaf=10).fit(x, y)
    assert tree.root is not None
    assert tree.root.feature == 1
    assert tree.root.threshold == pytest.approx(5.5)
    assert tree.root.gain == pytest.approx(gini(np.bincount(y, minlength=3).astype(float)))
    assert accuracy(y, tree.predict_proba(x)) == 1.0
    assert tree.depth() == 1


def test_tree_respects_depth_and_leaf_size_and_gives_probabilities() -> None:
    x, y = synthetic(3000)
    tree = DecisionTree(max_depth=4, min_leaf=100).fit(x, y)
    assert tree.depth() <= 4
    p = tree.predict_proba(x[:50])
    assert np.allclose(p.sum(axis=1), 1.0)
    assert tree.importances.sum() == pytest.approx(1.0)
    assert tree.rules([f"x{i}" for i in range(4)], limit=3)


def test_metrics_on_a_hand_example() -> None:
    y = np.array([0, 1, 2, 0])
    p = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.5, 0.2, 0.3], [1.0, 0.0, 0.0]])
    assert accuracy(y, p) == 0.75
    assert confusion(y, p).tolist() == [[2, 0, 0], [0, 1, 0], [1, 0, 0]]
    # F1: class 0 = 2*(2/3*1)/(2/3+1) = 0.8, class 1 = 1, class 2 = 0
    assert macro_f1(y, p) == pytest.approx((0.8 + 1.0 + 0.0) / 3)
    assert brier(np.array([0]), np.array([[1.0, 0.0, 0.0]])) == 0.0
    assert log_loss(np.array([1]), np.array([[0.5, 0.5, 0.0]])) == pytest.approx(np.log(2))
    points = calibration(y, p, bins=5)
    assert sum(c for _, _, c in points) == 4


def test_baselines() -> None:
    y = np.array([0, 0, 0, 1])
    assert np.allclose(MajorityClass().fit(y).predict_proba(2), [[0.75, 0.25, 0.0]] * 2)
    hours = np.array([8, 8, 20, 20])
    table = HourlyFrequency().fit(hours, np.array([0, 0, 2, 2]))
    assert table.predict_proba(np.array([20]))[0].argmax() == 2


def test_permutation_importance_finds_the_informative_feature() -> None:
    x, y = synthetic(4000)
    model = SoftmaxRegression(epochs=10).fit(x, y)
    scores = permutation_importance(model.predict_proba, x, y, ["a", "b", "c", "noise"])
    assert scores["a"] > scores["noise"]


def test_decision_weights_favour_rare_classes_only_when_it_helps_macro_f1() -> None:
    from aom.ml.metrics import report, tune_decision

    rng = np.random.default_rng(0)
    y = rng.choice(3, size=3000, p=[0.8, 0.15, 0.05])
    p = np.full((3000, 3), [0.8, 0.15, 0.05])
    p[y == 2] = [0.6, 0.1, 0.3]  # severe flights look a little riskier
    weights = tune_decision(y, p)
    assert weights[2] > 1.0
    tuned = report(y, p, weights)
    raw = report(y, p)
    assert tuned["macro_f1"] > raw["macro_f1"]
    assert tuned["brier"] == raw["brier"]  # probabilities themselves are untouched
