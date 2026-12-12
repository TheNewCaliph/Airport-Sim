"""Train, tune and evaluate every delay model on the real BTS data (Scope 5.8).

python -m aom.ml.train                 # full run: build data, train, evaluate, save
python -m aom.ml.train --rows 200000   # a quicker run on fewer rows

Models: majority class and hourly frequencies (baselines), our logistic
regression and decision tree, scikit-learn's logistic regression (a check on
ours) and HistGradientBoostingClassifier (tuned on the validation months), and
M4's Bayesian network with tables learned from the same training months. All
are scored on the untouched test months (November and December).

Writes ``models/delay_model.joblib`` (the best model, for the Delays tab) and
``experiments/results/ml/`` (metrics as JSON plus figures).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from aom.ml import dataset
from aom.ml.baselines import HourlyFrequency, MajorityClass
from aom.ml.encoding import FEATURES, OneHotEncoder, OrdinalEncoder
from aom.ml.features import CATEGORICAL, check_no_leakage
from aom.ml.logreg import SoftmaxRegression
from aom.ml.metrics import permutation_importance, report, tune_decision
from aom.ml.tree import DecisionTree
from aom.modules.delays.bayes import BayesNet, time_of_day

MODEL_PATH = Path("models/delay_model.joblib")
RESULTS = Path("experiments/results/ml")
SEED = 7


def bayes_samples(
    frame: pd.DataFrame, congestion_cut: float
) -> list[tuple[int, int, int, int, int]]:
    """Map flights onto the network's variables. BTS has no weather column, so W is
    "clear" for every row (joining hourly weather is a stretch goal). O(n)."""
    hours = frame["hour"].to_numpy()
    congestion = (frame["congestion"].to_numpy() > congestion_cut).astype(int)
    inbound = ((frame["prev_delay"].to_numpy() >= 15) & (frame["has_prev"].to_numpy() == 1)).astype(
        int
    )
    labels = frame["label"].to_numpy()
    return [
        (0, time_of_day(int(h) * 60), int(c), int(i), int(d))
        for h, c, i, d in zip(hours, congestion, inbound, labels, strict=True)
    ]


def bayes_predict(net: BayesNet, samples: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    """P(D | W, T, C, I) for each sample; only 2 x 3 x 2 x 2 evidence patterns exist. O(n)."""
    cache: dict[tuple[int, int, int, int], tuple[float, float, float]] = {}
    out = np.empty((len(samples), 3))
    for k, (w, t, c, i, _) in enumerate(samples):
        key = (w, t, c, i)
        if key not in cache:
            cache[key] = net.delay_distribution(weather=w, time=t, congestion=c, inbound=i)
        out[k] = cache[key]
    return out


def run(
    rows: int | None = None, out: Path = RESULTS, model_path: Path = MODEL_PATH
) -> dict[str, object]:
    """The whole experiment. Returns the metrics it also writes to disk."""
    from joblib import dump
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    started = time.perf_counter()
    table = dataset.build()
    if rows is not None and len(table) > rows:
        table = table.groupby("month", group_keys=False).sample(
            frac=rows / len(table), random_state=SEED
        )
    train, valid, test = dataset.split(table)
    check_no_leakage(list(FEATURES))
    y_train = train["label"].to_numpy().astype(int)
    y_valid = valid["label"].to_numpy().astype(int)
    y_test = test["label"].to_numpy().astype(int)
    results: dict[str, object] = {
        "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
        "class_shares_train": np.bincount(y_train, minlength=3).tolist(),
    }
    probs: dict[str, np.ndarray] = {}
    valid_probs: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}

    # Baselines.
    majority = MajorityClass().fit(y_train)
    probs["majority class"] = majority.predict_proba(len(test))
    valid_probs["majority class"] = majority.predict_proba(len(valid))
    hourly = HourlyFrequency().fit(train["hour"].to_numpy(), y_train)
    probs["hourly frequencies"] = hourly.predict_proba(test["hour"].to_numpy())
    valid_probs["hourly frequencies"] = hourly.predict_proba(valid["hour"].to_numpy())

    # Our logistic regression and scikit-learn's, on the same one-hot matrix.
    onehot = OneHotEncoder().fit(train)
    x_train, x_valid, x_test = (onehot.transform(f) for f in (train, valid, test))
    t = time.perf_counter()
    ours = SoftmaxRegression(seed=SEED, class_weight=None).fit(x_train, y_train)
    timings["logistic regression (ours)"] = time.perf_counter() - t
    probs["logistic regression (ours)"] = ours.predict_proba(x_test)
    valid_probs["logistic regression (ours)"] = ours.predict_proba(x_valid)
    weighted = SoftmaxRegression(seed=SEED, class_weight="balanced").fit(x_train, y_train)
    results["logreg_class_weighted"] = report(y_test, weighted.predict_proba(x_test))
    t = time.perf_counter()
    library_lr = LogisticRegression(max_iter=300, C=1.0)
    library_lr.fit(x_train, y_train)
    timings["logistic regression (scikit-learn)"] = time.perf_counter() - t
    probs["logistic regression (scikit-learn)"] = library_lr.predict_proba(x_test)
    valid_probs["logistic regression (scikit-learn)"] = library_lr.predict_proba(x_valid)

    # Our decision tree on ordinal codes; depth tuned on validation macro-F1.
    ordinal = OrdinalEncoder().fit(train)
    o_train, o_valid, o_test = (ordinal.transform(f) for f in (train, valid, test))
    best_tree: DecisionTree | None = None
    best_f1 = -1.0
    curve = []
    for depth in (4, 6, 8, 10, 12, 14):
        t = time.perf_counter()
        tree = DecisionTree(max_depth=depth, min_leaf=200).fit(o_train, y_train)
        p_valid = tree.predict_proba(o_valid)
        decision = tune_decision(y_valid, p_valid)
        f1_valid = float(report(y_valid, p_valid, decision)["macro_f1"])  # type: ignore[arg-type]
        sample = slice(0, 150_000)
        p_train = tree.predict_proba(o_train[sample])
        f1_train = float(report(y_train[sample], p_train, decision)["macro_f1"])  # type: ignore[arg-type]
        curve.append(
            {
                "depth": depth,
                "train_macro_f1": f1_train,
                "valid_macro_f1": f1_valid,
                "train_log_loss": float(report(y_train[sample], p_train)["log_loss"]),  # type: ignore[arg-type]
                "valid_log_loss": float(report(y_valid, p_valid)["log_loss"]),  # type: ignore[arg-type]
            }
        )
        if f1_valid > best_f1:
            best_f1, best_tree = f1_valid, tree
            timings["decision tree (ours)"] = time.perf_counter() - t
    assert best_tree is not None
    results["tree_validation_curve"] = curve
    results["tree_depth"] = best_tree.depth()
    probs["decision tree (ours)"] = best_tree.predict_proba(o_test)
    valid_probs["decision tree (ours)"] = best_tree.predict_proba(o_valid)
    results["tree_rules"] = best_tree.rules(ordinal.names, limit=8)

    # Gradient boosting, tuned on the validation months (log loss).
    categorical = [name in CATEGORICAL for name in FEATURES]
    best_gb = None
    best_loss = float("inf")
    grid = []
    for rate in (0.05, 0.1):
        for leaves in (31, 63):
            t = time.perf_counter()
            gb = HistGradientBoostingClassifier(
                learning_rate=rate,
                max_leaf_nodes=leaves,
                max_iter=300,
                categorical_features=categorical,
                random_state=SEED,
            )
            gb.fit(o_train, y_train)
            loss = float(report(y_valid, gb.predict_proba(o_valid))["log_loss"])  # type: ignore[arg-type]
            grid.append({"learning_rate": rate, "max_leaf_nodes": leaves, "valid_log_loss": loss})
            if loss < best_loss:
                best_loss, best_gb = loss, gb
                timings["gradient boosting (scikit-learn)"] = time.perf_counter() - t
    assert best_gb is not None
    results["gb_grid"] = grid
    probs["gradient boosting (scikit-learn)"] = best_gb.predict_proba(o_test)
    valid_probs["gradient boosting (scikit-learn)"] = best_gb.predict_proba(o_valid)

    # M4's Bayesian network, tables learned from the same training months.
    cut = float(np.median(train["congestion"]))
    net = BayesNet.learn(bayes_samples(train, cut))
    probs["Bayesian network (M4)"] = bayes_predict(net, bayes_samples(test, cut))
    valid_probs["Bayesian network (M4)"] = bayes_predict(net, bayes_samples(valid, cut))

    decisions = {name: tune_decision(y_valid, valid_probs[name]) for name in probs}
    metrics = {name: report(y_test, p, decisions[name]) for name, p in probs.items()}
    results["test"] = metrics
    results["timings_seconds"] = timings
    results["logreg_loss_history"] = ours.history
    groups = {name: [j] for j, name in enumerate(FEATURES)}
    results["permutation_importance"] = permutation_importance(
        lambda m: best_gb.predict_proba(m) * decisions["gradient boosting (scikit-learn)"],
        o_test[:60_000],
        y_test[:60_000],
        list(FEATURES),
        groups,
        seed=SEED,
    )
    results["lr_accuracy_gap_points"] = 100 * abs(
        metrics["logistic regression (ours)"]["raw_accuracy"]  # type: ignore[operator]
        - metrics["logistic regression (scikit-learn)"]["raw_accuracy"]
    )
    results["seconds"] = time.perf_counter() - started

    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(
        {
            "model": best_gb,
            "encoder": ordinal,
            "features": list(FEATURES),
            "decision_weights": decisions["gradient boosting (scikit-learn)"].tolist(),
        },
        model_path,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    figures(results, probs, y_test, out)
    return results


def figures(
    results: dict[str, object], probs: dict[str, np.ndarray], y: np.ndarray, out: Path
) -> None:
    """Calibration, confusion matrix, loss curve, tree depth curve, importance. O(n)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aom.ml.metrics import calibration

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], color="#999", linestyle="--", linewidth=1, label="perfect")
    for name, p in probs.items():
        if name in ("majority class",):
            continue
        points = calibration(y, p)
        ax.plot(
            [a for a, _, _ in points],
            [b for _, b, _ in points],
            marker="o",
            markersize=3,
            label=name,
        )
    ax.set_xlabel("forecast P(delay of 15 min or more)")
    ax.set_ylabel("observed share delayed")
    ax.set_title("Calibration on the test months")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)

    test = results["test"]
    assert isinstance(test, dict)
    best = max((n for n in test if n.startswith("gradient")), key=lambda n: test[n]["macro_f1"])
    matrix = np.asarray(test[best]["confusion"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    labels = ["<15", "15-60", ">60"]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title("Gradient boosting: confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    history = results["logreg_loss_history"]
    assert isinstance(history, list)
    ax.plot(range(1, len(history) + 1), history, marker="o")
    ax.set_xlabel("epoch")
    ax.set_ylabel("weighted cross-entropy")
    ax.set_title("Our logistic regression: training loss")
    fig.tight_layout()
    fig.savefig(out / "logreg_loss.png", dpi=150)
    plt.close(fig)

    curve = results["tree_validation_curve"]
    assert isinstance(curve, list)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    depths = [c["depth"] for c in curve]
    ax.plot(depths, [c["train_log_loss"] for c in curve], marker="o", label="train")
    ax.plot(depths, [c["valid_log_loss"] for c in curve], marker="o", label="validation")
    ax.set_xlabel("maximum depth")
    ax.set_ylabel("log loss (lower is better)")
    ax.set_title("Our decision tree: depth vs overfitting")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "tree_depth.png", dpi=150)
    plt.close(fig)

    importance = results["permutation_importance"]
    assert isinstance(importance, dict)
    names = sorted(importance, key=lambda n: importance[n])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(names, [importance[n] for n in names])
    ax.set_xlabel("drop in macro-F1 when shuffled")
    ax.set_title("What drives delays (gradient boosting)")
    fig.tight_layout()
    fig.savefig(out / "importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = list(test)
    x = np.arange(len(names))
    ax.bar(
        x - 0.2,
        [test[n]["macro_f1"] for n in names],
        width=0.4,
        label="macro-F1 (higher is better)",
    )
    ax.bar(x + 0.2, [test[n]["brier"] for n in names], width=0.4, label="Brier (lower is better)")
    ax.set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=6)
    ax.set_title("Delay models on the test months")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "models.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description="Train and evaluate the M8 delay models.")
    parser.add_argument("--rows", type=int, help="use about this many rows (default: all)")
    args = parser.parse_args(argv)
    results = run(args.rows)
    test = results["test"]
    assert isinstance(test, dict)
    print(f"{'model':38s} {'acc':>6s} {'macroF1':>8s} {'Brier':>7s} {'logloss':>8s}")
    print("(accuracy and macro-F1 use decision weights tuned on the validation months)")
    for name, m in test.items():
        print(
            f"{name:38s} {m['accuracy']:6.3f} {m['macro_f1']:8.3f} {m['brier']:7.3f} "
            f"{m['log_loss']:8.3f}"
        )
    print(f"done in {results['seconds']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
