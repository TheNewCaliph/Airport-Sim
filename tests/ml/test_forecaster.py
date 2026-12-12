"""M8's trained model plugged into M4 through the forecaster interface."""

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier

from aom.ml.encoding import FEATURES, OneHotEncoder, OrdinalEncoder
from aom.ml.forecaster import MLForecaster, load_forecaster
from aom.model.generator import DayConfig, generate_day
from aom.modules.delays.forecast import FlightContext
from aom.modules.delays.module import DelayModule


def frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hour = rng.integers(5, 23, n)
    prev = rng.choice([0.0, 40.0], n)
    label = np.where(prev > 0, rng.choice([1, 2], n), 0)
    return pd.DataFrame(
        {
            "hour": hour,
            "day_of_week": rng.integers(1, 8, n),
            "month": rng.integers(1, 13, n),
            "distance": rng.uniform(100, 2000, n),
            "congestion": rng.integers(1, 40, n),
            "prev_delay": prev,
            "has_prev": 1,
            "tail_missing": 0,
            "airline": rng.choice(["AA", "DL"], n),
            "origin": rng.choice(["ATL", "ORD"], n),
            "dest": rng.choice(["LAX", "DEN"], n),
            "label": label,
        }
    )


def bundle(tmp_path):  # type: ignore[no-untyped-def]
    data = frame()
    encoder = OrdinalEncoder().fit(data)
    model = HistGradientBoostingClassifier(max_iter=20, random_state=0)
    model.fit(encoder.transform(data), data["label"].to_numpy())
    path = tmp_path / "model.joblib"
    dump({"model": model, "encoder": encoder, "features": list(FEATURES)}, path)
    return path


def test_encoders_map_unseen_categories_to_other() -> None:
    data = frame()
    unseen = data.head(3).assign(airline="PK", origin="KHI")
    assert OrdinalEncoder().fit(data).transform(unseen)[:, -3].tolist() == [0.0, 0.0, 0.0]
    onehot = OneHotEncoder().fit(data)
    m = onehot.transform(unseen)
    assert m.shape[1] == len(onehot.names)
    assert m[:, onehot.names.index("airline=other")].tolist() == [1.0, 1.0, 1.0]


def test_forecaster_gives_distributions_and_reacts_to_inbound_delay(tmp_path) -> None:  # type: ignore[no-untyped-def]
    forecaster = load_forecaster(bundle(tmp_path))
    assert isinstance(forecaster, MLForecaster)
    calm = forecaster.predict((1, 0, 0), 600, False, FlightContext(inbound_delay=0.0))
    late = forecaster.predict((1, 0, 0), 600, True, FlightContext(inbound_delay=40.0))
    assert sum(calm) == pytest.approx(1.0)
    assert late[0] < calm[0]
    assert load_forecaster(tmp_path / "missing.joblib") is None


def test_delay_module_offers_the_trained_model_and_can_switch(tmp_path) -> None:  # type: ignore[no-untyped-def]
    state = generate_day(7, DayConfig(n_flights=60))
    module = DelayModule(model_path=str(bundle(tmp_path)))
    module.initial_events(state)
    assert set(module.forecasters) == {"bayes", "ml"}
    module.use("ml")
    flight = next(iter(state.departures()))
    probs, expected, late = module.predict(flight, 0, state)
    assert sum(probs) == pytest.approx(1.0)
    assert 0.0 <= late <= 1.0
    context = module.context(flight)
    assert context.distance_miles > 0 and context.congestion >= 1


def test_batch_prediction_matches_one_at_a_time(tmp_path) -> None:  # type: ignore[no-untyped-def]
    forecaster = load_forecaster(bundle(tmp_path))
    assert forecaster is not None
    cases = [
        (600 + 60 * k, k % 2 == 0, FlightContext(inbound_delay=float(10 * k))) for k in range(6)
    ]
    many = forecaster.predict_many(cases)
    for (minute, late, ctx), probs in zip(cases, many, strict=True):
        assert probs == pytest.approx(forecaster.predict((1, 0, 0), minute, late, ctx))
    assert forecaster.predict_many([]) == []
