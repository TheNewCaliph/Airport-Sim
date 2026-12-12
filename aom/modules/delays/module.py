"""M4 as an engine module: forecasts delays, spreads them along rotations.

Event flow (Project Scope 4.4):

* WEATHER_CHANGED   once an hour the weather is observed; M4 forecasts the next
                    hours with the Markov chain, refreshes DELAY_PREDICTED for
                    every flight in the next 6 hours, and in a storm emits
                    SLOT_SHORTAGE when more flights want the runway than it can
                    serve. A user-injected storm changes the hidden world first.
* TICK              the hidden world reveals each flight's real delay one hour
                    before it flies, as FLIGHT_DELAYED
* FLIGHT_DELAYED    the delay is spread along the aircraft's later flights by
                    breadth-first propagation (FLIGHT_DELAYED, cause
                    "propagation"); connections that fall below the minimum
                    are flagged; a severe delay in a storm cancels the flight
* DEPARTURE, ARRIVAL  the forecast made before the reveal is scored against
                    what happened (Brier score, accuracy)

Prediction and reality are kept apart: the forecaster sees only the weather
observation, the time of day and the inbound aircraft's status; the delays come
from :class:`World`, which it cannot see.
"""

from __future__ import annotations

from aom.core.hash_table import HashTable
from aom.core.sorting import merge_sort
from aom.engine.bus import EventBus
from aom.engine.events import (
    delay_predicted,
    flight_cancelled,
    flight_delayed,
    slot_shortage,
    weather_changed,
)
from aom.model.entities import Direction, Event, EventType, Flight, FlightStatus
from aom.model.state import AirportState
from aom.modules.delays.bayes import (
    TYPICAL_MINUTES,
    BayesNet,
    delay_class,
)
from aom.modules.delays.forecast import BayesForecaster, FlightContext, Forecaster
from aom.modules.delays.fuzzy import infer
from aom.modules.delays.propagation import RotationGraph, propagate
from aom.modules.delays.training import TrainingReport, train
from aom.modules.delays.weather import (
    STATES,
    STORM,
    Distribution,
    forecast,
    point_mass,
    state_index,
)
from aom.modules.delays.world import HOURS, World

HORIZON_HOURS = 6  # how far ahead flights are forecast
MODEL_PATH = "models/delay_model.joblib"  # M8's trained model, if it has been trained
MILES_PER_KM = 0.621371
REVEAL_LEAD = 60  # the world shows a flight's real delay this long before it flies
STORM_CAPACITY = 6  # departures the runway can serve in a storm hour (one every 10 min)
CANCEL_MINUTES = 120  # a delay this long in a storm cancels the flight
MAX_AUTO_CANCELS = 2
MIN_NOTICE = 30  # never cancel a flight that is about to leave
CHANGE_EXPECTED = 2.0  # re-announce a forecast when it moves by this many minutes
CHANGE_PROBABILITY = 0.02
_FINISHED = (FlightStatus.DEPARTED, FlightStatus.ARRIVED, FlightStatus.CANCELLED)

Prediction = tuple[tuple[float, float, float], float, float]  # (classes, expected, P(late))


class DelayModule:
    """Delay forecasting, weather and propagation for the home airport."""

    name = "delays"
    subscribes: tuple[EventType, ...] = (
        EventType.SCHEDULE_LOADED,
        EventType.WEATHER_CHANGED,
        EventType.FLIGHT_DELAYED,
        EventType.FLIGHT_CANCELLED,
        EventType.DEPARTURE,
        EventType.ARRIVAL,
        EventType.TICK,
    )

    def __init__(
        self,
        cancel_minutes: int = CANCEL_MINUTES,
        max_auto_cancels: int = MAX_AUTO_CANCELS,
        storm_capacity: int = STORM_CAPACITY,
        model_path: str | None = MODEL_PATH,
    ) -> None:
        self.model_path = model_path
        self._coords: dict[str, tuple[float, float]] = {}
        self._hourly: HashTable[int, int] = HashTable()
        self.cancel_minutes = cancel_minutes
        self.max_auto_cancels = max_auto_cancels
        self.storm_capacity = storm_capacity
        self.loaded = False
        self.world: World | None = None
        self.graph: RotationGraph | None = None
        self.net: BayesNet | None = None
        self.report: TrainingReport | None = None
        self.forecasters: dict[str, Forecaster] = {}
        self.active = "bayes"
        self.weather = 0  # latest observed weather state
        self.observed: list[str | None] = [None] * HOURS  # weather seen in each past hour
        self.hour = 0
        self.outlook: list[Distribution] = [point_mass(0)] * (HORIZON_HOURS + 1)
        self.predictions: dict[str, Prediction] = {}
        self.stats: dict[str, int] = {
            "forecasts": 0,
            "revealed": 0,
            "propagated": 0,
            "auto_cancels": 0,
            "slot_shortages": 0,
            "storm_hours": 0,
            "scored": 0,
            "correct": 0,
        }
        self.brier_sum = 0.0
        self.baseline_sum = 0.0
        self._reveal_at: HashTable[int, list[str]] = HashTable()
        self._revealed: HashTable[str, bool] = HashTable()
        self._scored: HashTable[str, tuple[float, float, float]] = HashTable()
        self.at_risk: dict[str, tuple[str, str]] = {}  # pnr -> (arrival, departure)
        self._short_hours: list[int] = []  # storm hours whose slots were already allocated

    # ------------------------------------------------------------------ set-up

    def initial_events(self, state: AirportState) -> list[Event]:
        """An observation of the weather at the start of every hour. O(24)."""
        self._load(state)
        assert self.world is not None
        return [
            weather_changed(hour * 60, hour, STATES[self.world.state(hour)], "world")
            for hour in range(HOURS)
        ]

    def use(self, name: str) -> None:
        """Switch to another forecaster (e.g. M8's trained model). O(1)."""
        if name not in self.forecasters:
            raise ValueError(f"unknown forecaster {name!r}")
        self.active = name

    def register(self, forecaster: Forecaster) -> None:
        """Make another forecaster available to switch to. O(1)."""
        self.forecasters[forecaster.name] = forecaster

    def _load(self, state: AirportState) -> None:
        if self.loaded:
            return
        seed = state.seed if state.seed is not None else 0
        self.world = World(seed)
        self.net, self.report = train(seed)
        self.forecasters["bayes"] = BayesForecaster(self.net)
        self._load_ml()
        self._load_context(state)
        self.graph = RotationGraph(state)
        for flight in state.flights:
            minute = max(0, flight.local_time - REVEAL_LEAD)
            if minute not in self._reveal_at:
                self._reveal_at.put(minute, [])
            self._reveal_at.get(minute).append(flight.flight_id)
        self.loaded = True

    def _load_ml(self) -> None:
        """Offer M8's trained model too, if it exists and its libraries are installed."""
        if self.model_path is None:
            return
        try:
            from aom.ml.forecaster import load_forecaster

            forecaster = load_forecaster(self.model_path)
        except ImportError:
            return
        if forecaster is not None:
            self.register(forecaster)

    def _load_context(self, state: AirportState) -> None:
        """Airport coordinates and departures per hour, for the learned model's features."""
        from aom.modules.rebooking.module import with_airports
        from aom.modules.rebooking.network import NetworkConfig, generate_network

        codes = [state.code]
        for flight in state.flights:
            codes.extend((flight.origin, flight.destination))
        network = with_airports(generate_network(NetworkConfig(days=1)), codes)
        for airport in network.airports:
            self._coords[airport.code] = (airport.lat, airport.lon)
        for flight in state.departures():
            hour = flight.sched_dep // 60
            self._hourly.put(hour, (self._hourly.get(hour) if hour in self._hourly else 0) + 1)

    def context(self, flight: Flight) -> FlightContext:
        """The flight's features for a learned forecaster. O(r) for the inbound lookup."""
        from aom.modules.rebooking.network import great_circle_km

        a = self._coords.get(flight.origin)
        b = self._coords.get(flight.destination)
        miles = 500.0
        if a is not None and b is not None:
            miles = great_circle_km(a[0], a[1], b[0], b[1]) * MILES_PER_KM
        hour = flight.sched_dep // 60
        congestion = self._hourly.get(hour) if hour in self._hourly else 0
        inbound: float | None = None
        assert self.graph is not None
        prev = self.graph.previous(flight)
        if prev is not None and (prev.flight_id in self._revealed or prev.status in _FINISHED):
            inbound = float(max(0, prev.est_dep - prev.sched_dep))
        return FlightContext(
            flight.airline, flight.origin, flight.destination, miles, congestion, inbound
        )

    # ------------------------------------------------------------------ events

    def on_event(self, event: Event, state: AirportState, bus: EventBus) -> list[Event]:
        """Handle one event. O(f) per weather hour, O(rotation) per delay, O(1) per tick."""
        self._load(state)
        kind = event.type
        if kind is EventType.TICK:
            return self._reveal(state, event.time)
        if kind is EventType.WEATHER_CHANGED:
            return self._weather(event, state)
        if kind is EventType.FLIGHT_DELAYED:
            return self._delayed(event, state)
        if kind in (EventType.DEPARTURE, EventType.ARRIVAL):
            self._score(state.flight(event.subject))
        elif kind is EventType.FLIGHT_CANCELLED:
            self._drop(event.subject)
        return []

    # ----------------------------------------------------------------- weather

    def _weather(self, event: Event, state: AirportState) -> list[Event]:
        assert self.world is not None
        source = event.payload.get("source")
        hour = event.payload.get("hour")
        if not isinstance(hour, int) or not 0 <= hour < HOURS:
            return []
        if source == "user":
            self.world.inject(hour, state_index(str(event.payload.get("state", "clear"))))
            if hour > event.time // 60:
                # A storm announced for a later hour: air traffic control cuts that hour's
                # runway capacity now, as a ground delay program would, before the storm's
                # own delays are known. The weather itself is observed when the hour comes.
                if self.world.state(hour) == STORM:
                    return self._shortage(state, event.time, hour)
                return []
        elif source != "world":
            return []
        return self._observe(state, event.time, hour)

    def _observe(self, state: AirportState, now: int, hour: int) -> list[Event]:
        assert self.world is not None
        self.weather = self.world.state(hour)
        self.hour = hour
        self.observed[hour] = STATES[self.weather]
        dist = point_mass(self.weather)
        self.outlook = [forecast(dist, k) for k in range(HORIZON_HOURS + 1)]
        events: list[Event] = []
        for flight in state.flights:
            if flight.status in _FINISHED:
                continue
            if not 0 <= flight.est_local_time - now < HORIZON_HOURS * 60 + 60:
                continue
            events.extend(self._announce(flight, now, state))
        if self.weather == STORM:
            self.stats["storm_hours"] += 1
            events.extend(self._shortage(state, now, hour))
        return events

    def _shortage(self, state: AirportState, now: int, hour: int) -> list[Event]:
        if hour in self._short_hours:
            return []  # this hour's slots have already been shared out
        start, end = hour * 60, hour * 60 + 60
        waiting: list[Flight] = []
        for flight in state.departures():
            if flight.status in _FINISHED:
                continue
            if start <= flight.est_dep < end and flight.est_dep >= now:
                waiting.append(flight)
        if len(waiting) <= self.storm_capacity:
            return []
        merge_sort(waiting, key=lambda f: (f.est_dep, f.flight_id))
        self._short_hours.append(hour)
        self.stats["slot_shortages"] += 1
        return [slot_shortage(now, start, end, self.storm_capacity, [f.flight_id for f in waiting])]

    # ------------------------------------------------------------- predictions

    def predict(self, flight: Flight, now: int, state: AirportState) -> Prediction:
        """The forecast for one flight from the evidence M4 has. O(108)."""
        delay = flight.delay
        if flight.flight_id in self._revealed or delay > 0:
            known = delay_class(delay)
            probs = (
                1.0 if known == 0 else 0.0,
                1.0 if known == 1 else 0.0,
                1.0 if known == 2 else 0.0,
            )
            return probs, float(delay), 1.0 if delay >= 15 else 0.0
        ahead = flight.est_local_time // 60 - self.hour
        weather = self.outlook[min(max(ahead, 0), HORIZON_HOURS)]
        inbound = self._inbound_late(flight, now)
        forecaster = self.forecasters[self.active]
        context = self.context(flight) if self.active != "bayes" else None
        probs = forecaster.predict(weather, flight.est_local_time, inbound, context)
        expected = 0.0
        for k in range(3):
            expected += probs[k] * TYPICAL_MINUTES[k]
        return probs, expected, probs[1] + probs[2]

    def _inbound_late(self, flight: Flight, now: int) -> bool | None:
        assert self.graph is not None
        prev = self.graph.previous(flight)
        if prev is None:
            return None
        if prev.flight_id not in self._revealed and prev.status not in _FINISHED:
            return None
        return prev.status is not FlightStatus.CANCELLED and prev.est_arr - prev.sched_arr >= 15

    def _announce(self, flight: Flight, now: int, state: AirportState) -> list[Event]:
        """A DELAY_PREDICTED event if the forecast moved enough to matter. O(108)."""
        new = self.predict(flight, now, state)
        old = self.predictions.get(flight.flight_id)
        self.predictions[flight.flight_id] = new
        if old is not None:
            moved = (
                abs(new[1] - old[1]) >= CHANGE_EXPECTED
                or abs(new[2] - old[2]) >= CHANGE_PROBABILITY
            )
            if not moved:
                return []
        self.stats["forecasts"] += 1
        return [delay_predicted(now, flight.flight_id, new[0], new[1], self.active)]

    # ------------------------------------------------------- the hidden world

    def _reveal(self, state: AirportState, now: int) -> list[Event]:
        assert self.world is not None
        if now not in self._reveal_at:
            return []
        events: list[Event] = []
        for flight_id in self._reveal_at.get(now):
            flight = state.flight(flight_id)
            if flight.status in _FINISHED or flight_id in self._revealed:
                continue
            events.extend(self._reveal_one(flight, now, state))
        return events

    def _reveal_one(self, flight: Flight, now: int, state: AirportState) -> list[Event]:
        assert self.world is not None
        self._scored.put(flight.flight_id, self.predict(flight, now, state)[0])
        hour = min(max(flight.local_time // 60, 0), HOURS - 1)
        inbound = self._inbound_late(flight, now) is True
        minutes, _ = self.world.intrinsic_delay(flight.flight_id, hour, inbound)
        self._revealed.put(flight.flight_id, True)
        self.stats["revealed"] += 1
        extra = minutes - flight.delay if minutes >= 15 else 0
        if extra <= 0:
            return self._announce(flight, now, state)
        cause = f"world: {STATES[self.world.state(hour)]}"
        return [flight_delayed(now, flight.flight_id, extra, cause)]

    # ----------------------------------------------------------- delay handling

    def _delayed(self, event: Event, state: AirportState) -> list[Event]:
        assert self.graph is not None
        flight = state.flight(event.subject)
        minutes = event.payload.get("minutes")
        out: list[Event] = []
        if event.detail != "propagation" and isinstance(minutes, int):
            for knock in propagate(self.graph, flight.flight_id, minutes):
                self.stats["propagated"] += 1
                out.append(
                    flight_delayed(event.time, knock.flight_id, knock.minutes, "propagation")
                )
        out.extend(self._maybe_cancel(flight, event.time))
        self._flag_connections(flight, state)
        if flight.status is not FlightStatus.CANCELLED:
            out.extend(self._announce(flight, event.time, state))
        for nxt in self.graph.successors(flight.flight_id):
            if (
                nxt.status not in _FINISHED
                and 0 <= nxt.est_local_time - event.time < HORIZON_HOURS * 60 + 60
            ):
                out.extend(self._announce(nxt, event.time, state))
        return out

    def _maybe_cancel(self, flight: Flight, now: int) -> list[Event]:
        if (
            self.weather == STORM
            and flight.direction is Direction.DEPARTURE
            and flight.delay >= self.cancel_minutes
            and flight.status not in _FINISHED
            and flight.est_dep - now > MIN_NOTICE
            and self.stats["auto_cancels"] < self.max_auto_cancels
        ):
            self.stats["auto_cancels"] += 1
            return [flight_cancelled(now, flight.flight_id, "M4: severe storm delay")]
        return []

    def _flag_connections(self, flight: Flight, state: AirportState) -> None:
        """Connecting passengers whose connection is now below their minimum. O(manifest)."""
        for pnr in flight.manifest:
            passenger = state.passenger(pnr)
            if len(passenger.itinerary) < 2:
                continue
            arriving = state.flight(passenger.itinerary[0])
            leaving = state.flight(passenger.itinerary[1])
            if (
                leaving.status is FlightStatus.CANCELLED
                or arriving.status is FlightStatus.CANCELLED
            ):
                self.at_risk.pop(pnr, None)
                continue
            if leaving.est_dep - arriving.est_arr < passenger.min_connection:
                self.at_risk[pnr] = (arriving.flight_id, leaving.flight_id)
            else:
                self.at_risk.pop(pnr, None)

    # ------------------------------------------------------------------ scoring

    def _score(self, flight: Flight) -> None:
        """Compare the forecast made before the reveal with what happened. O(1)."""
        if flight.flight_id not in self._scored or self.report is None:
            self.predictions.pop(flight.flight_id, None)
            return
        probs = self._scored.remove(flight.flight_id)
        actual = delay_class(flight.delay)
        base = self.report.baseline
        for k in range(3):
            observed = 1.0 if actual == k else 0.0
            self.brier_sum += (probs[k] - observed) ** 2
            self.baseline_sum += (base[k] - observed) ** 2
        best = 0
        for k in range(1, 3):
            if probs[k] > probs[best]:
                best = k
        self.stats["scored"] += 1
        self.stats["correct"] += 1 if best == actual else 0
        self.predictions.pop(flight.flight_id, None)

    def _drop(self, flight_id: str) -> None:
        self.predictions.pop(flight_id, None)
        if flight_id in self._scored:
            self._scored.remove(flight_id)

    def alerts(self, ids: list[str]) -> dict[str, str]:
        """Fuzzy alert level of every forecast flight that is above "none". O(f * rules)."""
        out: dict[str, str] = {}
        for fid in ids:
            _, expected, probability = self.predictions[fid]
            level = infer(expected, probability).level
            if level != "none":
                out[fid] = level
        return out

    # ----------------------------------------------------------------- snapshot

    def snapshot(self, state: AirportState) -> dict[str, object]:
        """Weather, forecasts and accuracy for the Delays tab. O(f log f)."""
        self._load(state)
        ids = [fid for fid in self.predictions]
        merge_sort(ids)
        scored = self.stats["scored"]
        report = self.report
        return {
            "weather": STATES[self.weather],
            "observed": list(self.observed),
            "hour": self.hour,
            "forecast": [[round(p, 4) for p in dist] for dist in self.outlook],
            "model": self.active,
            "models": sorted(self.forecasters),
            "probability": {fid: round(self.predictions[fid][2], 4) for fid in ids},
            "distribution": {fid: [round(p, 4) for p in self.predictions[fid][0]] for fid in ids},
            "alerts": self.alerts(ids),
            "expected": {fid: round(self.predictions[fid][1], 1) for fid in ids},
            "stats": dict(self.stats),
            "brier": round(self.brier_sum / scored, 4) if scored else None,
            "brier_baseline": round(self.baseline_sum / scored, 4) if scored else None,
            "accuracy": round(self.stats["correct"] / scored, 4) if scored else None,
            "training": None
            if report is None
            else {
                "train_samples": report.train_samples,
                "test_samples": report.test_samples,
                "brier_prior": round(report.brier_prior, 4),
                "brier_learned": round(report.brier_learned, 4),
                "brier_baseline": round(report.brier_baseline, 4),
                "accuracy": round(report.accuracy_learned, 4),
            },
            "connections_at_risk": len(self.at_risk),
        }


__all__ = ["DelayModule"]
