"""M7 as an engine module: two airlines bargain for scarce runway slots.

Event flow (Project Scope 4.4):

* SLOT_SHORTAGE   a storm leaves ``capacity`` departure slots in a window. Other
                  airlines keep their first-scheduled, first-served slots; the
                  home carrier (A) and its main rival (B) play the alpha-beta
                  game for the rest. Emits SLOT_ALLOCATED, then FLIGHT_DELAYED
                  (cause "slot") for every flight that now leaves later.

If one airline has no flights in the window, the other simply takes the slots
in order and no search runs. Ties in utility go to the earlier scheduled
flight, because moves are tried in a fixed, stable order.
"""

from __future__ import annotations

from aom.engine.bus import EventBus
from aom.engine.events import flight_delayed
from aom.model.entities import Event, EventType, Flight, FlightStatus
from aom.model.state import AirportState
from aom.modules.slots.game import PASS, A, B, SlotFlight, SlotGame, fcfs
from aom.modules.slots.search import Options, PlayedGame, Searcher, play

HOME_CARRIER = "PK"
PUSHED_PAST = 30  # minutes after the window that flights without a slot leave
KEPT_GAMES = 5


class SlotModule:
    """Runway slot allocation under a storm."""

    name = "slots"
    subscribes: tuple[EventType, ...] = (EventType.SLOT_SHORTAGE,)

    def __init__(self, options: Options | None = None) -> None:
        self.options = options or Options()
        self.games: list[dict[str, object]] = []
        self.last_game: SlotGame | None = None
        self.last_play: PlayedGame | None = None
        self.comparison: dict[str, object] | None = None
        self._best_size = 0  # the comparison uses the largest game seen today

    def on_event(self, event: Event, state: AirportState, bus: EventBus) -> list[Event]:
        """Allocate the window's slots. O(moves * node budget)."""
        if event.type is not EventType.SLOT_SHORTAGE:
            return []
        return self._shortage(event, state)

    # ---------------------------------------------------------------- the game

    def _shortage(self, event: Event, state: AirportState) -> list[Event]:
        start = event.payload.get("start")
        end = event.payload.get("end")
        capacity = event.payload.get("capacity")
        ids = event.payload.get("flights")
        if not (isinstance(start, int) and isinstance(end, int) and isinstance(capacity, int)):
            return []
        if not isinstance(ids, list) or capacity < 1:
            return []
        flights = [state.flight(str(i)) for i in ids]
        flights = [
            f for f in flights if f.status not in (FlightStatus.DEPARTED, FlightStatus.CANCELLED)
        ]
        step = max(1, (end - start) // capacity)
        slots = tuple(start + k * step for k in range(capacity))
        late = end + PUSHED_PAST
        a_name, b_name = self._players(flights)

        everyone = tuple(self._slot_flight(f, A, state) for f in flights)
        baseline = fcfs(slots, everyone)
        departure: dict[str, int] = {f.flight_id: late for f in flights}
        game_slots: list[int] = []
        for k, index in enumerate(baseline):
            if index >= 0 and flights[index].airline not in (a_name, b_name):
                departure[flights[index].flight_id] = slots[k]  # other airlines keep FCFS
            else:
                game_slots.append(slots[k])
        players = [f for f in flights if f.airline in (a_name, b_name)]
        contestants = tuple(
            self._slot_flight(f, A if f.airline == a_name else B, state) for f in players
        )
        record: dict[str, object] = {
            "time": event.time,
            "window": [start, end],
            "capacity": capacity,
            "airline_a": a_name,
            "airline_b": b_name,
            "searched": False,
        }
        if game_slots and contestants and b_name:
            game = SlotGame(tuple(game_slots), contestants, late, seed=event.time)
            played = play(game, self.options)
            for slot, index in zip(game.slots, played.final.assigned, strict=True):
                if index >= 0:
                    departure[contestants[index].flight_id] = slot
            size = len(game.slots) * len(game.flights)
            if len(game.moves(game.initial())) > 1 and size >= self._best_size:
                self._best_size = size
                self.last_game, self.last_play, self.comparison = game, played, None
            record.update(self._summary(game, played, contestants))
            record["searched"] = True
        else:
            for slot in game_slots:  # one airline alone: it takes the slots in order
                for f in sorted(players, key=lambda x: (x.est_dep, x.flight_id)):
                    if departure[f.flight_id] == late and f.est_dep <= slot:
                        departure[f.flight_id] = slot
                        break
        record["fcfs_cost"] = round(self._cost(everyone, slots, baseline, late), 1)
        record["allocation"] = [[f.flight_id, f.airline, departure[f.flight_id]] for f in flights]
        record["game_cost"] = round(
            sum(self._slot_flight(f, A, state).cost(departure[f.flight_id]) for f in flights), 1
        )
        self.games.append(record)
        del self.games[:-KEPT_GAMES]
        out = [
            Event(
                event.time,
                EventType.SLOT_ALLOCATED,
                detail=f"{a_name} vs {b_name or '-'}",
                payload={k: v for k, v in record.items() if k != "turns"},
            )
        ]
        for flight in flights:
            extra = departure[flight.flight_id] - flight.est_dep
            if extra > 0:
                out.append(flight_delayed(event.time, flight.flight_id, extra, "slot"))
        return out

    @staticmethod
    def _players(flights: list[Flight]) -> tuple[str, str]:
        counts: dict[str, int] = {}
        for f in flights:
            counts[f.airline] = counts.get(f.airline, 0) + 1
        ranked = sorted(counts, key=lambda name: (-counts[name], name))
        a = HOME_CARRIER if HOME_CARRIER in counts else (ranked[0] if ranked else "")
        others = [name for name in ranked if name != a]
        return a, (others[0] if others else "")

    @staticmethod
    def _slot_flight(flight: Flight, player: int, state: AirportState) -> SlotFlight:
        pax = 0
        connecting = 0
        for pnr in flight.manifest:
            pax += 1
            if state.passenger(pnr).is_connecting:
                connecting += 1
        return SlotFlight(flight.flight_id, player, flight.est_dep, float(pax + connecting))

    @staticmethod
    def _cost(
        flights: tuple[SlotFlight, ...], slots: tuple[int, ...], assigned: list[int], late: int
    ) -> float:
        placed = [late] * len(flights)
        for slot, index in zip(slots, assigned, strict=True):
            if index >= 0:
                placed[index] = slot
        return sum(f.cost(placed[i]) for i, f in enumerate(flights))

    @staticmethod
    def _summary(
        game: SlotGame, played: PlayedGame, contestants: tuple[SlotFlight, ...]
    ) -> dict[str, object]:
        turns = [
            {
                "player": "A" if t.player == A else "B",
                "move": "pass" if t.move == PASS else contestants[t.move].flight_id,
                "slot": game.slots[t.slot] if t.slot < len(game.slots) else None,
                "value": round(t.value, 1),
                "nodes": t.nodes,
                "depth": t.depth,
            }
            for t in played.turns
        ]
        return {
            "utility": round(played.utility, 1),
            "nodes": played.nodes,
            "cutoffs": played.cutoffs,
            "tt_hits": played.tt_hits,
            "turns": turns,
        }

    # ------------------------------------------------------------- Slots tab

    def compare(self) -> dict[str, object] | None:
        """Re-search the largest game's opening position with each switch off. O(searches).

        Every variant searches the same depth, so the value must not change;
        only the node counts do. Used by the Slots tab's pruning toggle.
        """
        game = self.last_game
        if game is None:
            return None
        state = game.initial()
        if game.is_terminal(state):
            return None
        depth = min(6, 2 * len(game.slots))
        out: dict[str, object] = {"depth": depth}
        for label, options in (
            ("alpha-beta + table + ordering", Options(node_budget=None)),
            ("alpha-beta + ordering", Options(table=False, node_budget=None)),
            ("alpha-beta only", Options(table=False, ordering=False, node_budget=None)),
            ("minimax (no pruning)", Options(pruning=False, table=False, node_budget=None)),
        ):
            searcher = Searcher(game, options)
            move, value = searcher.best_move(state, depth)
            out[label] = {"nodes": searcher.stats.nodes, "value": round(value, 1)}
        self.comparison = out
        return out

    def snapshot(self, state: AirportState) -> dict[str, object]:
        """The recent games and the last comparison for the Slots tab. O(games)."""
        return {
            "games": list(self.games),
            "comparison": self.comparison,
            "node_budget": self.options.node_budget,
        }
