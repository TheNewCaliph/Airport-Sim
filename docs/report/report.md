---
title: "Airport Operations Manager"
subtitle: "Joint project report: Data Structures and Algorithms, and Artificial Intelligence"
author: "Abdullah Owais, Rayyan, Rabeet — NUST PNEC, BS Computer Science"
date: "December 2026"
geometry: "a4paper, margin=2.2cm"
fontsize: 11pt
toc: true
numbersections: true
colorlinks: true
---

# Introduction

An airport's operating day is a chain of decisions made under pressure: which gate each aircraft
uses, how passengers are rebooked when a flight is cancelled, how a storm spreads delays through the
schedule, how many security lanes to open, and how scarce runway slots are shared out. The
**Airport Operations Manager (AOM)** simulates one day at a busy airport (Karachi, KHI) and makes
each of those decisions with an algorithm taught in our two courses, running on data structures we
wrote ourselves.

The system is a discrete-event simulation. A generated day of about 200 flights, 90 aircraft and
30,000 passengers flows through eight modules that talk only through events. A desktop dashboard
shows the airport live, and every module can also run headless for the experiments in section 5.

**What the project shows.**

* Every structure the simulation relies on (dynamic array, linked lists, stack, queues and deque,
  hash table, binary heap, BST and AVL tree, graph, five sorts, binary search) is our own, in
  `aom/core`, without `dict`, `set`, `heapq`, `bisect`, `collections` or `sorted()`.
* Every AI topic in the course outline has a real job: forward chaining and first-order rules,
  constraint satisfaction, uninformed and informed search, local search, adversarial search,
  Bayesian networks, Markov models and fuzzy logic.
* The machine-learning requirement is met on real data: one million US flights from 2025, with two
  models written from scratch and one existing library model, compared honestly.

The repository contains 809 automated tests, a deterministic run log, and an experiments harness
that regenerates every number and figure in this report (`python -m aom.experiments.dsa`,
`python -m aom.experiments.ai`, `python -m aom.ml.train`, `python -m aom.experiments.targets`).

# System design

## Architecture

The design has three layers.

1. **Core library** (`aom/core`): the graded data structures, strictly typed and fully tested.
2. **Model and engine** (`aom/model`, `aom/engine`): entities (flights, aircraft, gates,
   passengers), the seeded day generator, the event queue and bus, the run log and the immutable
   snapshot the dashboard draws.
3. **Decision modules** (`aom/modules`, `aom/ml`) and the **dashboard** (`aom/ui`).

| Module | Decision | Main techniques |
|---|---|---|
| M1 Schedule | Live departure and arrival boards | AVL trees, range queries, linked lists |
| M2 Gates | Which gate each turn uses | Horn rules + forward chaining, CSP (AC-3, FC, MRV, LCV), min-conflicts |
| M3 Rebooking | New itineraries for stranded passengers | BFS, DFS, IDS, UCS, greedy, A*; priority heap; hash-table cache |
| M4 Delays | How late each flight will be | Markov weather, Bayesian network, BFS propagation, fuzzy alerts |
| M5 Engine + dashboard | Time, events, display | Binary-heap event queue, hash table of linked lists, Qt threads |
| M6 Terminal | Queues and staffing | Markov journey, circular queues, deques, heap, simulated annealing |
| M7 Slots | Runway slots in a storm | Minimax, alpha-beta, Zobrist transposition table, iterative deepening |
| M8 ML delays | Delay class from real data | Logistic regression and CART from scratch, gradient boosting |

## The event-driven core

Time jumps from one event to the next. Events wait in **our binary min-heap**, keyed by
`(minute, type priority, sequence)`: the type priority makes a departure free its gate before an
arrival at the same minute claims one, and the sequence number keeps equal events in the order they
were created, so every run is reproducible.

Modules subscribe to event types. The bus keeps **our hash table** from event type to a **linked
list** of subscribed modules, built once at start-up. For each event the engine first writes the
facts it states (new estimated times, a cancelled status) into the single `AirportState`, then
delivers it to each subscriber. A module returns new events instead of calling another module, so
modules never depend on each other and each can be tested alone with a fake bus.

A `TICK` event every simulated minute triggers a snapshot: an immutable, read-only record of the
airport and of each module's dashboard data. The dashboard only ever sees snapshots, so the engine
thread and the window share nothing that can change. Each snapshot is also written to a JSON-lines
run log as a delta from the previous one; the same seed always produces a byte-identical log, which a
test checks.

## Main event flow

| Event | Emitted by | Handled by |
|---|---|---|
| `SCHEDULE_LOADED` | M1 | M2 (initial plan), M6 (staffing plan) |
| `WEATHER_CHANGED` | M4 (hourly observation) or the user | M4, M6 |
| `DELAY_PREDICTED` | M4 | M2 (marks turns at risk), dashboard |
| `FLIGHT_DELAYED` | M4 (the world, propagation), M7, the user | M1, M2 (repair), M4 (propagation), M6 |
| `GATE_CONFLICT` | M2 | M2 (min-conflicts repair) |
| `GATE_ASSIGNED`, `GATE_CHANGED` | M2 | M6, dashboard |
| `FLIGHT_CANCELLED` | the user, or M4 in a severe storm | M1, M2, M3, M4, M6 |
| `PAX_REBOOKED` | M3 | M6 (re-entry at security), dashboard |
| `SLOT_SHORTAGE` | M4 (storm cuts runway capacity) | M7 |
| `SLOT_ALLOCATED` | M7 | dashboard; M7 also emits `FLIGHT_DELAYED` for its slots |
| `DEPARTURE`, `ARRIVAL` | engine | M2, M4, M6 |
| `TICK` | engine | M4 (reveals real delays), M6 (queues advance), snapshot |

# The core library

| Structure | Operations and cost | Used for |
|---|---|---|
| Dynamic array | append O(1) amortised, index O(1) | Base of the stack, heap and hash table |
| Singly linked list (head and tail pointers) | append, prepend, pop front O(1) | Manifests, subscriber lists, hash chains |
| Stack | push, pop O(1) amortised | CSP trail and undo, DFS and IDS |
| Queue, circular queue, deque | O(1) at the ends | BFS, AC-3, check-in counters, security lanes, command queue |
| Hash table (separate chaining) | O(1) average; resizes at load 0.75 | Indexes, visited sets, route cache, CPTs, transposition table |
| Binary min-heap (with decrease-key and remove) | push, pop O(log n) | Event queue, UCS and A* frontier, rebooking priority, service completions |
| BST and AVL tree | O(h); AVL keeps h = O(log n) | Departure-time indexes (AVL); BST as a baseline |
| Graph (adjacency lists) | BFS and DFS O(V + E) | Route network, rotations, gate constraint graph |
| Sorting | insertion, selection, bubble O(n^2); merge, quick O(n log n) | Boards, move ordering, the ML inbound-delay feature |
| Searching | linear O(n), binary O(log n) | Sorted departure arrays |

The hash function is a base-31 polynomial over characters (and over the parts of a tuple), so keys
land in the same buckets on every run; Python's own string hash changes between runs and would
have broken the deterministic run log. Property-based tests (Hypothesis) run thousands of random
operation sequences against a built-in oracle (`dict`, `heapq`, `collections.deque`, `sorted`).
A test fails the build if any banned built-in appears inside `aom/core`.

# The modules

Each decision module is an intelligent agent. Its PEAS description (performance measure,
environment, actuators, sensors) opens its section.

## M1 Schedule and indexes

**PEAS.** Performance: correct, current boards. Environment: the day's flights and their changing
estimates. Actuators: the boards and lookups. Sensors: delay and cancellation events.

Four AVL trees index departures and arrivals by scheduled and by estimated time, keyed by
`(minute, flight id)` so equal times stay distinct. A delay deletes one key and inserts the new one
in O(log n), so the live board is always in order; "everything departing between 14:00 and 15:00"
is a range query in O(log n + k). Each aircraft's rotation is a linked list of flight ids.

Flights arrive in time order, which is the worst case for a plain BST: on a 400-flight day the BST
built from the departures reaches height 210 while the AVL tree has height 8 (section 5.5). The
Inspector tab draws the live AVL tree level by level next to that BST height.

## M2 Gate assignment

**PEAS.** Performance: no two aircraft on one gate at once, every aircraft on a stand that fits
it, few remote stands, few gate changes. Environment: turns (an arrival and its departure), gates,
delays. Actuators: gate assignments and changes, holds. Sensors: schedule, delay, arrival and
departure events, manual requests.

**Rules and logic.** Which gates a turn may use follows from rules written in first-order form,
for example

$$\forall t, g:\ \mathit{Turn}(t) \land \mathit{Gate}(g) \land \mathit{SizeOK}(t, g) \land \mathit{CustomsOK}(t, g) \Rightarrow \mathit{Compatible}(t, g)$$

$$\forall t, f:\ \mathit{TurnArrival}(t, f) \land \mathit{International}(f) \Rightarrow \mathit{RequiresCustoms}(t)$$

$$\forall t, g, a, m:\ \mathit{Compatible}(t, g) \land \mathit{Airline}(t, a) \land \mathit{Prefers}(a, m) \land \mathit{InTerminal}(g, m) \Rightarrow \mathit{Preferred}(t, g)$$

These are grounded over the day's turns and gates into propositional Horn clauses and run by
**forward chaining**: a fact added to the agenda fires every rule whose body it completes, until
nothing new can be derived. An index by predicate and first argument makes this linear in the
number of facts instead of quadratic.

**CSP.** Variables are turns; domains are the compatible gates; a binary constraint joins two
turns whose buffered time intervals overlap (built with a sweep over turns sorted by start time).
The solver runs **AC-3** with our queue, then **backtracking** with **forward checking**, **MRV**
(fewest remaining values first) and **LCV** (the value that rules out least first), keeping its
trail of removed values on our stack so a backtrack restores domains exactly. A soft cost tries
contact gates before remote stands and the airline's preferred terminal first. A day is solved in
two stages, contact gates only and then with remote stands, and if no plan exists a greedy plan
holds the aircraft that cannot be placed.

**Repair.** When a delay makes two turns clash, **min-conflicts** starts from the current plan:
pick a turn in conflict, move it to the gate with the fewest clashes (ties to its current gate), and
repeat. Turns whose aircraft are already on stand are fixed. Manual moves from the dashboard are
validated against every hard constraint and can be undone in reverse order from our stack. An
independent validator re-checks every plan.

## M3 Rebooking

**PEAS.** Performance: every stranded passenger reaches their destination as early as possible,
most urgent first, with no overbooking. Environment: the time-dependent route network with seats.
Actuators: bookings. Sensors: cancellations.

The search state is (airport, minute the passenger is ready); an action takes a flight leaving at
or after that minute with a free seat; the goal is the passenger's destination; the path cost is
minutes of arrival delay plus 60 per extra leg. BFS, DFS, IDS, UCS, greedy best-first and A* are
all implemented. A*'s heuristic is great-circle distance to the destination divided by the fastest
speed of any flight in the network, which never overestimates the remaining time (admissible) and
obeys the triangle inequality (consistent).

Passengers wait in **our binary heap** by urgency (business cabin, special assistance, tight
connection, then original departure). After each booking the seat ledger, held in our hash table,
recomputes the free seats, so the next passenger's search sees the true availability; results are
cached by (origin, destination, ready time). A passenger with no route today is flagged for the
first reachable flight tomorrow. The engine wiring builds the network from the regional timetable
plus the airport's own flights with their real free seats, and handles a passenger whose new
flight is itself cancelled later. Rebooking the fullest flight of a day (about 330 passengers)
takes 0.04 s.

## M4 Delay prediction

**PEAS.** Performance: accurate delay probabilities (Brier score). Environment: weather, time of
day, congestion, inbound aircraft. Actuators: forecasts, slot shortages, cancellations in severe
storms. Sensors: weather observations, actual delays.

**Prediction and reality are kept apart.** A hidden "world" decides each flight's real delay from
true probability tables that M4 never sees; M4 only sees evidence, so its forecasts can be wrong
and their accuracy can be measured.

**Markov weather.** Weather moves hour by hour between clear, rain and storm with transition matrix

$$P = \begin{pmatrix} 0.85 & 0.12 & 0.03 \\ 0.30 & 0.60 & 0.10 \\ 0.10 & 0.40 & 0.50 \end{pmatrix}, \qquad \pi_{t+k} = \pi_t P^k$$

and the forecast $k$ hours ahead uses $P^k$ by repeated squaring.

**Bayesian network.** Weather $W$, time of day $T$, congestion $C$ (parents $T, W$), inbound delay
$I$ and departure delay $D$ (parents $W, C, I$):

$$P(W, T, C, I, D) = P(W)\,P(T)\,P(C \mid T, W)\,P(I)\,P(D \mid W, C, I)$$

$P(D \mid \text{evidence})$ is computed exactly by **enumeration**: sum the joint over the hidden
variables (at most 108 terms) and normalise, with the Markov forecast for the flight's hour as the
weather prior. The tables are stored in our hash table and **learned by counting** over 30
simulated past days with Laplace smoothing, then scored on 10 held-out days.

**Propagation.** Rotations form a graph with an edge to each aircraft's next flight. When a flight
is $\delta$ minutes late, the next one inherits $\max(0, \delta - \text{slack})$ where
slack is its scheduled ground time minus the minimum turnaround; a breadth-first walk with our
queue stops along each branch as soon as the delay is absorbed. Connecting passengers whose
connection falls below their minimum are flagged.

**Fuzzy alerts.** Expected delay and delay probability are fuzzified with triangular membership
functions (on time, slightly late, very late; unlikely, likely, almost certain); Mamdani rules
such as "very late AND almost certain $\to$ critical" use min for AND and max for aggregation;
the centroid of the result on a 0 to 100 scale gives a graded alert (none, watch, warning,
critical) instead of a hard threshold.

## M5 Engine and dashboard

The engine is described in section 2. The dashboard is one PySide6 window: a toolbar (clock, play
and pause, speed 1x, 10x or 60x simulated minutes per second, Inject storm, Cancel flight, Reset
day), the **2D airport view** above every tab, and six tabs. The engine runs in a `QThread`; the
window sends user commands through the engine's lock-guarded command queue (our queue), and other
requests (switch an algorithm, re-run an optimiser) through a second call queue, both drained by
the engine thread between events. Only the visible tab is redrawn each tick, so 60x stays smooth.

![The Operations tab: the airport view above a live gate chart that can be dragged.](figures/ui_operations.png){width=95%}

The airport view draws every aircraft at the point its phase (approach, landing, taxi in, at
gate, pushback, taxi out, holding, take-off) and progress place it; it is a pure function of the
snapshot. The Inspector tab shows our structures live.

![The Inspector tab: the departure AVL tree level by level, BST height for the same keys, hash chains and the event heap.](figures/ui_inspector.png){width=95%}

## M6 Terminal flow and staffing

**PEAS.** Performance: short waits, nobody misses a flight because of a queue, low staff cost.
Environment: passengers, counters, lanes, flights. Actuators: lanes and counters open per hour.
Sensors: departures, delays, cancellations, rebookings, weather.

Each passenger follows a Markov chain (arrived $\to$ check-in 0.60 or security 0.40; security
$\to$ gate 0.97 or re-screen 0.03; gate $\to$ boarded), with "missed" and "left" as further
absorbing states. Terminal arrivals follow a profile before departure (30% three to two hours
before, 50% two to one, 20% in the last hour), shifted later in a storm. Transfer passengers enter
at security after their inbound flight lands, and rebooked passengers re-enter at security.

Check-in counters are **circular queues** of fixed capacity with an overflow queue; security
lanes are **deques**, with passengers whose flight closes within 30 minutes pushed to the front;
business class uses a priority lane; service completions sit in **our heap**. Little's law
($L = \lambda W$) holds at security to within the test's 5%.

The staffing plan (lanes per hour, 1 to 8) minimises

$$J(s) = c_{\text{lane}} \sum_h s_h + w \sum_p \text{wait}_p + M \cdot \text{missed}$$

by **simulated annealing** (neighbour: one lane more or fewer in one hour; worse plans accepted
with probability $e^{-\Delta J / T}$; $T \leftarrow 0.95\,T$; 500 iterations) against **hill
climbing with random restarts**. Plans are scored by a cohort model of the queue, and because a
neighbour changes one hour, only that hour onwards is re-simulated, from checkpoints saved at
each hour. Counters are planned the same way, and the plan is re-optimised from the current hour
after a storm.

## M7 Runway slot bargaining

**PEAS.** Performance: low delay cost for the home carrier against a rival. Environment: the slots
left in a storm window and the waiting flights. Actuators: slot claims. Sensors: slot shortages.

When a storm leaves 6 departure slots an hour (announced as soon as the storm is forecast for a
later hour, as a ground delay program would be), other airlines keep their first-come-first-served
slots and the home carrier (A, MAX) and its main rival (B, MIN) play for the rest. In turn a player
claims the earliest free slot for one of its ready flights or passes. The utility for A is
B's delay cost minus A's, where a flight's cost is passengers $\times$ minutes late, counting
connecting passengers twice. Search is **alpha-beta** with **iterative deepening**, **move
ordering** by our merge sort (high-cost flights into early slots first, then the best move remembered
from the previous iteration), and a **transposition table** in our hash table keyed by a
**Zobrist hash**, storing whether each value is exact or a bound. Inside the simulation the budget
is a node count, so runs stay reproducible; the experiments also use a one-second time budget.

## M8 Machine-learning delay model

**Data.** All twelve 2025 monthly files of the US Bureau of Transportation Statistics on-time data
(339 MB), cleaned (diverted flights and rows without times dropped, cancellations kept aside),
restricted to the 30 busiest origin airports and sampled to 1,000,000 flights, the same share from
every month. Labels: under 15 minutes (76.8%), 15 to 60 (14.9%), over 60 (8.3%).

**Features known before departure only:** hour, day of week, month, airline, origin,
destination, distance, congestion (departures in the same hour at the origin, counted with our
hash table) and the delay of the same aircraft's previous flight that day (found by sorting by
tail number and time with our merge sort). A leakage test fails the build if any other column
reaches a model. The split is by time: January to August train (666,914), September and October
validation (169,010), November and December test (164,075).

**Models.** Majority-class and hourly-frequency baselines; our multinomial logistic regression
(softmax, cross-entropy, L2, mini-batch gradient descent, gradients checked numerically); our CART
decision tree (Gini, recursive splits, depth tuned on validation); scikit-learn's logistic
regression as a check on ours; scikit-learn's histogram gradient boosting, tuned on validation;
and M4's network with tables learned from the same training months (BTS has no weather column, so
weather is fixed at "clear").

**Class imbalance.** Models are trained to give calibrated probabilities, and a single class is
chosen by `argmax(m_k p_k)` with class weights $m$ tuned on the validation months to maximise
macro-F1. The probabilities stay untouched (so the Brier score is fair), while rare classes are
favoured when a decision must be made. Training with balanced class weights instead was also
measured: choosing the most likely class, it gives our logistic regression a much worse Brier score
(0.651 against 0.348) and a lower macro-F1 (0.390 against 0.544).

The best model is saved and wrapped as an M4 forecaster. The Delays tab can switch to it; each
simulated flight is mapped onto the same features. The simulated airport and its airlines are not
in the US data, so they fall into "other": the model still uses the hour, congestion and inbound
delay, which carry most of the signal, but this is a real limitation.

# Experiments

Each experiment runs headless over five seeds and reports means (standard deviations are in the
JSON files under `experiments/results/`).

## CSP techniques

Days of 50 to 600 flights, with the number of gates growing with the day (28 stands up to 200
flights), solved with plain backtracking, then adding forward checking, MRV and LCV, and AC-3.

| Flights | Plain backtracking | + forward checking | + MRV and LCV | + AC-3 |
|---|---|---|---|---|
| 50 | 53 nodes, 20 backtracks | 34, 0 | 34, 0 | 34, 0 |
| 200 | 443, 311 | 132, 0 | 132, 0 | 132, 0 |
| 400 | 1,328, 1,067 | 261, 0 | 261, 0 | 261, 0 |
| 600 | 2,747, 2,358 | 389, 0 | 389, 0 | 389, 0 |

Forward checking removes every backtrack on these days. MRV and LCV matter when the airport is
tight: keeping 28 stands while the day grows,

| Flights, 28 stands | Plain | + forward checking | + MRV and LCV | + AC-3 |
|---|---|---|---|---|
| 260 | 724 nodes, all solved | 172, all solved | 172, all solved | 172, all solved |
| 280 | 12,494, 60% solved | 12,110, 60% solved | **185, all solved** | 185, all solved |
| 300 | 18,350, 40% solved | 18,077, 40% solved | **6,157, 80% solved** | 6,157, 80% solved |

(node limit 30,000). AC-3 never removed a value here: with only "different gate" constraints and
domains of several gates, arc consistency can prune only once a domain shrinks to one value. It is
kept because manual moves and fixed turns create exactly such single-value domains, and it costs
little.

![CSP nodes against the size of the day.](../../experiments/results/csp.png){width=70%}

## Search strategies and heuristic strength

The same 300 random rebooking requests on the regional network:

| Search | Nodes expanded | Largest frontier | Mean cost | Mean legs |
|---|---|---|---|---|
| BFS | 1.7 | 18 | 871 | 1.37 |
| DFS | 12.1 | 6 | 1,849 | 4.82 |
| IDS | 2.0 | 1.4 | 871 | 1.37 |
| UCS | 17.9 | 140 | **731** | 1.60 |
| Greedy best-first | 2.2 | 41 | 905 | 1.40 |
| A* | 6.7 | 107 | **731** | 1.60 |

A* returned the same cost as UCS on every request (0 differences in 300) while expanding 62% fewer
nodes; on 500 further requests the great-circle heuristic saved **66%** of A*'s expansions compared
with $h = 0$. BFS and IDS find the fewest legs, not the earliest arrival; IDS does it with a tiny
frontier. Greedy is fast but 24% costlier than optimal, and DFS wanders into long itineraries,
which is why it is a contrast only.

![Nodes expanded per passenger by each search.](../../experiments/results/search.png){width=65%}

## Alpha-beta pruning

Slot games of 12 slots and 8 flights a side, searched to depth 6:

| Variant | Nodes | Depth reached in 1 s |
|---|---|---|
| Minimax | 164,876 | 5.0 |
| Alpha-beta | 5,212 | 8.4 |
| + move ordering | 1,461 | 9.0 |
| + transposition table | 1,461 | 9.0 |

Every variant returned exactly the same value on every game, as it must. Pruning cuts the nodes by
97%, and ordering a further 72%, pushing alpha-beta toward its best case; together they nearly
double the depth reached in one second. The transposition table adds nothing inside one fixed-depth search here:
slots are always filled in order, so two different move sequences almost never reach the same
position. Its value is across iterative-deepening iterations, where it supplies the best move of
the previous depth to try first.

![Nodes searched by each variant.](../../experiments/results/pruning.png){width=65%}

## Gate repair

Thirty delays that each created a clash on 200-flight days (about 132 live turns):

| | Time | Flights moved |
|---|---|---|
| Min-conflicts from the current plan | 0.24 ms | 1.0 |
| Solving from scratch | 6.1 ms | 16.8 |

Both always reached a valid plan, but min-conflicts was 25 times faster and moved one flight
instead of seventeen, and every gate change upsets passengers and ground crews.

## BST against AVL

Departure times inserted in time order, as a schedule arrives:

| n | BST height | AVL height | BST lookup | AVL lookup |
|---|---|---|---|---|
| 100 | 100 | 7 | 2.5 µs | 0.3 µs |
| 800 | 800 | 10 | 20.7 µs | 0.5 µs |
| 3,200 | 3,200 | 12 | 81.1 µs | 0.9 µs |

The BST degenerates into a list (height n) while the AVL tree stays logarithmic: 12 levels for
3,200 keys, inside the AVL bound of about $1.44 \log_2 n$.

![Tree height against n (log scales).](../../experiments/results/bst_vs_avl.png){width=60%}

## Sorting

Comparisons for 1,600 items:

| | Insertion | Selection | Bubble | Merge | Quick |
|---|---|---|---|---|---|
| Random | 643,937 | 1,279,200 | 1,278,331 | 15,364 | 19,099 |
| Nearly sorted (1% swaps) | **1,615** | 1,279,200 | 3,197 | 9,160 | 14,238 |

The quadratic sorts grow as $n^2$ and merge and quick sort as $n \log n$ on random input, but on
nearly sorted input insertion sort wins outright, which is why it re-sorts the nearly ordered
boards. Selection sort always makes $n(n-1)/2$ comparisons.

![Comparisons on random input.](../../experiments/results/sorting_random.png){width=48%}
![Comparisons on nearly sorted input.](../../experiments/results/sorting_nearly_sorted.png){width=48%}

## Hashing

With resizing switched off and 1,024 buckets:

| Load factor | 0.25 | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| Mean chain (non-empty buckets) | 1.12 | 1.29 | 1.45 | 1.61 | 1.93 | 2.34 |
| Longest chain | 3.0 | 4.4 | 4.6 | 6.0 | 7.0 | 8.0 |
| Lookup (µs) | 1.16 | 1.02 | 1.14 | 1.20 | 1.29 | 1.35 |

Chains grow with the load and lookups slow down slowly; with resizing on, the load never exceeded
0.7499 over 20,000 insertions, so lookups stay on the flat part of the curve.

## Staffing

Security plans for five 200-flight days:

| Method | Cost J | Passenger-minutes waited | Missed | Lane-hours |
|---|---|---|---|---|
| Fixed rule (enough lanes for each hour's arrivals) | 85,014 | 59,174 | 8.6 | 72 |
| All 8 lanes all day | 63,771 | 6,171 | 0 | 192 |
| Hill climbing, 5 restarts | 45,995 | 16,055 | 0 | 100 |
| **Simulated annealing** | **43,076** | **11,816** | **0** | 104 |

Annealing found the cheapest plan on each of the five days, with no missed flights; hill climbing
stops in local minima even with restarts.

## Delay prediction

**M4 in the simulation** (five seeds): learning the tables improved the held-out Brier score from
0.414 (reasoned prior estimates) to 0.406, against 0.462 for always predicting the historical
average; over whole simulated days the forecasts scored 0.479 against 0.619 for the average.

**M8 on real data** (November and December 2025, 164,075 flights; accuracy and macro-F1 use
decision weights tuned on the validation months):

| Model | Accuracy | Macro-F1 | Brier | Log loss |
|---|---|---|---|---|
| Majority class | 0.752 | 0.286 | 0.402 | 0.723 |
| Hourly frequencies | 0.553 | 0.363 | 0.392 | 0.705 |
| Logistic regression (ours) | 0.733 | 0.544 | 0.348 | 0.650 |
| Logistic regression (scikit-learn) | 0.728 | 0.541 | 0.349 | 0.651 |
| Decision tree (ours, depth 8) | **0.777** | **0.572** | 0.327 | 0.602 |
| Gradient boosting (scikit-learn) | 0.767 | **0.572** | **0.322** | **0.591** |
| Bayesian network (M4, no weather data) | 0.759 | 0.417 | 0.351 | 0.641 |

Every model beats both baselines on macro-F1 and on the Brier score (the majority class has high
accuracy only because 75% of flights leave on time). Gradient boosting has the best probabilities (Brier and log
loss) and ties our tree on macro-F1; our logistic regression is within 0.03 percentage points of
scikit-learn's. By permutation importance, the inbound aircraft's delay dominates (a drop of 0.20
in macro-F1 when shuffled), followed by the hour (0.03) and the airline (0.01): late aircraft
cause late departures.

![Calibration of each model on the test months.](../../experiments/results/ml/calibration.png){width=60%}

![Permutation importance for gradient boosting.](../../experiments/results/ml/importance.png){width=48%}
![Our tree's depth against train and validation log loss.](../../experiments/results/ml/tree_depth.png){width=48%}

# Testing and quality

* **809 tests** (pytest), including Hypothesis property tests of every core structure against a
  built-in oracle and invariant checks (heap order, AVL balance and order, hash-table size).
* **Independent validators**: every gate plan is re-checked against every hard constraint;
  every rebooking route is checked for valid connections and seats; the seat ledger is checked
  never to go negative.
* **Cross-checks between algorithms**: A* equals UCS in cost on hundreds of random networks;
  alpha-beta equals minimax in value; turning the transposition table on or off does not change
  the value; the Zobrist hash updated move by move equals the hash computed from scratch.
* **Course-specific checks**: CPT rows sum to 1 and malformed tables are rejected; inference
  matches a hand-worked example; rows of $P^k$ sum to 1 and converge to the stationary
  distribution; propagation stops exactly when slack absorbs the delay; every terminal passenger
  ends in exactly one absorbing state; Little's law holds within 5%.
* **ML checks**: numerical gradient check; accuracy within one point of scikit-learn; a known
  split reproduced by our tree; the leakage test.
* **Determinism**: the same seed gives a byte-identical run log.
* **CI** on Python 3.11 and 3.12 runs ruff (lint and format), mypy (strict for `aom/core`) and the
  whole suite on every push. The dashboard has offscreen smoke tests.

# Success criteria

Measured over five seeds on one laptop-class machine (2 cores):

| Criterion | Target | Measured |
|---|---|---|
| Initial gate plan, 200 flights | valid, under 2 s | 0.81 s (max 1.12 s), always valid |
| Gate repair after a delay | conflict-free, under 1 s | 1.5 ms (max 2 ms) |
| Rebooking a cancelled full flight | under 2 s for 300 seats | 0.04 s for about 330 passengers |
| Delay forecasts | under 50 ms per tick | 0.1 ms per tick on average |
| Slot game move | within its 1-second budget | 1.00 s with a 1 s budget |
| ML model, a whole day's flights | under 1 s | 0.02 s (batched) |
| ML model against the baseline | better macro-F1 and Brier | 0.572 against 0.286; 0.322 against 0.402 |
| Correctness | all tests pass, no hard constraint broken | 809 tests pass; validators clean |

A whole simulated day with all eight modules runs headless in about 16 seconds.

# Limitations and future work

* The generated day is synthetic. Routes, fleets and load factors are plausible but not real
  Karachi data, and the passenger counts are high for the gate count.
* The ML model is trained on US flights; the simulated airport and most airlines fall into
  "other". Joining hourly weather observations (a stretch goal) would also let the Bayesian network
  learn its weather rows from real data.
* Rebooking plans against the published timetable: a flight delayed after a passenger is booked
  onto it keeps its scheduled time in the network.
* The slot game ends at a 6-slot storm window and re-solving when the weather clears early is not
  modelled; the expectimax stretch goal would add that chance node.
* AC-3 adds no pruning on typical days (section 5.1); a wingspan rule between neighbouring gates
  would give it more to do.

# Team

| Member | Owns |
|---|---|
| Abdullah | Core library (lists, queues, trees, sorts, searches), M1, M5 engine and dashboard, integration, CI, ML pipeline, experiments harness, report |
| Rayyan | Stack, hash table, M2, M4, M8 models; CSP, delay and ML experiments |
| Rabeet | Heap, graph, M3, M6, M7; search, pruning and staffing experiments |

# References

1. S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., Pearson, 2021
   (search, CSPs, games, logic, Bayesian networks, Markov models).
2. T. Cormen, C. Leiserson, R. Rivest and C. Stein, *Introduction to Algorithms*, 4th ed., MIT Press,
   2022.
3. S. Lipschutz, *Data Structures*, Schaum's Outline Series, McGraw-Hill.
4. US Bureau of Transportation Statistics, *Reporting Carrier On-Time Performance (1987-present)*,
   TranStats, 2025 monthly files.
5. A. L. Zobrist, "A New Hashing Method with Application for Game Playing", University of Wisconsin
   technical report 88, 1970.
6. J. D. C. Little, "A Proof for the Queuing Formula L = λW", *Operations Research* 9(3), 1961.
7. S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, "Optimization by Simulated Annealing", *Science*
   220(4598), 1983.
8. S. Minton et al., "Minimizing conflicts: a heuristic repair method for constraint satisfaction
   and scheduling problems", *Artificial Intelligence* 58, 1992.
9. E. H. Mamdani and S. Assilian, "An experiment in linguistic synthesis with a fuzzy logic
   controller", *International Journal of Man-Machine Studies* 7(1), 1975.
10. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *JMLR* 12, 2011.
