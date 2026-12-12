# Airport Operations Manager (AOM)

Joint project for Data Structures and Algorithms and Artificial Intelligence.
AOM simulates one operating day at a mid-sized airport and makes its decisions
automatically: gate assignment (CSP), passenger rebooking (search), delay
prediction (Bayesian network and machine learning), terminal queues (local
search) and runway slot bargaining (minimax with alpha-beta pruning).

**Team:** Abdullah (coordinator), Rayyan, Rabeet

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,ml,ui]"      # dev tools, the ML libraries and the dashboard
```

## Running

```bash
python -m aom.ui                                  # the dashboard (seed 7, 200 flights)
python -m aom.experiments.run --seed 7 --no-ui    # one day headless
python -m aom.experiments.run --delay PK301@14:00+40 --cancel PK305@09:00 --log runs/day.jsonl
```

## Machine-learning model (M8)

```bash
python scripts/download_bts.py      # 12 monthly BTS files into data/raw/bts/ (about 340 MB)
python -m aom.ml.train              # builds data/processed/, trains, writes models/ (about 7 min)
```

Once `models/delay_model.joblib` exists, the Delays tab can switch its forecaster
from the Bayesian network to the trained model.

## Experiments and report

```bash
python -m aom.experiments.dsa       # BST vs AVL, sorting, hashing
python -m aom.experiments.ai        # CSP, search, heuristic, pruning, repair, staffing, delays
python -m aom.experiments.targets   # the performance targets of Scope 10.3
```

Figures and summaries land in `experiments/results/`. The report is
`docs/report/report.md` (PDF: `docs/report/AOM-report.pdf`).

## Checks (CI runs exactly these on every push and pull request)

```bash
ruff check .
ruff format --check .
mypy
pytest --cov=aom/core
```

## Layout

| Folder | Contents |
| --- | --- |
| `aom/core/` | Hand-built data structures. No `dict`, `set`, `heapq`, `bisect`, `collections` or `sorted()` here; a test enforces it |
| `aom/model/` | Entities, airport state, seeded day generator |
| `aom/engine/` | Event types, bus and simulation loop (M5) |
| `aom/modules/` | One package per decision module: `schedule` (M1), `gates` (M2), `rebooking` (M3), `delays` (M4), `terminal` (M6), `slots` (M7) |
| `aom/ml/` | M8 data pipeline and models |
| `aom/ui/` | PySide6 dashboard |
| `aom/experiments/` | Headless runner, experiments harness, DSA and AI experiments, performance targets |
| `experiments/results/` | Experiment figures and summaries (raw CSVs are git-ignored) |
| `docs/` | The report |
| `tests/` | Unit, property-based and integration tests |

## Contributing

Branches are named `<category>feature/<topic>` (for example `m3feature/informed`) or
`developmentfix/<topic>`; commits read `Category feature: description`. Open a
pull request into `main`; CI (Python 3.11 and 3.12) must be green, and merges use
merge commits (no squash, no force-push). Every public function carries a
docstring with its time complexity.
