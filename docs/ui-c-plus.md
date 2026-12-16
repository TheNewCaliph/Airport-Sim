# Dashboard C+ — isometric airfield, dark operations theme

Design and test spec for the dashboard upgrade. Every requirement below has a
test or a manual check in section 9.

## 1. Goal

Make the dashboard read like an airline operations control centre: a dark
theme across all six tabs, and an airfield drawn as a tilted isometric
diorama in which aircraft look three-dimensional and visibly land, taxi to
their gates, push back and take off.

It stays a `QPainter` drawing. No 3D engine, no web view, no new dependency,
no binary assets.

## 2. Non-goals

- No change to the engine, the modules, the snapshot or any event.
- No change to what any tab shows or does, only how it is painted.
- No fabricated data. Every element on screen is driven by the snapshot.
  (Wind and visibility pills from the design mock-up are out: the weather
  model carries only `clear`, `rain` or `storm`.)

## 3. Contract that must not change

`aom/ui/app.py` and the tests depend on these exactly:

| Item | Used by |
|---|---|
| `AirportView.flight_clicked: Signal(str)` | `MainWindow._flight_clicked` selects the row in Delays |
| `AirportView.set_gates(list[str])` | called once per loaded day |
| `AirportView.show_snapshot(Snapshot)` | called every simulated minute |
| `AirportView.stands`: gate id to a point, A before B before C before R left to right | `test_airport_view_places_every_gate` |
| `AirportView.selected: str \| None` | selection state |
| `airport_view.along(path, t)` | `test_along_walks_a_polyline` |
| `theme.colour`, `theme.clock`, `theme.apply` | every tab |
| Every theme constant name that exists today | every tab |

## 4. Features that must keep working

Toolbar: clock, Play/Pause (label flips), speed 1x/10x/60x, Inject storm,
Cancel flight (switches to Rebooking), Reset day, seed and summary label,
status bar.

Airfield: gates placed on load; redraw each minute; all eight phases
(approach, landing, taxi in, at gate, pushback, taxi out, holding, take-off);
click an aircraft to select it and jump to its row in Delays; weather tint.

Operations: gate chart with planned, delayed, moved-by-repair and clash
colours, the at-risk edge and the now line; drag a bar to another gate;
Undo; six KPIs; solver statistics; conflicts list; legend.

Delays: 24-hour weather strip (observed, then stacked forecast), click an
hour to set its weather; forecaster picker; ranked flight table; evidence
and posterior chart for the selected flight; accuracy text.

Rebooking: cancel, algorithm picker, compare. Inspector: AVL tree drawing,
hash-chain chart, KPIs. Terminal: three charts, re-optimise, lanes per hour.
Slots: slot board, game picker, Step, Back, Show all, Compare pruning.

## 5. Visual system

All colours live in `aom/ui/theme.py`. No hex code appears anywhere else in
`aom/ui/`; a test enforces it (section 9).

| Constant | Value | Use |
|---|---|---|
| `BACKGROUND` | `#090d12` | window |
| `PANEL` | `#111720` | raised panels, chart backgrounds |
| `STRIPE` | `#0d131b` | alternate rows |
| `LINE` | `#1e293b` | hairlines, grid |
| `INK` | `#e8edf2` | primary text |
| `MUTED` | `#8b97a5` | secondary text |
| `ON_FILL` | `#ffffff` | text drawn on a coloured bar |
| `ACCENT` | `#38bdf8` | focus, selection, planned |
| `GOOD` | `#22c55e` | on time, moved by repair |
| `WARN` | `#f59e0b` | delayed, at risk |
| `BAD` | `#ef4444` | cancelled, clash, now line |

Airfield and chart colours (`GRASS`, `TARMAC`, `RUNWAY`, `TERMINAL`,
`MARKING`, `WINDOW_LIT`, `NODE_FILL`, `LATE_ZONE`, `AIRLINE_A`, `AIRLINE_B`,
the chart series colours) are defined there too.

Contrast rule: text is never darker-on-dark or lighter-on-light. Two places
broke this under a naive palette swap and are fixed:

| Place | Problem | Fix |
|---|---|---|
| Inspector AVL nodes | pale fill under `INK` text, so labels vanish | dark `NODE_FILL`, `ACCENT` edge |
| Slots late zone | pale pink block glares | dark red `LATE_ZONE` |
| Operations rows | hard-coded near-white stripe | `STRIPE` |
| Operations legend | inline HTML with light-theme colours | built from theme constants |

## 6. The airfield

### 6.1 Projection

Positions stay in today's flat 1000 x 300 coordinate system, so `position()`,
`along()` and every phase path are unchanged. At paint time a `QTransform`
projects the flat plane: a tilt of 55 degrees about the x axis and a yaw of
-10 degrees, then a fit to the field's content (terminals at full height, the
apron and the runway), leaving a band above and below for the corner pills.
More tilt flattens the field, which suits the wide strip the view sits in. One function, `_project(x, y, z=0)`,
returns a widget point, with `z` lifting it vertically for altitude and
building height.

### 6.2 Layers, back to front

1. Ground (cached, see 6.6): grass, apron, taxiways, runway with threshold
   keys, `07R` and `25L` designators and centreline, green LED inset lights
   along every taxiway, the red stop bar at the holding point, stand pads.
2. Terminals as extruded blocks: shaded front wall with a band of lit
   windows, a side wall, a lighter roof carrying the terminal's name.
3. Jet bridges, from the terminal wall at bridge height down to the stand;
   lit in `ACCENT` when the stand is occupied.
4. Shadows of every aircraft.
5. Aircraft, sorted far to near so nearer ones overlap farther ones.
6. Callsign tags, then the selection ring and route.
7. Weather wash, then the corner HUD pills.

### 6.3 Aircraft

Drawn as a three-dimensional shape, not a flat icon:

- fuselage with a gradient across it, lit from the upper left;
- swept wings with a highlight on the leading edge;
- a vertical tail fin drawn rising off the fuselage, which is what makes it
  read as 3D;
- engine pods under the wings;
- the tail fin in the status colour: green on time, amber delayed or at
  risk. Cancelled flights have no phase in the snapshot, so they leave the
  field rather than turning red; the legend shows only the two states that
  can appear.

Heading is projected: the aircraft is turned to the angle its direction of
travel makes on screen, found by projecting a short step along the heading.
So a landing aircraft visibly travels along the tilted runway instead of
pointing the way it would on a flat map.

### 6.4 Altitude and shadows

Approach and take-off have an altitude: approach descends from 60 to 0
over its progress, take-off climbs from 0 to 60 as the square of its
progress. The aircraft is drawn lifted by its altitude; its shadow stays on
the ground at its ground position and softens as it climbs. On the ground
the shadow sits just below the aircraft. Approaching and landing aircraft
show a landing-light glow.

### 6.5 Labels, selection and route

Moving aircraft carry a dark-glass callsign tag on a leader line; parked
aircraft do not, to keep the apron readable. The selected aircraft gets a
ring, its tag in `ACCENT`, and a dotted preview of where it goes next,
sampled from its own phase path.

### 6.6 Hit-testing and performance

Each painted aircraft records its widget-pixel position. A click is matched
against those recorded points directly, so selection is right whatever the
projection, size or altitude. No inverse transform is needed.

The ground is the expensive part (about 200 LED glows), so it is painted
once into a cached `QPixmap`, rebuilt only when the widget size or the gate
list changes. Each frame then draws the cached ground, a few dozen aircraft
and the overlay, which keeps 60x speed smooth.

### 6.7 Weather and HUD

Weather is a gradient wash drawn per frame: warm and faint when clear, cool
blue in rain, a dark haze thickening toward the right edge in a storm.
Corner pills on dark glass: the field and runway in use; a status legend;
the selected flight with its phase and gate; the clock and weather. Hovering
an aircraft shows a tooltip with its route, phase, gate and delay.

## 7. Files touched

| File | Change |
|---|---|
| `aom/ui/theme.py` | dark palette, every colour constant, dark Qt palette roles, stylesheet for toolbar, tabs, headers, tables, scrollbars, inputs, menus |
| `aom/ui/airport_view.py` | the isometric airfield (sections 6.1 to 6.7); public API unchanged |
| `aom/ui/app.py` | the view gets more of the window; clicking an aircraft now fills Delays before looking for its row, and says in the status bar when a flight has no forecast |
| `aom/ui/tabs/operations.py` | stripe, bar edges and legend from the theme |
| `aom/ui/tabs/inspector.py` | readable dark tree nodes; chart colour from the theme |
| `aom/ui/tabs/slots.py` | late zone and airline colours from the theme |
| `aom/ui/tabs/terminal.py` | chart colours from the theme |
| `tests/ui/test_airport_view.py` | new tests, section 9 |
| `tests/ui/test_theme.py` | new tests, section 9 |

## 8. Commits

1. `UI feature: move every dashboard colour into the theme`
2. `UI feature: dark operations theme`
3. `UI feature: isometric airfield with shaded aircraft`
4. `UI feature: altitude, shadows and route preview on the airfield`
5. `UI test: cover the projection, selection and theme rules`

## 9. Test plan

Automated, in `tests/ui/`:

- No hex colour anywhere in `aom/ui/` outside `theme.py`.
- Every colour constant parses as a valid colour; text constants contrast
  with `PANEL` and `BACKGROUND`.
- Every stand projects inside the widget at several sizes.
- Gate order is still A before B before C before R.
- Clicking an aircraft at its recorded position emits `flight_clicked` with
  its id; clicking empty ground emits nothing.
- An airborne aircraft is drawn above its shadow; a parked one is not.
- A landing aircraft faces left on screen.
- The cached ground is reused between frames and rebuilt on resize.
- Every phase paints without error, including empty and selected states.
- The existing dashboard test still drives every tab.

Manual, in the running app at 60x with a storm injected:

- aircraft land, taxi in, park, push back, taxi out, hold and take off;
- clicking an aircraft selects it and jumps to its row in Delays;
- every tab is readable, with no white stripes or vanishing text;
- the window does not freeze and nothing crashes.
