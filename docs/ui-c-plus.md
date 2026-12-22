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

## 10. Realism pass

A second pass after review. Sections 6.1 to 6.7 still hold except where noted.

### 10.1 Motion

- Routes are polylines with rounded corners (`rounded()`, radius 12), so
  aircraft turn through curves. Each curve is ten short steps of about 9
  degrees, never a corner.
- Every phase ends exactly where the next begins, with the same heading,
  from every stand (tested).
- Pushback goes tail first and swings the tail west, so the nose ends up
  facing east along the taxiway towards the holding point. Previously the
  aircraft flipped 180 degrees when taxi-out began.
- Landing brakes to the exit (`1 - (1 - p)^2`). Take-off lines up, rolls and
  accelerates (`p^2`), and only rotates and climbs after half its time
  (`ROTATE_AT`).
- Between two consecutive minutes, each aircraft glides from its old place
  to its new one over the time the minute took to arrive (capped at 1.1 s).
  The view repaints at about 30 fps while aircraft move, and at 12 fps when
  only lights blink. Across a phase change, the old phase finishes first. A
  take-off that ends during a minute keeps climbing away instead of
  vanishing. Minutes that do not follow on (a reset, a refresh) jump.
- The engine reports every leg waiting for its stand as `at_gate`, so up to
  six aircraft were drawn on one stand. Now each stand shows one: the
  departure boarding within the hour, else the last arrival, else the next
  departure. A stand is left clear while an aircraft pushes back from it or
  pulls in.

### 10.2 The field

- ICAO-style runway: shoulders, blast-pad chevrons, threshold stripes,
  designators that read from the approach, aiming-point and touchdown-zone
  bars, centreline and tyre marks.
- Yellow taxiway centrelines with lead-in lines to every stand, a stop line
  for the nose, an equipment restraint box and the stand number.
  Hold-short bars, a red mandatory sign at the holding point and a location
  sign at the exit.
- Concrete apron with slab joints, asphalt taxiways, mown grass to the
  horizon, trees, a sky.
- Terminals at a realistic height, with glass fronts on two floors,
  mullions, skylights and rooftop plant. A control tower stands between A
  and B.
- Jet bridges run out to the front door of a parked aircraft and are
  drawn back at an empty stand.
- Ground vehicles: a tractor and baggage carts plus a fuel or catering
  truck at each parked aircraft, a tug during pushback, and service traffic
  on the airside road.

### 10.3 Light

- Time of day follows the simulated clock (`daylight()`): dawn from 05:30
  to 07:00, dusk from 18:00 to 19:30, with warm light in between
  (`golden()`). The ground is painted in daylight colours. At night a dark
  overlay falls deep on the ground and lightly on what stands on it, so
  aircraft stay visible under the floodlights.
- A cached lights layer comes up at night: runway edge, threshold and end
  lights, approach lights, PAPI, green taxiway centre lights, blue edge
  lights, stop bars, apron floodlight pools, lit windows (some dark) and the
  tower cab.
- Live lights: red and green navigation lights; a red beacon whenever
  engines run; wingtip strobes on the runway; landing and taxi light cones;
  sequenced approach flashers; and the airport beacon alternating white and
  green. They blink on real time, so they look the same at any speed.
- Shadows fall west in the morning and east in the evening, and fade at
  night.
- Rain falls; storms rain harder and flash lightning.

### 10.4 Performance

Three caches: the ground and the lights layer are rebuilt only on resize or
new gates; the stands (parked aircraft, their vehicles, bridges and shadows)
once per snapshot. A frame then draws only the moving aircraft and the live
lights: 6 to 13 ms at 1600 x 520 offscreen (8 ms in the live dashboard),
against about 25 ms without the stand cache.

### 10.5 Review fixes elsewhere

| File | Fix |
|---|---|
| `aom/ui/app.py` | at the end of the day the engine stops itself; the button now says Play again instead of staying on Pause; the toolbar spacer uses `QSizePolicy.Policy` directly |
| `aom/ui/tabs/delays.py` | the last pixel of the weather strip asked about hour 24; `hour_at()` keeps it in 0..23 |
| `aom/ui/tabs/operations.py` | dragging a bar below the last gate outlined a row that does not exist |

### 10.6 Tests added

`tests/ui/test_airport_view.py`:

- phases join up, with the same position and heading, for every gate;
- turns are gradual (no bend over 12 degrees);
- `rounded()` keeps the ends and drops repeated points;
- pushback ends nose-east on the taxiway;
- take-off accelerates and climbs only after rotation;
- landing brakes;
- gliding between minutes;
- across a phase change the old phase finishes first;
- a finished take-off climbs away;
- non-consecutive minutes jump;
- the animation timer runs only while the view is shown;
- one aircraft per stand, which one, and a clear stand during pushback;
- `daylight()` and `golden()`;
- the sun's direction;
- blink rhythms;
- every hour paints in every weather;
- time of day reuses the ground, and the stands cache is reused within a
  minute and rebuilt for the next.

`tests/ui/test_review_fixes.py` covers the three fixes in 10.5.

## 11. Camera and solid aircraft

A third pass. Sections 6 and 10 still hold except where noted.

### 11.1 The camera

The fit (6.1) is now the camera-free view. Zoom and pan are a second
transform applied after it, so zooming never re-fits and the field cannot
drift.

- **Zoom** with the wheel, the `+`/`–` buttons or the `+`/`-` keys, between
  1x (the whole field) and 6x. The wheel zooms about the pointer: whatever
  is under it stays under it.
- **Pan** by dragging the field, or with the arrow keys. A press that moves
  less than 4 px is still a click, so selecting an aircraft works as before.
- **Follow** with the FOLLOW button or `F`: the camera eases onto the
  selected aircraft and tracks it from its stand to the air. Turning it on
  pulls in to at least 2.8x. Touching the camera by hand turns it off, and
  it lets go by itself when the aircraft leaves the field.
- **RESET**, `R`, or a double-click returns the whole field.
- The middle of the view is held over the airport, which here means the
  field plus the approach and the climb-out, so the view can be pushed
  around freely but never off into empty grass. At rest the offset is zero,
  which is exactly the fit.

### 11.2 Keeping it smooth

Repainting the ground is the expensive part of a frame, so the cached
layers are not rebuilt while the camera moves. They are painted
``CACHE_EDGE`` (110 px) wider than the widget on every side and, between
rebuilds, drawn through the transform that takes them from the camera they
were built at to the camera now. They are repainted sharp every 180 ms, or
at once if the camera has run further than that spare edge. Hit-testing
follows the same transform, so an aircraft is always clickable where it is
drawn, mid-gesture included.

Measured offscreen on two cores, with 52 aircraft on the field:

| Size | Still | Panning |
|---|---|---|
| 1300 x 300 | 6 ms | 8-11 ms |
| 1600 x 520 | 7-8 ms | 11-13 ms |
| 2560 x 700 | 8-10 ms | 12-21 ms |

### 11.3 Aircraft as solid bodies

Each part of an aircraft is now given in its own frame as (x, y, z) and
rotated about its own axes before projection (``_solid``), so pitch and
roll are real rotations rather than a trick of the drawing.

- **Pitch** (``attitude``): an approach holds a 2 degree deck angle and
  flares to 9 degrees over its last fifth; the nose comes down over the
  first sixth of the landing roll; a take-off is level until ``ROTATE_AT``,
  then rotates to an 11 degree climb.
- **Roll** (``bank``): taken from how fast the route is turning, up to 27
  degrees, and only in the air. The approach now flies a base leg and a
  banked turn onto final rather than a straight line, which is what makes
  it read as flight. Wings are level by short final.
- **Landing gear**: three legs with wheels hold the belly 1.5 units off the
  ground, and fold away over the first part of the climb.
- **Livery**: engine cowls, winglets and a band on the rear fuselage in the
  airline's colour (`theme.AIRLINES`). The fin keeps the flight's status
  colour, so an airline's paint never hides whether it is running late.
- **Tyre smoke** puffs from the main gear for the moment of touchdown, and
  **jet blast** streams behind the engines during the take-off roll.
- The silhouette was redrawn with less wing sweep, a smaller tailplane and
  winglets, so it reads as an airliner rather than a fighter.

### 11.4 Tests added

`tests/ui/test_airport_camera.py`, 31 tests:

- the deck angle, the flare, the nose coming down, rotation and the gear
  folding away, and that an aircraft on its wheels is level;
- only an aircraft in the air banks, the turn onto final does bank, it
  never exceeds the limit, and the wings are level by short final;
- a banked aircraft really is drawn with one wingtip higher, and a flaring
  one with its nose above its tail;
- airline colours, including the neutral one for an airline with no colour;
- the view starts fitted and resets to it; zoom holds what is under the
  pointer at several points; zoom stops at its limits; the view cannot be
  pushed off the airport however far it is dragged;
- the wheel zooms, dragging pans, a click still selects and a drag does
  not, and the keyboard drives all of it;
- the HUD buttons work and pressing one does not select an aircraft;
- follow centres the aircraft, pulls in, lets go when it leaves, and stops
  when the camera is touched by hand;
- a moving camera does not repaint the ground every frame, a camera that
  jumps repaints at once, aircraft stay clickable where they are drawn
  while the camera moves, and no corner of the widget is ever left
  unpainted at any zoom.

The live driver that exercises the real dashboard grew from 45 to 60
checks, covering the wheel, dragging, the frame-time budget while panning,
the rebuild count, follow, the HUD buttons and the keyboard.

## 12. The audit pass

A full audit of the running dashboard on a Windows laptop (i5-1135G7, 1920x1080
at 125% scaling, so a 1536x864 canvas) produced 24 findings and 10
opportunities. This section records what was changed for each.

### 12.1 Nothing fitted, so nothing could be read

Four findings (the "Today" KPI numbers sliced in half, the gate solver's last
line hidden behind the Undo button, the Operations legend cut off, the
Inspector's rotations caption painted over by the bottom row of tree nodes)
were one defect: a column or a panel shorter than the height its contents
need, where Qt squeezes children past their minimum and draws them on top of
one another.

- The Operations side column, and the Terminal and Inspector tab bodies, now
  sit in scroll areas (`widgets.scrolled`). A short window scrolls; it never
  slices.
- `Kpi` refuses to go below the height of its number plus its caption.
- The solver label reserves its three lines.
- The AVL tree keeps a band at its foot for the rotations caption and draws it
  itself, so no row of nodes can ever be laid over it.
- The splitter cannot be dragged shut either way (`setChildrenCollapsible`),
  which used to leave the handle on the window edge with the whole dashboard
  gone and no way back.

### 12.2 Charts that showed shape but no magnitude

Not one chart had a labelled axis, three had bars that touched, and two were
clipped at their ceiling. `BarChart` was rebuilt once and every chart in the
app inherited it: an axis with its scale, gridlines behind the bars, a gap
between them, the value printed on a bar when there are few enough, a
`nice_ceiling` top so equal values no longer fill the panel, a unit caption
down the side and a one-line key underneath.

The security lane chart's business lane was labelled `J`, a stray literal; it
is `BIZ`. The staffing chart's current hour was drawn in the alert red, which
read as a warning on a dark panel; it is the accent colour and the key says so.
The weather strip grew a clear/rain/storm key.

### 12.3 Logic

- **An undo counted as another manual move.** `_manual` incremented
  `manual_moves` on the undo path as well as the move path, so one drag and
  one undo read "Manual moves 2". Undos are counted separately now and the
  panel shows both. This is M2's counter, in `aom/modules/gates/module.py`.
- **A slot window with nothing to play for looked broken.** M7 only searches
  when two airlines contend for a slot that is actually free; otherwise the
  record carries no moves. The tab showed an empty table and dead Step and
  Show all buttons with no explanation. It now opens on the most recent window
  that was played, marks the others `(no contest)` in the picker, and says in
  the panel why that window produced no game.
- **A cell with no value** rendered as a blank, which reads as missing data.
  It is an em dash.
- **A table's last column** is stretched, so its centred header floated away
  from the cells beneath it. Headers are aligned like their cells.
- **The AVL tree assumed every level is twice the one above it** and would
  raise inside a paint event on a ragged level, taking the tab down. Guarded.

### 12.4 Freezes, and things that looked like freezes

- Comparing all five rebooking searches takes seconds (25 passengers x 6
  algorithms). It runs on the engine thread, so the clock simply stopped and
  the dashboard looked dead. Slow module calls now pause the clock, say what
  they are doing in the status bar, and start it again when the answer
  arrives. The same goes for re-annealing the staffing plan and the slots
  pruning comparison.
- The end of the day was announced in the status bar, which the next message
  overwrites; a few clicks later nothing on screen said the clock had stopped.
  It now also goes to a permanent label, Play is disabled, and the clock shows
  `+1d` once the day has run past midnight rather than silently wrapping to
  01:13.
- A modal dialog that opens behind an inactive window is indistinguishable
  from a frozen app. The window is raised before each dialog.
- A large black rectangle for the first seconds after launch: the splitter and
  the tab panes now carry a background, so nothing is unpainted while the day
  is being built.
- Resetting the day left the airfield's selection ring on a flight from the
  previous day, disagreeing with the Delays panel. Reset clears it.

### 12.5 The airfield

- **Callsign tags** overlapped each other, sat on top of the aircraft they
  named, and were sliced at the edges of the strip. They are now placed: each
  goes beside its aircraft in the first of five offsets that is free, is kept
  inside the view, and is dropped when nothing fits. Parked aircraft are not
  tagged at all, because their stand is painted on the ground. Selected,
  hovered and runway traffic are placed first.
- **Zoom** stopped at 6x, where an airliner is about 55 px long. It goes to
  14x.
- **The lights layer** was still 30% visible in full daylight, so the runway
  edge lights glowed at noon. It is 6%.
- **Tyre smoke** was keyed to the first tenth of the landing roll, a few
  hundredths of a second at 60x — the auditor never saw it and reported it as
  missing. It now hangs over the first third of the roll.
- **The anti-collision beacon** was a glow larger than the fin, sitting right
  behind it, so an amber fin and a red beacon smeared into one orange patch.
  It is a point light ahead of the wing.
- **No livery colour is green or amber any more** (PK, FZ and G9 moved), so
  the only green and amber on an aircraft are the fin's on-time and late.
- The selection chip said `AT GATE   GATE A4`.

### 12.6 Room for the airfield

The default split gave the airfield 212 px of an 864 px window, about a
quarter, because the tab area demanded the rest. With the panels no longer
able to squeeze, the airfield gets 368 px, and `Full airfield` (F11) hands it
the whole window and gives it back.

### 12.7 What was not changed

- The slot games are small (21 nodes for plain minimax). Making them bigger
  means a harsher storm capacity or a deeper search, which is M7's and the
  engine's call, not the dashboard's.
- The day ends when the last scheduled event is consumed rather than at 24:00.
  That is the engine's stop condition. The dashboard now labels the overrun
  instead of hiding it.
- Three silhouettes for narrow-body, wide-body and regional aircraft, scene
  context (roads, car parks, perimeter) and a flight-information strip were
  all proposed and are worth doing; they are new work rather than fixes.

### 12.8 Tests

`tests/ui/test_audit_fixes.py` covers every finding above that can be pinned
down in code: the splitter, the column that must not squeeze, the KPI tile's
minimum, the undo counter, the axis ceiling, the `BIZ` label, a slot window
with no game, the caption band, the ragged-level guard, header alignment, the
em dash, label placement (no overlap, inside the view, never over its
aircraft), the zoom cap, the smoke window, daylight lights, `+1d`, and that no
livery colour can be mistaken for a status colour.

Totals after this pass: 956 tests, 139 of them UI. The live driver that
exercises the real dashboard went from 60 to 69 checks.

## 13. Traffic that keeps its distance

### 13.1 Why aircraft used to overlap

The engine times each flight on its own. Two flights that land in the same
minute have the same phase and the same progress, and the airfield drew exactly
that: one aircraft on top of the other. Departures and arrivals also shared a
single taxiway, so they drove through each other head-on. Over one simulated
day (seed 7, 200 flights) aircraft came closer than a wing span in 276 snapshots
of a pair, and in 599 when a storm at 08:00 bunched the departures.

### 13.2 The ground controller

`aom/ui/traffic.py` gives every flight a *movement*, its whole path as a
timeline, before it starts to move. The movement is compared with every one
already cleared, on three discs along each fuselage at ten checks a simulated
minute. If they would come too close it is put back a little and tried again. An
arrival waits farther out on the approach; a departure waits on its stand, and
the selection chip then says `WAITING FOR A GAP`.

- Only the picture changes. The engine's times, delays and statistics are not
  touched, and a flight with nothing in its way is not delayed.
- The usual wait is zero. The longest 5% of waits are over 2.6 minutes on an
  ordinary day and 8.5 minutes on the storm day (20.5 at worst).
- Everybody taxis at one speed, so nobody is caught up from behind.

### 13.3 The airfield it needs

Arrivals use taxiway B and departures taxiway A, with an apron lane behind the
stands for pushbacks. Aircraft now hold behind the hold-short bars; before,
their noses stuck out over the runway edge. Take-offs fly off the edge of the
picture instead of vanishing half-way along the field.

### 13.4 Solid aircraft

`aom/ui/airliner.py` replaces the flat outline with a small lit mesh: a round
fuselage with windows and a cockpit, wings with thickness and dihedral, engine
barrels, and a tail in the airline's colour. Far-off aircraft are drawn once as
a small picture and reused, so a frame costs about what it did before.

Because the fin now carries the livery, on-time and delayed moved to a dot on
the callsign tag, or behind the tail of an aircraft without one.

Grass, concrete and asphalt have a fine grain, slabs weather unevenly, tyre
marks are streaks, and tyre smoke is a soft cloud left behind on the runway.

### 13.5 Tests

`tests/ui/test_traffic.py` compares the exact outlines of every aircraft drawn:
arrivals in the same minute, neighbouring pushbacks, head-on traffic, a stand
still occupied, and three random rush hours. Six of them fail if the
controller's check is switched off.

## 14. Night, depth and motion

Built on section 13. Nothing in the engine, the modules or the snapshot changed.

### 14.1 Light instead of a filter

Night used to be the day picture behind a dark overlay. Now `aom/ui/scenery.py`
keeps three pictures of the ground: its daylight colours, a light map (how much
light falls on each spot after dark) and the lamps. The clock only decides how
they are combined:

    picture = ground x (sky + light map) + lamps

So under a floodlight the concrete and its paint come up almost as by day, while
the grass beside the runway stays in blue moonlight. Dusk is warm from the west
with violet shadows. On wet ground every lamp gets a streak towards the camera.

Whatever moves is lit where it is: aircraft, vehicles and jet bridges get
brighter as they come under the floodlights.

### 14.2 A world to stand in

A town with lit windows, an avenue and a boulevard with moving traffic, car
parks, hangars, a fuel farm, floodlight masts, an industrial area and trees. The
terminals have glass halls and curved roofs. It is the same town every time.

`aom/ui/plan.py` holds where everything on the field stands, so the painter of
what moves and the painter of what does not share one set of numbers.

### 14.3 Motion

- Zooming, returning and following glide; `settle()` finishes a move at once.
- Jet bridges run out after an arrival and draw back before a pushback.
- Flaps on approach and take-off, spoilers after touchdown, a marshaller at the
  stand, wing walkers at a pushback, a turning tower beacon, splashes, forked
  lightning, drifting cloud shadows by day.
- A line of plain words along the top says what is happening ("PK334 from Dubai
  is landing, 12 min late"). It stays up at least 2.5 seconds.

### 14.4 Keeping it smooth

Painting a whole field takes 100 to 200 ms. It is cut into short steps, a few per
frame, while the old picture slides and stretches with the camera, and a zoom
paints ahead for the place where it will end. Slowest frame while zooming or
dragging, 1536 x 430, same machine:

| | before | after |
|---|---|---|
| zooming, 1 frame in 20 is slower than | 98 to 126 ms | 27 to 36 ms |
| zooming, worst | 123 to 186 ms | 31 to 54 ms |
| dragging, worst | 115 to 134 ms | 30 to 37 ms |

An ordinary frame costs about what it did (5 to 9 ms). The timer runs at 60
frames a second where frames are cheap enough and at 30 where they are not.

### 14.5 Tests

`tests/ui/test_scenery.py`: no hole in the world at any zoom, size or corner;
night dark away from the lamps and bright under them; a field painted in steps
equal to one painted at once; zooms that start at once, never go back and end
where they were sent; jet bridges clear of a departing aircraft; every weather at
every time of day at three zooms.
