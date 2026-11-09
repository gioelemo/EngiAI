(parametric-cad)=
# Parametric CAD

The CAD agent designs mechanical parts from a description, such as "an 80 mm
L-bracket with two M6 holes in each leg and 3 mm fillets". It makes each part
with real, named dimensions that you and the agent can both change. Every part
appears under the answer that made it, as a **part card**: a 3D preview, its
size and mass, its dimensions, and STEP and STL downloads.

The agent never writes code. It describes a part as a *spec*, a JSON list of
named parameters and features, which EngiAI's own builder turns into a solid
with [build123d](https://build123d.readthedocs.io) and OpenCascade. That makes
every dimension editable and every part reproducible from what is stored.

## Setup

The agent needs the `cad` extra (build123d and OpenCascade). `make install` and
the Docker image both include it. It is offered in the chat only:

- **benchmark runs never see it.** `EVAL_MODE`, which the evaluation harness
  sets, turns it off, and its prompts and routing schema then match the ones
  the benchmarks were run with.
- **`SKIP_CAD_TOOLS=true`** turns it off in the chat too, along with the STEP
  export and stiffness check of optimized designs.

## Designing a part

Describe the part and its dimensions. The agent picks sensible values for
anything you leave out and says which, because you can change them afterwards.
Some requests it handles:

- "A 120 × 80 mm mounting plate, 10 mm thick, with four counterbored M6 holes
  12 mm in from the corners and 6 mm corner radii."
- "A round flange, 70 mm across and 8 mm thick, with a 25 mm bore and four M5
  holes on a 50 mm circle."
- "A 60 × 40 × 20 mm block with a 30 × 20 mm pocket, 10 mm deep, with 3 mm
  radii in its corners."
- "A hexagonal standoff for M4 screws, 7 mm across flats and 30 mm long."

What a part can be made of:

| | |
|---|---|
| Templates | plate, mounting plate, L-bracket, T-bracket, flange, hex standoff |
| Bodies | boxes, cylinders, extrusions of a profile, placed on a face or a plane |
| Profiles | rectangles (with rounded corners), circles, slots, polygons, regular polygons |
| Cuts | pockets and through cut-outs of any profile |
| Holes | M2 to M12, clearance (close, normal, loose) or tap drill, blind or through, plain, counterbored or countersunk |
| Patterns | grids and circles of holes, cuts or bosses |
| Edges | fillets and chamfers on edges along an axis, around a face, of one feature, or where two bodies meet |
| Materials | PLA, PETG, ABS, PA12, aluminium 6061, steel, stainless 304, Ti-6Al-4V (for the mass) |

When something cannot be built, the builder says why, and the agent fixes it.
For example, a hole that runs off the edge of its face, a counterbore deeper
than the plate, or a fillet too large for its edges, which comes with the
largest radius that does fit.

## Adding features to an optimized design

A 2D design from a topology optimization, beams2d or thermoelastic2d, can
become a part, with holes, pads and bosses added to it. For example, after
optimizing a beam: "Make it a 300 mm part, 8 mm thick, with M6 mounting holes
at the supports."

- **The outline is the design's**, the same one its STL export prints. Its
  length and thickness are dimensions on the part card like any other, and so
  is the density threshold of a thermoelastic2d design. A beams2d design is
  rounded to solid and void before it is traced, so it has no threshold to
  change.
- **Features follow the design.** The agent places them as fractions of the
  length, so they move with the design when you change its length.
- **It knows where the design is held and loaded.** A beams2d beam rests on
  its bottom corners, and a thermoelastic2d design on the supports it was
  optimized with, which also give its loads and heat sinks. Near each, the
  agent finds the nearest spot where the hole you asked for fits, with a wall
  around it at least as thick as the hole's radius.
- **Thin supports get a pad.** An optimized design is often too thin for a
  screw where it is held. The agent then says so and adds a pad, a disc of
  material at the support, with the hole through it.
- **A hole that does not fit is refused with the nearest spot where it does**,
  whether the agent or you placed it.

The load positions, and all of a thermoelastic2d design's anchors, come from
the conditions saved beside a design when it is optimized in the chat. A design
from a benchmark run has none, nor does a thermoelastic2d design optimized
before v2.21.0: say where their holes go.

## The part card

The latest answer that shows a part has its **live** card, which is where you
change it:

- **Dimensions**: a number for each free dimension, within its limits. Derived
  dimensions are shown with their formula. **Apply** builds the change and
  saves it as your version. If it cannot be built, the card says why and keeps
  what you typed.
- **Undo** goes back to the version before the last change, whoever made it.
- **History** lists every version, with what changed and who changed it, and
  **Restore** brings back any of them.
- **STEP** and **STL** download the version shown. STEP opens in SolidWorks,
  Fusion, Onshape or FreeCAD; STL goes to a slicer.

Nothing is ever deleted: an undo or a restore adds a version. Older answers keep
a snapshot of the version they made, marked "now at v4" once the part has moved
on.

You and the agent can both change a part. The agent always starts from the
version as it is now. If you changed the part since it last looked, it is told
what you changed before your next message, and an edit it worked out on an older
version is refused rather than applied over yours.

## Ask me first

Settings → **CAD Agent** decides how the agent's changes land:

- **Apply, with undo** (the default): the change is made at once, and the card
  says what the agent changed next to an Undo.
- **Ask me first**: the agent's change waits in the card. The card shows what
  would change, how big and heavy the part would be, and a preview. Nothing
  changes until you **Accept**; **Reject** leaves the part as it was. If you
  edit the part yourself meanwhile, the proposal is set aside.

Creating a new part never waits for approval.

## What it cannot do

- **Threads are not modelled.** A tapped hole is its tap drill, and the agent
  says so.
- No sweeps, lofts, text, assemblies, or holes on curved faces.
- It makes parts from 2D optimized designs only. A beams3d, thermoelastic3d or
  photonics2d design cannot become a part; use the engineering agent's STL and
  STEP exports for those.

## The CAD log, for studies

Every change to a part is logged: who made it (you, the agent, or the system),
which model, the edit mode in force, the browser session and the answer it
belongs to, what changed, and how long it took. Failed builds, proposals and
exports are logged too. To export the log:

- **One conversation**: open its menu in the sidebar, choose **Export**, then
  **CAD log**.
- **Every conversation**, or one by id:

  ```bash
  python scripts/export_cad_log.py --all --out cad_log.csv
  python scripts/export_cad_log.py --conversation <id> --out -
  ```

The script reads the app's database (`DATABASE_URL`) and prints which one it
reached. The CSV has one row per event, oldest first, always with these columns:

| Column | Meaning |
|---|---|
| `event_id`, `timestamp_utc` | Order, and time in UTC to the millisecond |
| `conversation`, `part` | Where it happened |
| `kind` | `create`, `edit`, `undo`, `restore`, `propose`, `accept`, `reject`, `supersede`, `stale`, `build_failed` or `export` |
| `actor` | `user`, `agent` or `system` |
| `version`, `base_version` | The version it made, and the one it started from |
| `proposal_id` | For proposals and what became of them |
| `mode`, `model` | The edit mode in force, and the model behind an agent's change |
| `message_id`, `client_session` | The answer it belongs to, and the browser session |
| `summary`, `diff` | One sentence on the change, and what changed (`width: 80 → 90`) |
| `changes_json` | The edit operations as given, or what a failed build tried |
| `spec_hash`, `elapsed_ms`, `error` | The resulting spec, the time taken, and why a build failed |

A cell that a spreadsheet would read as a formula, because it starts with `=`,
`+`, `-` or `@`, gets a leading apostrophe.

## How it works

For developers. The pieces live in `src/cad/`:

- **The spec** (`spec.py`, `expressions.py`, `templates.py`, `changes.py`):
  parameters, features and edit operations, all checked before anything is
  built. Expressions are evaluated by a small arithmetic evaluator, never
  `eval`.
- **The builder** (`builder.py`, `selectors.py`): turns a spec into one valid
  solid, feature by feature, and names the feature that cannot be built.
- **The store** (`store.py`): parts, versions, proposals and the event log, in
  the chat's database. Each change names the version it was based on, so
  neither you nor the agent can overwrite the other.
- **Files** (`files.py`): STL and STEP are a cache in `outputs/cad/<part id>/`,
  rebuilt from the stored spec when missing.
- **Optimized designs** (`designs.py`, `anchors.py`): a design is copied into
  the chat's database and its outline becomes the part's body. Its supports
  and load, and the room around each of its pixels, tell where a hole fits.

The agent's tools (`src/tools/cad_tools.py`) and the part card
(`src/ui/cad_card.py`) both change parts through `service.py`. CLAUDE.md lists
the details that tests rely on.
