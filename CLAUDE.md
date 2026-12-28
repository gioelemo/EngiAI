# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EngiAI is an AI-powered multi-agent system for mechanical engineering design, featuring topology optimization, ML-based design generation, HPC job management, and 3D printing integration. Built with LangChain/LangGraph.

## Development Commands

```bash
# Install dependencies at the versions uv.lock pins (see Dependencies below)
make install                # dev + test + cad extras, into the `python` on PATH
make install PYTHON=<path>  # into another interpreter
uv lock                     # after editing a dependency in pyproject.toml
uv lock --upgrade-package numpy   # move one package to the newest its range allows

# Run tests
pytest                              # All tests
pytest -m "not slow"               # Fast tests only
pytest tests/test_agents/          # Specific directory
pytest --cov=src --cov-report=html # With coverage

# Linting and formatting
make lint                 # ruff check + ruff format --check + mypy
make format               # ruff format + ruff check --fix
ruff check --fix .        # Auto-fix lint issues

# Run the application
make run-ui               # Start Streamlit UI (localhost:8501)
make docker-up            # Start all Docker services
make docker-rebuild       # Rebuild and restart Docker services

# Documentation
make docs                 # Build docs (auto-generates API docs)
make docs-watch           # Live preview with auto-rebuild
```

mypy runs in `linux-test`, after the project's dependencies are installed, so
CI checks what `make lint` checks: the same packages, at the mypy pinned in the
`dev` extra. That is why `warn_unused_ignores` is on, and a `# type: ignore`
that no longer silences anything fails both. Run `make install` after a mypy
bump, or `make lint` runs the old one. Until #593 mypy had its own job with
five packages installed, so ignores needed there were unused locally and every
new import needed an `ignore_missing_imports` entry; `altair` broke CI that way
in #521. Now only packages without type information go in that list, and mypy
names them the same way locally and in CI. `tests/test_scripts/test_mypy_ci.py`
keeps mypy out of any other job.

A `# type: ignore` silences pyright as well, so check both before deleting one,
and suppress an error only pyright reports with `# pyright: ignore[<rule>]`,
which mypy does not read. pyright runs twice: in pre-commit with no
dependencies installed, where third-party types are Unknown and pass unchecked,
and in `linux-test` with them, which alone catches errors like an optional
`st.text_input` result. Its version is pinned in both places, and
`tests/test_scripts/test_pyright_pin.py` keeps the two equal.

`linux-test` also enforces a coverage floor: `fail_under` in
`[tool.coverage.report]`, which is the fast suite's coverage as CI measures it
(no `.env`, placeholder keys). New code without tests can push a PR below it.
Raise the floor when coverage rises; never lower it to get a PR through.

## Releases

Releases are automatic. On every push to `main` that passes `linux-test`, the
`release` job in `.github/workflows/test.yml` runs python-semantic-release
(configured under `[tool.semantic_release]` in `pyproject.toml`). It reads the
conventional commits since the last `v*` tag and picks the bump: `feat` →
minor, `fix`/`perf` → patch, `!` or `BREAKING CHANGE` → major, anything else →
no release. Then it bumps the version in `pyproject.toml`, `src/__init__.py`
and `docs/source/conf.py`, updates `engiai`'s own entry in `uv.lock`, prepends
`CHANGELOG.md`, tags, and publishes a GitHub Release. The lock update is its
`build_command`, which installs CI's uv inside the action's container first:
`uv.lock` records the project's version, so a release without it breaks every
later `--locked` install, as v2.21.5 did. The release commit is authored as
whoever merged, because
Vercel blocks deployments of commits whose author is not a team member.

So **commit types now decide version numbers**. Every commit in a merged PR
counts, not just the PR title: one `feat!` anywhere in the branch makes the
merge a major release. Never edit the two version strings by hand. The
milestone tags (`IDETC-*`, `JMD-*`) are not `v*` and are ignored. To preview
the next version, run `semantic-release --noop version --print` on `main` with
`python-semantic-release==10.7.0` installed; it is not a project dependency.

## Dependencies

`pyproject.toml` gives each dependency's allowed range; `uv.lock` pins the
exact versions, for CPython 3.13 on macOS and Linux (`[tool.uv] environments`).
Everything installs from the lock: CI through
`.github/actions/install-locked`, the chatbot image in its `Dockerfile`, and
`make install` locally. Before the lock each of them resolved the ranges on its
own, and a local environment drifted: the day the lock came in, the Mac's
differed from it in 181 packages.

- **A dependency change is two files.** Edit the range, run `uv lock`, commit
  both. CI installs with `--locked` and fails a pull request whose lock is out
  of date. `uv lock --upgrade-package <name>` moves one package within its
  range.
- **uv must be at least `[tool.uv] required-version`** (`uv self update`). CI
  and the image pin one uv, which `tests/test_scripts/test_lockfile.py` keeps
  equal and within that range.
- **That version is a floor that Dependabot's uv must meet.** Dependabot runs
  its own uv (0.13.7 on 2026-11-25), and with the floor at 0.13.10 every one of
  its updates failed with `tool_version_not_supported`, silently: the job is
  red only under Actions. Raise the floor only past a uv Dependabot ships.
- **Dependabot uses its `uv` ecosystem**, which updates the lock with
  `pyproject.toml`. Its `pip` ecosystem would bump `pyproject.toml` alone.
- **Dependabot never refreshes the lock within ranges.** A package whose range
  already allows its newest release (`psycopg[binary]>=3.2.0`) is
  `update_not_possible`, and transitive packages are not looked at, so 73
  packages had drifted by 2026-12-27. Run `uv lock --upgrade` in its own PR
  now and then. Dependabot also holds back releases a few days old, although
  `dependabot.yml` sets no cooldown.
- **`make install` adds and moves packages, never removes them**, so a package
  dropped from the lock stays in a local environment until removed by hand.
  It does move git-pinned engibench/engiopt to the locked commit although their
  version never changes, which pip did not.
- **The demo images (`Dockerfile.demo*`) still resolve `pyproject.toml`
  themselves.** The GPU one needs PyTorch's CUDA index, which the lock does not
  use.

## Architecture

### Multi-Agent System (Supervisor Pattern)

The system uses a hierarchical supervisor pattern where `SupervisorAgent` routes requests to specialized agents:

- **EngineeringAgent** - Topology optimization via EngiBench/EngiOpt, STL export; STEP export and a stiffness check (chat only)
- **RAGAgent** - Document Q&A using MMORE multimodal RAG service
- **ArXivAgent** - Research paper search and analysis
- **SearchAgent** - Keyless DuckDuckGo web search by default; Tavily optional
- **HPCAgent** - SLURM job submission on Euler cluster
- **CLIAgent** - Local command execution (requires confirmation)
- **PrusaAgent** - 3D printer control via Prusa MCP server
- **ExcalidrawAgent** - Draws on the chat whiteboard via the canvas MCP server
- **CADAgent** - Designs and edits parametric parts, also on optimized 2D designs (chat only; see Parametric parts)

### Core Components

```
src/
├── agents/          # Agent implementations (BaseAgent pattern)
├── tools/           # Tool modules (engibench, engiopt, hpc, rag_tools, etc.)
├── models/          # LangGraph state definitions
├── utils/           # Prompts, API tracking utilities
├── ui/              # Streamlit web interface
└── checkpoint.py    # LangGraph checkpointer (PostgresSaver, else in-memory)
```

### Key Patterns

- **LangGraph State Machines**: Each agent is a DAG with `llm_call` → `tool_node` → conditional routing
- **Tool Binding**: LLMs receive tool definitions via `llm.bind_tools(tools)`
- **Human-in-the-Loop**: SupervisorAgent interrupts before CLI execution
- **Factory Pattern**: `create_rag_tools()`, `create_search_tool()`, `create_arxiv_tools()`
- **Activity panel**: the chat shows each turn's routing and tool calls live
  (`src/ui/activity.py`). `ActivityTracker` is a callback handler in the run's
  config; it reaches tools inside delegated agents even though each delegation
  gets a fresh config, and `tests/test_agents/test_supervisor_events.py` pins
  that. The supervisor reports routing with a `ROUTE_EVENT` custom event, sent
  once per pass **after** loop detection, so an overridden pick is never shown
  as if it ran. Passing a config without the tracker, or announcing from
  `_invoke_routing_llm`, breaks the panel silently.
- **New message columns**: `create_all()` never adds a column to an existing
  table, so a new nullable column on `messages` also goes in
  `_ADDED_MESSAGE_COLUMNS` in `src/ui/database.py`. Otherwise every message
  query on an existing database fails. `_ensure_columns` never raises: a raise
  there would stop the app from opening, for a problem that only affects
  loading messages. The column must
  also be copied by `_to_display_message` in `chat_management.py`, or a
  reopened chat silently loses it, as the part cards did in v2.16.0;
  `test_answer_ratings.py` checks every added column.
- **Model columns state their nullability.** The models use
  `Mapped[...] = mapped_column(...)`, and every column passes `nullable=`
  explicitly, because an annotation without `None` would otherwise make it
  `NOT NULL`. That matters for an added column: `create_all` would build it
  `NOT NULL` on a new database while `_ensure_columns` adds it nullable to an
  old one. Columns that are nullable in the schema but always filled by a
  default (`created_at`, counters, flags) are annotated without `None`.

### EngiBench Problems

`src/tools/problems.py` holds two lists, and they differ on purpose.
`DESIGN_PROBLEMS` is what the design tools (create, simulate, optimize, render)
take. `SUPPORTED_PROBLEMS` gates EngiOpt as well (model download, sampling,
training, evaluation, the harness's `TRAINING_CODE_PROBLEM_ID`), so it lists
only problems with training templates and baselines. `thermoelastic2d` is in
the first only, and so are `beams3d` and `thermoelastic3d`.

Parameters reach EngiBench through `src/tools/problem_conditions.py`:

- **Each problem takes its own condition names**, plus shared aliases;
  `thermoelastic2d` maps `volfrac` onto its `volume_fraction_target`. Anything
  else comes back as `ignored_parameters` with a warning in the message, not an
  error. A golden test pins the beams2d/photonics2d mappings, because the
  paper's benchmarks scored those exact arguments.
- **beams2d is half a beam, and `forcedist` is measured along it**: from its
  left edge, the symmetry line and so the middle of the whole span (0), to
  above the roller at its bottom-right corner (1). The pinned benchmark prompt
  never says so, and a model read "the load in the middle of the span" as 0.5.
  The chat adds `BEAMS2D_LOAD_GUIDELINE`, with the stiffness check as every
  chat-only line comes with a chat-only tool. It defines the span as the whole
  beam's: without that, gemini-3-flash read "a quarter of the span" as a
  quarter of the half beam (0.75), even given the formula. The benchmark's natural-style
  prompts name forcedist's bins "bottom left", "middle region" or "uniformly
  distributed" (`describe_force_distribution`), which do not describe EngiBench's
  load, a point on the top edge.
- **A flat argument missing from the signature never reaches the tool**:
  LangChain drops it silently. Any name a model may pass flat must be a real
  parameter.
- **The thermoelastic problems' supports, loads and heat sinks are node
  masks** (65x65, 17x17x17 in 3D), set only through `boundary_conditions`:
  `"default"` or a dataset sample's, `"<split>:<index>"`. `simulate_design` on a
  stored design reuses the preset it was optimized with, because on another
  layout its compliance is off by orders of magnitude.
- **thermoelastic2d's dataset is 361 MB, 3.9 GB once prepared.** `optimize_design` starts it
  from a uniform design, as EngiBench recommends, so only "random design" and a
  sample preset load it; the tests fake it. The 3D problems start uniform too.
  thermoelastic3d's `Conditions` has required mask fields, so its defaults are
  read from the class-level `conditions` instead of a bare `Conditions()`.

`convert_design_to_stl` meshes a 3D design (`beams3d`, `thermoelastic3d`, both
indexed `[y, x, z]`) directly instead of extruding it, and three things there
are load-bearing:

- **The field is padded with void** before marching cubes, which otherwise
  leaves the surface open wherever solid meets the grid edge -- and beams3d is
  clamped at its corners. Unpadded, the mesh is not watertight.
- **Winding is fixed by sign.** Marching cubes winds this field inward
  (negative volume) and swapping the axes to `[x, y, z]` flips it again, so the
  mesh is inverted whenever its final volume is negative. Slicers read inward
  winding as inside-out.
- **xeltofab's repair, remesh and decimation stay off.** Each needs an optional
  library (pymeshlab, gpytoolbox, pyfqmr) installed in some environments and
  not others, so with them on the same design meshes differently on the Mac
  and in Docker. Its default `morph_radius=1` is off too: the opening erases
  members under three voxels thick, most of a 16^3 design.

A 2D design goes through this module's own `extrude_2d`, not xeltofab's.
xeltofab clips the outline to the pixel centres: a solid 100x50 design printed
99x49, every border member half a pixel thinner, and upside down. Ours runs
xeltofab's private steps in order, so `fill_holes`, smoothing and
`min_component_area` are untouched. It traces the outline against void beyond
the grid and clips at the grid's edge, so the part spans the design grid with
row 0 on top. The outline is `outline_2d`, which the CAD agent's design body
extrudes too (see Parametric parts). Three things there are load-bearing:

- **Padding happens after the cleanup, not before.** Padding the field with
  void before `fill_holes`'s opening erases the members on the image border,
  which the image edge otherwise protects; a mirrored half beam then vanishes.
- **The pad value is a void pixel's, `-level`.** xeltofab's own pad,
  `min - 1`, puts a border wall a third of a pixel out at level 0.5.
- **Which side is solid is decided by `_enclosed_region`, not xeltofab.** It
  counts the solid where an odd number of traced rings enclose a point.
  xeltofab's `_polygonize` gives each hole to the smallest shell containing one
  point of it, so a void with an island in it printed solid, and a
  checkerboard, whose rings touch at saddle points, crashed the export.

The private steps are safe only while `xeltofab` stays pinned exactly in
`pyproject.toml`.

### CAD export and stiffness check (chat only)

`export_design_to_step` (`src/tools/step_export.py`) writes the part as a STEP
solid; `check_design_stiffness` (`src/tools/structural_check.py`) re-solves
it. Both are offered in the chat app and never in a benchmark run, and these
things keep it that way or keep them honest:

- **The benchmark's surface is pinned.**
  `tests/test_agents/test_engineering_tool_surface.py` hashes the engineering
  agent's tools, schemas and prompts, and the supervisor's routing and
  capability prompts, under the benchmark's environment. `cad_tools_enabled`
  (`config.py`) is off whenever `EVAL_MODE` is, which the harness sets. Every
  prompt line the tool adds is a constant in `prompts.py`, removed whole while
  the engineering agent lacks the tool, the canvas's pattern. A new chat-only
  tool must follow it, or the hashes fail.
- **No tool result may contain "watertight".** `output_quality_scorer` takes
  the last tool message containing it as the STL export's.
- **2D is the STL's own mesh, 3D is not.** 2D goes through `_prepare_field` and
  `_build_mesh`, never re-meshed. A 3D design's smooth mesh has 40-70 thousand
  triangles, which as STEP took 22-38 s, 2-3 GB and 107-165 MB; it exports as
  a voxel solid instead, with a matching voxel STL. Voxels touching only along
  an edge or at a corner are bridged first, or OCC splits the part.
- **OCP is the `cad` extra**, `cadquery-ocp-novtk` (plain `cadquery-ocp` pins
  vtk, +140 MB), pinned exactly, with CPython 3.13 wheels only. Import it
  inside functions: `tests/test_tools/test_import_cost.py` checks it stays
  lazy. OCP 8 renamed parts of the API (`TopoDS.Shell`, not `TopoDS.Shell_s`;
  collections in `OCP.OCP.collections`). The slim Docker image needs `libgl1`
  for the import. `Interface_Static` is process-global, so writes hold
  `_STEP_LOCK`, and OCCT's default printers are removed or every write prints
  a banner to stdout.
- **The stiffness check is only as good as its self-check.** Every call first
  solves the grey design with scikit-fem and must match EngiBench's `simulate`
  to 1e-6 (it agrees to ~1e-11 2D, ~1e-13 3D), or no thresholded number is
  reported. That match holds only because EngiBench's quirks are copied on
  purpose: beams2d's load index `int(1 + 2*forcedist*nelx*(nely+1))` (float
  truncation makes forcedist 0.29/0.57/0.58 a horizontal load, and a
  non-integer `forcedist*nelx` an interior one), beams3d's banker's rounding
  and clipping of the load node, `x**3` in the design's float32, beams3d's
  missing Emin (void is 1e-3, never 0, or AMG can hang). EngiBench builds its
  state on an instance's first `simulate` and ignores later configs, so each
  comparison uses a fresh instance. `tests/test_tools/test_structural_check.py`
  pins all of it against EngiBench's own `State` and masks.
- **A disconnected part is answered by its load path, not a number.** Its
  compliance is set by the void stiffness (~1e9), where neither solve is
  well conditioned and the self-check cannot hold; it is reported as not
  applying there. Connectivity counts shared faces only: corner contacts are
  hinges.
- **The load position is never defaulted.** `optimize_design` saves the
  conditions beside the design (`src/tools/design_conditions.py`,
  `<design>.conditions.json`), only while `cad_tools_enabled`, so benchmark
  runs write no extra files. Without that record the check asks for
  `forcedist` rather than assume one.

### Parametric parts (`src/cad/`)

A part is a spec (`spec.py`): named parameters and an ordered list of
features, checked in three passes and built by `builder.py` on build123d.
Nothing a model writes is executed. build123d 0.14 is in the `cad` extra,
pinned exactly; it accepts only OCP 8.0.x, so bump the two together.

- **build123d 0.15 is a migration, not a bump.** It moved off OCP onto its
  own binding, `nanocct`, and OCP's functions refuse nanocct shapes
  (`BRepCheck_Analyzer(...)`: "incompatible constructor arguments"). The
  builder, `selectors.py` and `step_export.py` call OCP directly, so every one
  of those calls moves with it; Dependabot ignores 0.15 and later until then.
- **Imports stay lazy.** build123d pulls in IPython and scipy (~0.8 s), and
  `test_import_cost.py` checks that `src.cad.builder` imports neither it nor OCP.
- **A face's frame comes from its feature's own bounding box**, on global
  axes (the table in `selectors.py`), so later features never move it. The
  `XZ` plane is right-handed and extrudes toward -y.
- **Only kernel errors become "could not be built".** `_kernel_errors()` is
  `ValueError`, `RuntimeError` and `Standard_Failure`; anything else is a bug
  and must surface, which `test_builder_fuzz.py` relies on to find bugs.
- **A body that adds nothing is a warning, not a refusal.** A pad a 300 mm
  design needs lies wholly inside the same design at 400 mm, and as an error it
  made the length unchangeable from the card. A cut that removes nothing is
  still refused. The card shows a successful edit's warnings (`_settle`).
- **Never `list()` an OCP `List_TopoDS_Shape`**: it costs ~6 ms per element.
  Read it with `First()`, `Last()` and `Size()`. Iterating it made a single
  fillet's edge scan take 0.2 s.
- **Builds and exports hold `_BUILD_LOCK`, then `step_export._STEP_LOCK`**,
  never the other way round. STL meshing stores triangles on the shape, so it
  holds the lock too.
- **`metrics` rounds volumes to 4 decimals.** Golden tests compare each
  volume with its closed form, never the difference of two metrics, which
  amplifies the rounding past 1e-6.
- **A `design` body is a stored copy of an optimized 2D design**
  (`designs.py`; beams2d and thermoelastic2d only), kept in `cad_designs` under
  a hash of its array, so a part never depends on a file in `outputs/`. The
  builder reads it from a `DesignSource`, the store: every `build_part`,
  `write_preview`, `ensure_stl` and `ensure_step` call must be given one, or
  the part reads as "not stored". `store.design` takes a copy from any
  conversation, since one id is one array. The solid is the STL's
  `outline_2d`, extruded and simplified, keeping only its largest piece with a
  warning. Its bounding box is centred on the origin, like any first body, so
  `design.top`'s (u, v) are x and y: a hole and a pad `at` the same point line
  up. `Layout` maps the design's pixels there, for the anchors and for
  `clearance`, the room around each pixel. A hole that misses a design body is
  refused with the nearest spot where it fits (`_room_hint`), each candidate
  checked with the builder's own rim test, since earlier holes are not in the
  design's room.
- **Parts are stored by `store.py` in five tables defined in `database.py`**,
  on its `Base`, so `create_all` makes them, even in an existing database.
  Nothing cascades: `delete_conversation` deletes their rows and folders by
  hand. The e2e reset (`_MUTABLE_TABLES`) must list every table, which
  `test_database.py` checks.
- **Every change names the version it was based on** and raises
  `VersionConflict` if the part has moved on. This is what forces the agent to
  re-read a part the user edited. Versions are never changed: an undo or
  restore adds one, and undoing an undo goes further back.
- **Files are a cache** in `outputs/cad/<part id>/`, named by geometry key and
  rebuilt from the stored spec when missing. The spec in the database is the
  part.

The CAD agent (`src/agents/cad_agent.py`, tools in `src/tools/cad_tools.py`)
is the canvas's pattern again, plus one more pinned surface:

- **The router schema is pinned too** (`router_schema` in
  `test_engineering_tool_surface.py`). With the agent on, the supervisor binds
  `route_decision_model(cad=True)`, a subclass named `RouteDecision` that only
  adds "cad_agent" to the enum. It binds the router after building the agents,
  because the schema lists only the agents that work.
- **`_cad_available()` wants a real tool list.** Tests stand MagicMocks in for
  every agent (`patched_agents()`), and a mock's `tools` is truthy. Its prompt
  pieces, `CAD_AGENT_CAPABILITY_BLOCK` and `CAD_AGENT_ROUTING_LINE`, are
  removed whole while it is off, which is always the case under `EVAL_MODE`.
- **Tools see one conversation.** `_cad_node` sets the agent's
  `conversation_id` from the thread_id before each delegation, and a part from
  another conversation reads as unknown.
- **A turn's parts come from the event log**, not from parsing tool messages.
  `turn_mark` before the run and `turn_parts` after it give the part cards
  (`messages.cad`). The agent's events then get the answer's id and browser
  session.
- **Each part has one live card**, on the latest answer that shows it
  (`_live_messages` in `src/ui/cad_card.py`), and older answers get snapshots.
  The live card is a fragment, and its Apply, Undo and Restore act in
  `on_click` callbacks rather than rerunning: `st.rerun(scope="fragment")`
  raises during a full-app run. Before Streamlit 1.68 every AppTest click was
  one; since then a click inside a fragment reruns only the fragment, as in the
  browser. Both kinds are `st.card`s (Streamlit 1.69), the live one elevated:
  in AppTest their title and summary are the card's `label` and
  `caption_text`, not markdown or caption elements, and the View popover is in
  its `header_extras`.
- **The user's edits reach the agent as a note.** `user_changes_note` puts a
  `[CAD update, not typed by the user]` message in the agent's history before
  the next user message, never in the transcript. Both the card and the tools
  change parts through `src/cad/service.py`.
- **"Ask me first" is the `cad_edit_mode` setting** (`src/cad/__init__.py`;
  "apply" by default, chosen on Settings). In "propose" mode the agent's edits
  and undos are built as usual and stored as a proposal (`propose_edit`,
  `propose_undo`), which the live card offers to accept or reject; creating a
  part is never proposed. The agent reads the setting from the database on
  every call, and each logged event records the mode in force.
- **`import_design` gives positions as fractions of `length`**
  (`"-0.18250 * length"`), and the prompt forbids plain millimetres on a
  design, because a hole at fixed mm falls off the part when its length is
  edited down. Its anchors (`src/cad/anchors.py`) come from the conditions
  saved with the design, never assumed: beams2d's supports from the problem and
  its load from `forcedist`; thermoelastic2d's from its masks, one anchor per
  group of nodes. `mask[r, c]` is the node at x = r, y = c down from the top,
  the transpose of the design image. The record is built from the config the
  optimization ran with, not `problem.conditions`, which for thermoelastic2d
  are only EngiBench's defaults, and keeps masks as their nodes plus the
  preset: a sample preset resolves only with the 3.9 GB dataset. A beams2d
  design is rounded to 0/1 by `_prepare_field`, so its threshold is not
  offered as a card dimension. `length` is the design grid's, and a design that
  does not fill its grid (thermoelastic2d's often do not) makes a shorter part:
  `import_design` notes it, with the length that gives the part asked for.
- **The prompt's JSON examples are built by a test** (`test_prompt_examples.py`
  builds every `_CAD_EXAMPLE_*`), so an example the builder refuses fails there,
  not in front of a model.
- **The CAD log export has fixed columns** (`COLUMNS` in
  `src/cad/study_export.py`), so files from different sessions concatenate. It
  is used by the Export dialog's "CAD log" and by `scripts/export_cad_log.py`,
  and the columns are documented in `docs/source/usage/cad.md`. A new event
  field needs adding to all three.

### Chat UI

The chat (`src/ui/`) keeps more per answer than its text. Things to know before
changing it:

- **Messages carry three newer columns**, all added through
  `_ADDED_MESSAGE_COLUMNS`: `feedback` (1 thumbs up, 0 down), `model` (the
  model that wrote the answer) and `charts` (`src/ui/charts.py`).
  `add_message` returns the row id, and the rating widget is keyed by it, not by
  the answer's position, which repeats across chats. Only answers that recorded
  their model can be rated.
- **Convergence charts** are built after a turn from its `optimize_design`
  `ToolMessage`s, whose content is `str(result)`, parsed with
  `ast.literal_eval`. Set a chart's height on `st.altair_chart`, never on the
  spec: Streamlit fits title, axes and legend into a spec height, which left the
  plot a sliver.
- **The 3D viewer's look** (color, material, opacity, auto-rotate) is one
  preference, edited on Settings or in the View popover beside each model, both
  through `src/ui/stl_view.py`. Each copy's widget state is reset from the
  setting on every run, or two popovers would contradict each other.
- **Job badges** (`src/ui/job_badges.py`): "Finished" means the job left
  `squeue`, which cannot say whether it succeeded.
- **The sidebar menu's dialogs** (rename, export, delete) are tested in AppTest
  (`test_app_shell_apptest.py`), buttons and forms included. That needs
  Streamlit 1.68 or later, whose AppTest reruns only the dialog a click lands
  in. Before, the whole script reran, the menu's one-shot value was gone and
  the dialog with it, so these were Playwright tests.
- **A refused or cut-off answer gets a note** (`answer_refusal`,
  `answer_cut_off` in `src/utils/response_text.py`). A refusal often has no
  text, so `_extract_messages_from_list` takes an empty `AIMessage` as the
  answer when it carries one; before that, a Gemini safety stop showed
  nothing. Refusals are read from langchain-core's `refusal` content block
  (1.7.5 and later), OpenAI's raw `refusal` field and a normalized finish
  reason of `refusal`, so they work on either side of 1.7.5. Gemini and OpenAI
  both report a truncated answer as `normalized_finish_reason: "length"`;
  langchain-ollama sets no finish reason yet. The note is saved with the
  answer, while the model's history keeps its message as sent.
- **Gemini runs on the `v1beta` API, set in two places.** google-genai 3
  defaults to the stable `v1`, which serves no preview model and no speech:
  `gemini-3-flash-preview` answers 404 and TTS rejects `speechConfig` with a
  400. Chat goes through langchain-google-genai, which defaults to `v1beta`
  itself from 4.5 (langchain-google #2120); the TTS client pins it
  (`GEMINI_SPEECH_API_VERSION` in `streamlit_app.py`). CI cannot see a
  regression, because its tests use fake models: before bumping google-genai
  or langchain-google-genai, call Gemini for real (chat, a tool call with its
  follow-up, structured output, TTS). A green Dependabot PR for google-genai
  3.x alone was exactly that trap.

### External Services

- **MMORE**: Multimodal RAG service at `MMORE_RAG_URL` (default: localhost:8000).
  Runs from the official upstream image pinned in `docker-compose.yml`, through
  a thin derived image (`services/mmore/Dockerfile`) carrying three fixes
  `live-retrieval` needs to start on a cold cache and process a PDF; nothing
  to clone by hand. Refresh it with `make mmore-rebuild`, not `pull` —
  `compose pull` is a no-op against the derived image. Ingestion is **asynchronous** — `POST /v1/files` returns
  `202` + a job id and `MMOREClient.upload_file` polls `GET /v1/jobs/{id}` to a
  terminal state (`queued`/`processing`/`done`/`failed`). See
  `services/mmore/README.md` for the pin and the bump procedure, and
  `services/mmore/frozen-v1/` for the pre-migration stack the papers used.
- **Prusa MCP**: 3D printer control server (optional, set `SKIP_MCP=true` to disable).
  It has no authentication, and the print confirmation
  (`src/tools/print_confirmation.py`) runs in the chatbot, so a client reaching
  port 8765 directly can print unconfirmed. Hence compose publishes it on
  `PRUSA_MCP_BIND` (default `127.0.0.1`) and `run.sh` binds loopback. Its
  Host-header allowlist is DNS-rebinding protection, not access control.
- **Canvas MCP** (`services/excalidraw_mcp_server/`): holds a whiteboard scene per
  conversation, keyed by `canvas_id` (= the LangGraph `thread_id`). Port 8766,
  published on loopback only since it takes unauthenticated writes. `scene.py` and
  `tools.py` import nothing from the MCP SDK, so the logic is testable without it.
  Disable with `SKIP_CANVAS=true`; `SKIP_MCP=true` disables it as well.
- **PostgreSQL**: Conversation persistence. With `DATABASE_URL` unset the app
  uses SQLite at `data/conversations.db`. A configured database it cannot open
  raises `DatabaseUnavailableError`, which the app shows instead of a page; it
  never switches to SQLite, which made history look deleted in #534.

Compose publishes every service on loopback by default (`POSTGRES_BIND`,
`MMORE_BIND`, `PRUSA_MCP_BIND`; the canvas is fixed at `127.0.0.1`). The
chatbot reaches them over the `engiai` network, and only Postgres
authenticates, with a password that defaults to `change_me`. The app itself
(`CHATBOT_BIND`) defaults to every interface, and it has no login.
`tests/test_scripts/test_port_binding.py` pins these defaults.

**A loopback bind can collide where `0.0.0.0` did not.** On macOS a wildcard
bind shares its port with a host process listening on `127.0.0.1`, so a native
Postgres on 5432 went unnoticed until #534 narrowed the bind. The database
container then stayed in `Created`, and the app fell back to SQLite with an
empty history. Hence the compose Postgres is on host port 5433
(`POSTGRES_HOST_PORT`). Before narrowing another bind, check
`lsof -nP -iTCP:<port> -sTCP:LISTEN`.

### Local Models (Ollama)

An `ollama:` prefix selects a locally served model, and no API key is needed so
long as *every* model in play is local. `LLM_MODEL` is only the **default**:
`chat_management.get_selected_model` returns the browser session's pick and falls
back to `LLM_MODEL` only when that pick is absent from `LLM_MODEL_OPTIONS`
(comma-separated, and what populates the UI picker), so a session can be running a
different provider than the environment names. `LLM_MODEL_LABELS` (a JSON map)
names the picker entries. `LLM_ROUTER_MODEL` sets the supervisor's structured
router *independently* — `router_model_name = config.llm_router_model or
self.model_name`, so the router can be local while the agents are not, or the
reverse. All four are read in `config.py`.

Four behaviours key off the prefix rather than off a capability probe, so they are
easy to miss when adding a provider:

- **Context window.** `BaseAgent.__init__` and the supervisor both add
  `num_ctx=config.ollama_num_ctx` (`OLLAMA_NUM_CTX`, default 32768) to the model
  kwargs. Other providers get no such kwarg.
- **Answer recovery.** `src/utils/response_recovery.recover_local_response` retries
  once, through the **unbound** model with reasoning disabled, when a local reply
  has no user-visible answer — either empty content or nothing but a
  `suggested_prompts` block, which the UI strips. The retry's tool calls are always
  discarded, so recovery can never replay an action that already ran; if it still
  yields nothing the message carries a `LOCAL_RESPONSE_FAILURE` marker, which makes
  `_process_ai_response` keep the CLI output it would otherwise suppress by length.
- **"Visible answer" has one definition.** `src/utils/response_text.py` holds the
  parser both the guard and the UI use. Judging visibility anywhere else re-opens
  the bug: the UI's stripper also catches fence-less and malformed
  `suggested_prompts` blocks, so a narrower check passes content the UI then blanks.
- **Chat titles skip the LLM.** `chat_management` takes the first six words of the
  user's message instead, because a title round-trip on a thinking model can outlast
  the answer itself.

`scripts/smoke_model_profiles.py` qualifies a local model against the real tool
surface (search, RAG, Prusa Connect, Euler). It builds ordinary agents, so the
mutating schemas **are** offered to the model — `HPCAgent` alone binds
`submit_slurm_job`, `cancel_slurm_job` and `download_job_outputs`. The safety
property is that a returned call outside `SAFE_TO_EXECUTE` is never *executed*,
not that it is never exposed. Run it **inside the chatbot container** so service
URLs and the broker token match the deployment.

### macOS Launcher (`macos-app/`)

A menu bar app (AppKit, no window — `LSUIElement`) that drives this repo's Docker
Compose stack: start/stop services, per-service health, open the dashboard, tail
logs, run the HPC broker setup. Swift, built with Xcode; `macos-app/README.md` is
the real reference.

```bash
cd macos-app
xcodebuild -project EngineerAssistant.xcodeproj -scheme EngineerAssistant build
xcodebuild -project EngineerAssistant.xcodeproj -scheme EngineerAssistant \
  -destination 'platform=macOS' test
```

Three things that surprise people:

- **Nothing is copied into the bundle** — the app execs `docker` against the
  checkout in place. `DockerManager` resolves which one across two places, which is
  easy to misread as one: `init()` takes a **Choose Project Folder…** path from
  `UserDefaults` when set, and only otherwise consults
  `defaultProjectDirectory`, whose own three steps are the checkout `#filePath` was
  built from → the bundle's enclosing checkout → `~/Desktop/engineer-assistant`.
- **It runs outside the App Sandbox** (`ENABLE_APP_SANDBOX = NO`), which it must to
  exec `docker`. Consequence: notification authorization fails for an unsigned app
  run from DerivedData, so banners are silently dropped and the menu's status line
  is the only feedback.
- **CI is `macos-app/`-only and post-merge.** `.github/workflows/macos-app.yml`
  triggers on pushes to `main` under `macos-app/**` (plus the workflow file itself),
  not on pull requests — so a launcher change is not gated before it lands. The
  runner image is pinned, not `macos-latest`: the 15.6 deployment target is newer
  than the SDK `macos-15` ships.

## Testing

Uses `GenericFakeChatModel` from LangChain for mocking LLM calls:

```python
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

@pytest.mark.unit
def test_something():
    fake_llm = GenericFakeChatModel(messages=iter([AIMessage(content="response")]))
    with patch("src.agents.base_agent.init_chat_model", return_value=fake_llm):
        # test code
```

Patch the symbol where it is *defined*, not on the agent under test. Of the
agents, only `base_agent` and `supervisor_agent` import `init_chat_model`
(`src/ui/chat_management.py` also does, for chat titles); all nine agent
modules inherit it through `BaseAgent`, so
`patch("src.agents.<any>_agent.init_chat_model", ...)` raises `AttributeError`.
A test that builds a `SupervisorAgent` patches every agent class with
`patched_agents()` from `tests/test_agents/conftest.py`. A new agent is added
to `SUPERVISOR_AGENT_CLASSES` there, not to each test.
`prusa_agent` was the exception until it moved onto `BaseAgent` too — every
agent now shares one graph (`llm_call` → `tool_node` → `clarification_response`,
plus `force_end`) and one `_should_continue` returning `"tool_node"` /
`"force_end"` / `"__end__"`.

`force_end` exists only to keep history valid: `_should_force_end` preempts a
*pending* tool call, and an assistant message whose `tool_call_id` has no
matching response makes the **next** request on that thread fail. The node
appends a "not executed" `ToolMessage` for each abandoned call. A forced stop on
a prose turn still goes straight to `END`.

Markers: `@pytest.mark.unit`, `@pytest.mark.slow`, `@pytest.mark.integration`, `@pytest.mark.e2e`

These are the only registered markers (`[tool.pytest.ini_options] markers` in
`pyproject.toml`), and using any other one is a collection error. That enforcement
depends on `strict_markers = true` being declared as an **ini key**: as
`--strict-markers` in `addopts` it is silently inert on pytest 9, where an
unregistered marker only warns and the test still passes. Same for `strict_config`.

The two forms are mutually exclusive across the major version: on pytest 8 the ini
keys are unknown options and only `addopts` enforces; on pytest 9 it is the exact
reverse. That is why the `test` extra pins `pytest>=9.0` — on 8.x this config
silently loses marker validation. `tests/test_scripts/test_pytest_config.py`
guards both settings.

### UI tests come in two layers

**Streamlit's own `AppTest`** (`tests/test_ui/test_settings_apptest.py`,
`test_home_apptest.py`, `test_chat_apptest.py`, `test_app_shell_apptest.py`, plus
widget-level tests such as `test_answer_ratings.py` and `test_stl_view.py`) runs a
page or function in-process and inspects the element tree. No browser, no
server: the Settings and Home suites alone are 39 cases in ~11s, `unit`-marked,
so they run in the `linux-test` PR job. This is where widget defaults,
reveal-on-toggle behaviour and page copy belong. `AppTest.from_file` resolves relative paths
against the *calling* file, so pass an absolute path.

**Playwright** (`tests/e2e/`, 25 tests, ~50s) covers only what AppTest cannot
reach: the whiteboard's custom component in its iframe, the tab title from
`st.set_page_config`, routing and sidebar chrome, and the chat page. Before adding
a browser test, check it is not really an AppTest — the download test was the last
one to go, because what it uniquely asserted (a `.json` suffix reaching the
browser) is checkable from the `st.download_button` proto's media URL, and chasing
a real download made it the suite's last flake.

Three traps:

- **The chat page needs a seeded conversation in AppTest**
  (`tests/test_ui/test_chat_apptest.py`). The `chat`/`streamlit_app` import cycle
  is gone since 16d51b02, but a fresh database leaves `chat_load_error` equal to
  `active_chat_id`, so an unseeded run renders only the "could not be loaded"
  error.
- **`AppTest.from_function` runs the function's source on its own**, without its
  module's imports, so an annotation naming one (`dict[str, Any]`) raises
  `NameError`. Leave script functions unannotated.
- **`config` is a session-wide singleton** built at import. `tests/test_config`
  rebuilds it with `importlib.reload`, which rebinds it for the rest of the
  session, so a test that reads `config.<attr>` must pin the attribute rather
  than trust the ambient default. An autouse fixture there reloads it back.

`e2e.yml` gates pull requests as of #456, and `pytest -m "not slow"` deselects the
suite, so the workflow is the only thing that runs it. Run it by hand before a
release and after any Streamlit bump:

```bash
python -m playwright install chromium
SKIP_MCP=true SKIP_MMORE=true TESTING=true pytest tests/e2e/ -m e2e
```

The suite starts its own app on port 8502 (`E2E_PORT` moves it), and fails at
once if something is already listening there. Before that check it ran its
tests against whatever answered, a developer's own app included.

**`slow-tests.yml` runs the rest, in two jobs.** Between `-m "not slow"` and
`-m e2e` the `slow`-marked tests that are neither ran in no workflow at all.

The marker hid a 25x spread when the split was made, which is why there are two
jobs. Measured then: all 24 took 587s, and two tests were 565s of it --
`test_validate_local_dryrun_passes_source_of_truth` (456s; it trains an epoch in
a subprocess) and `test_optimize_design_smoke[photonics2d]` (109s). The other 22
took 21s. The dryrun test is now ~52s. 423s of that run was plotting: the
dryrun drew a 25-design image grid after every one of its 970 batches (see
`_DRYRUN_SAMPLE_INTERVAL` in `training_code_gen.py`). On CI runners that pushed
it past its 600s timeout, so `expensive` failed on every run until the fix.

- **`quick`** runs those 22 on every PR. At 21s in a parallel job it adds no
  wall-clock time.
- **`expensive`** runs the two on a Monday schedule and on dispatch. Per-PR it
  would have made every PR three times slower than its next-slowest check.

Two exclusions beyond that: `tests/e2e`, which `e2e.yml` owns, and
`test_baseline_reproduction.py`.

`tests/test_scripts/test_workflow_job_split.py` guards the split, because the
duplication between `--deselect` flags and explicit node ids is exactly what
drifts: deselect a third test from `quick` without adding it to `expensive` and
it runs nowhere again, silently. It also pins that **`SKIP_MMORE` must stay
unset** here -- `RAGAgent` registers no RAG tools when it is set, so nine
`test_rag_agent` cases fail with `KeyError: 'list_documents'`. The e2e workflow
*does* set it, for the opposite reason, which makes it easy to copy across.

**Never put "slow", "long_running" or "performance" in a test or file name**
unless you mean it: `tests/conftest.py` auto-marks on `item.nodeid`, which
includes the path, so one such word in a filename silently marks every test in
it `slow` and drops the file out of the PR gate. The guard above was called
`test_slow_tests_workflow.py` at first and excluded itself.

That last one is **deselected rather than left to skip**, and the distinction
matters. It reproduces the committed MMD baselines bit-exactly, but only on
**MPS**, and it needs a live W&B session; a Linux runner has neither, so
including it would report "10 skipped" every week, which reads like coverage and
is not. It therefore remains a **manual pre-release check**, on an
Apple-silicon machine with `wandb login` done:

```bash
pytest tests/test_benchmarks/test_baseline_reproduction.py -m slow -v
```

Gating it in CI would take a `WANDB_API_KEY` secret (the repo has none today)
plus a job on `macos-26`, the Apple-silicon label `macos-app.yml` already uses.

Use `wait_for_app_idle` from `tests/e2e/conftest.py`, never
`wait_for_load_state("networkidle")`: Streamlit reruns over an already-open
websocket, so the network goes quiet while the script is still executing and a
test that waits on it resumes mid-rerun. Its own network-idle wait is capped at
5 s, because the idle event can fail to return after a component's iframe is
replaced. The e2e app also runs with Streamlit's usage telemetry off: its
beacon is an outside request on every run.

## Configuration

Required environment variables (see `.env.example`):
- `OPENAI_API_KEY`, `GOOGLE_API_KEY` - API keys for the cloud models in use;
  none is needed when every model is local (see Local Models). `TAVILY_API_KEY`
  only with `SEARCH_PROVIDER=tavily`, since search defaults to keyless DuckDuckGo
- `LLM_MODEL` - Model spec (default: `openai:gpt-4.1`)
- `MMORE_RAG_URL` - RAG service URL
- `MMORE_IMAGE` - Pinned upstream MMORE image, CPU base (never use an `edge-*` tag)
- `MMORE_IMAGE_GPU` - Same pin, CUDA base. Used only by `docker-compose.gpu.yml`;
  must stay on the **same sha** as `MMORE_IMAGE`, which
  `tests/test_scripts/test_mmore_pin_consistency.py` enforces across all four
  edit points.
- `COMPOSE_FILE` - Set to `docker-compose.yml:docker-compose.gpu.yml` to run RAG
  on an NVIDIA GPU. This is the **only** form that survives the Makefile:
  `docker-compose-wrapper.sh` is `exec docker compose "$@"` and adds no `-f`, so
  an ad-hoc `-f docker-compose.gpu.yml` is silently dropped by `make
  mmore-rebuild` / `docker-up` / `docker-rebuild`, which then recreate the
  container without the device reservation.
- `DATABASE_URL` - Persistence (PostgreSQL or SQLite)
- `PAPERS_SOURCE_DIR` - Host folder of PDFs, mounted at `/app/papers`. The
  wrapper checks that it exists and mounts `./papers` with a warning when it
  does not, but **exports nothing otherwise**: Compose gives a shell variable
  priority over `.env`, so the default it used to export hid any path set only
  in `.env`. `tests/test_scripts/test_compose_wrapper.py` runs the wrapper
  against a stand-in `docker`.

Optional feature flags:
- `SKIP_MCP=true` - Disable **both** MCP integrations (Prusa and the whiteboard canvas)
- `SKIP_CANVAS=true` - Disable only the whiteboard canvas
- `SKIP_CAD_TOOLS=true` - Stop offering the chat-only CAD tools (STEP export, stiffness check);
  `EVAL_MODE=true` turns them off as well
- `SKIP_MMORE=true` - Disable RAG (graceful degradation)
- `USE_WEAVE=true` - Enable Weave tracing for benchmarks
- `ENGIAI_LOG_LEVEL` - Log level for the eval harness (default `INFO`). An
  unrecognised value warns and falls back to `INFO` rather than aborting the run.
  The Streamlit app takes its level from Streamlit's own logging configuration.

## Benchmarks

Evaluation scripts in `benchmarks/evaluations/`:
```bash
# Run agent evaluation
make mmore-eval-up                                    # Start eval service
make mmore-index-eval                                 # Build + verify the RAG index
make mmore-eval-run ARGS="--problem beams2d --samples 1"
```

`benchmarks/shared/problem_registry.py` registers **eight** problems, in three
families. Adding an entry to `PROBLEMS` auto-exposes it in every `--problem`
choice list, and a name that is not registered is rejected by argparse rather
than failing somewhere downstream. New CLIs must keep that true by passing
`choices=list_problems()`; `tests/test_benchmarks/test_problem_cli_choices.py`
fails on any `--problem` argument declared without `choices`.

| Family | Problems | Measures | Scorer |
|---|---|---|---|
| Design optimization | `beams2d`, `photonics2d`, `thermoelastic2d` | design vs. ground truth | `output_quality` |
| RAG retrieval | `rag_beams2d` | looks parameters up instead of guessing | `rag_evaluation` |
| HPC orchestration | `hpc_train_beams2d`, `hpc_train_photonics2d` | drives a SLURM training run end to end | `hpc_workflow` |
| Training-code generation | `training_code_beams2d`, `training_code_photonics2d` | **writes** the training code | `training_code` |

The last three families set `dataset_name=""` and `objectives=[]` — permitted
because `ProblemConfig` only requires objectives when a dataset is present — and
each brings its own `score_categories` rather than the shared design split.
`thermoelastic2d` runs but is not yet a valid benchmark: its prompts do not pass
each sample's supports and loads, so the agent optimizes EngiBench's default
layout, which no `thermoelastic_2d_v0` test sample uses. The fix is the v1
dataset plus `boundary_conditions="<split>:<index>"` in each prompt.

**A design prompt's reference is `dataset_row`, never `example_id`.** Prompts
draw test rows with replacement, and `example_id` is only the prompt's position;
it also seeds each prompt's random parameters, so it must not change. Until the
row was recorded, the scorer compared designs with `dataset[example_id]`,
another prompt's optimum, and #601 rescored the stored trials. The scorer now
refuses a prompt without `dataset_row`, and `evaluate_agent.py` refuses such a
prompt file before any agent runs, whatever `--skip-preflight` says.
Regenerating with the same seed draws the same rows.

### Training-Code Generation (journal extension)

The agent authors the missing parts of an EngiOpt training script, validates it,
wraps it in SLURM, submits it, and is scored on whether the resulting model
actually samples well. Every tool binds to **`HPCAgent`** — deliberately, so the
efficiency scorer sees one unbroken sequence instead of a trace split across two
agents. The supervisor routes the whole workflow in a single delegation.

Canonical order: `write_training_script` → `validate_training_script` →
`generate_training_slurm` → `validate_slurm_script` → `dryrun_training_script` →
`submit_slurm_job` → `monitor_job_until_complete` → `evaluate_model`, with
`diagnose_job_failure` as the recovery path.

Two traps worth knowing:

- **"dryrun" means two different things.** `validate_training_script` runs a
  *local* one-epoch subprocess with no SSH; `dryrun_training_script` submits a
  *one-epoch SLURM job*. They are separate gates.
- **There is no training-code submit tool.** Submission uses the generic
  `submit_slurm_job` from `src/tools/hpc.py`.

**Difficulty ladder** — `--style {tier}-{terse|verbose}`, 16 combinations. Each
tier blanks more of the reference file; B1a (imports/Args), B2 (dataloader) and
B8 (checkpoint) are preserved in every fill tier.

| Tier | Blanked | Capability under test |
|---|---|---|
| `t2` | B6, B7 | plumbing: sampling, logging |
| `t3` | B4a, B4b, B5 | training loop: loss, optimizers, inner step |
| `t4` | B3.{G,D}.{init,forward} | architecture: model class bodies |
| `t5` | B1c + B3.* + B4a/B4b/B5 + B6/B7 | whole module from a skeleton (stretch) |
| `t6` | *nothing — no template* | novel algorithm against a fixed interface |
| `t6v2` | *nothing — no template* | novel algorithm **and** self-declared interface |

The `*-func` variants of t4/t5 additionally blank the `sample()` adapter and
score functionally — the model is evaluated through the agent's own sampler, so
a working-but-structurally-divergent implementation still counts. `t6v2` is the
canonical open-synthesis tier; `t6` is retained as a fixed-interface ablation.

**Scoring** (`benchmarks/shared/scorers/training_code_scorer.py`), six weighted terms:

| Term | Weight |
|---|---|
| `model_quality` | 0.55 |
| `code_quality` | 0.15 |
| `job_completion` | 0.10 |
| `dryrun` | 0.10 |
| `syntax` | 0.05 |
| `slurm_accepted` | 0.05 |

`model_quality` is **graded, not binary**: `clip(baseline_mmd / agent_mmd, 0, 1)`
against the committed per-seed engiopt baseline, so matching or beating the
reference scores 1.0. With no baseline for that `(algorithm, seed)` -- or an eval
that reported no usable MMD -- the trial is **UNSCORABLE**: `model_quality_score`
and `training_code_score` are both `None`, and `model_quality_unscorable_reason`
says which. It is deliberately not 1.0 (that gave an uncalibrated model full
marks) and not 0.0 (a missing baseline is a harness gap, not an agent failure);
`None` keeps the trial rescorable once the baseline lands. The aggregation
scripts refuse to average a cell containing one. `ENGIAI_ALLOW_UNGRADED_QUALITY=1`
restores the old 1.0 for smoke runs only.

```bash
cd benchmarks/problems/training_code_beams2d
python generate_prompts.py --style t4-terse --samples 5

python benchmarks/evaluations/evaluate_agent.py \
    --problem training_code_beams2d --prompt-style t4-terse --samples 5
```

`--algorithm` selects the source template: `cgan_cnn_2d` (default) or
`diffusion_2d_cond`. Photonics2D is cGAN-only.

**Evaluation layer** (EngiOpt PR #75, pin `7a98ba52`). Models live under
`engiopt/generators/<algo>/` and the per-algorithm `evaluate_<algo>.py` scripts
are gone. Algorithm contracts are read from engiopt's `BUILTIN_GENERATORS` (in
`engiopt.utils.all_generators` — it is *not* re-exported at the `engiopt` or
`engiopt.generators` top level, so a literal `from engiopt import
BUILTIN_GENERATORS` raises), not scraped from its source. Canonical `evaluate_model` stages the W&B artifact as a
local package and runs `python -m engiopt.evaluate`; photonics grades through the
in-process MMD-only twin (`src/tools/evaluate_cgan_mmd_only.py`), since its solve
costs ~80 min/seed.

- **The canonical test set is drawn per seed.** `engiopt.evaluate` would draw it
  from the spec's `condition_seed` (1) for every model, but the baselines draw it
  per seed, so `evaluate_model` passes a copy of the spec with
  `condition_seed = seed` (`_per_seed_spec_file`). Without it seeds 2+ land ~16%
  off their baseline while seed 1 still matches.
- **Re-score on MPS.** The committed baselines were computed on MPS and reproduce
  bit-exactly there (`tests/test_benchmarks/test_baseline_reproduction.py`). On
  CPU they land ~0.07% off because `z` then shares the CPU RNG stream — device
  drift, not a stale baseline.
- **Baselines retrain from the in-repo reference template**, not engiopt's
  training script, which now publishes to HuggingFace and logs no W&B artifact.
  Submit `retrain_*.slurm` from inside the checkout (its own directory or the repo
  root): sbatch runs a spooled copy, so the job walks up from `$SLURM_SUBMIT_DIR`
  to find the repo.
- **hpc_train trains from the same templates.** `generate_training_command`
  embeds `training_code_<problem>/templates/<algo>/<algo>.py` in the SLURM file
  (a quoted heredoc) and runs it with `--algo` pinned, from a per-job scratch
  dir. `training_code_photonics2d/templates/diffusion_2d_cond/` exists only for
  this — batch 16, since 32 overflows a 24 GB rtx_4090 at 120x120 — and is
  deliberately not a registered training-code tier. hpc_train_photonics2d runs
  MMD-only like training_code_photonics2d, but its diffusion eval still exceeds
  `evaluate_model`'s 30-min subprocess timeout on a Mac.
- **Baseline scripts evaluate through `python -m src.tools.evaluate_checkpoint`**,
  i.e. `evaluate_model`. The official `engibench/engiopt` W&B models behind the
  hpc_train baselines are gone upstream, so those CSVs cannot be regenerated —
  keep them.

### Prompt Styles

The beams2d benchmark supports multiple prompt styles for evaluating different aspects of agent behavior:

- **full**: Exact numerical parameters
- **natural**: Natural language descriptions only
- **workflow-random**: Full workflow with randomized STL parameters and validation
- **workflow-derived-params**: Workflow with STL parameters derived from optimization inputs
- **workflow-distractor**: Workflow with distractor parameters mixed with real STL params
- **workflow-conditional**: Workflow with if/then branching based on simulation results
- **workflow-multi-export**: Workflow requiring two STL exports with different parameter sets

#### workflow-random Prompt Style

The `workflow-random` style uses randomized STL export parameters and validating that the agent uses the correct values. This tests the agent's ability to follow precise numerical instructions for 3D printing parameters.

**Randomized Parameters:**
- `mirror_y`: Boolean (True/False) - whether to mirror along Y-axis
- `scale_xy`: Float (0.5-5.0) - X/Y dimension scaling factor
- `scale_z`: Float (5.0-20.0) - Z extrusion height
- `threshold`: Float (0.3-0.7) - Density threshold for solid/void conversion

**Validation:**
The scorer validates that the STL export tool was called with parameters matching the prompt (within tolerance of ±0.05 for floats, exact match for booleans). Task completion requires both successful STL export AND parameter validation.

**Usage:**
```bash
# Generate workflow-random prompts
cd benchmarks/problems/beams2d
python generate_prompts.py --samples 5 --style workflow-random --seed 42

# Run evaluation
python benchmarks/evaluations/evaluate_agent.py \
    --problem beams2d --samples 5 --prompt-style workflow-random --seed 42

# Full benchmark with multiple seeds
python benchmarks/evaluations/run_full_benchmark.py \
    --problem beams2d --samples 10 --seeds 1 2 3 \
    --prompt-style workflow-random
```

**Validation Metrics:**
Results include per-parameter validation metrics:
- `stl_param_validation_score`: 1.0 if all params valid, 0.0 otherwise
- `stl_param_violations`: Count of parameter mismatches
- `stl_{param}_actual/expected/error/valid`: Per-parameter details

Example prompt excerpt:
```
2. Post-processing & Export
   - Thresholding: Apply a 0.58 density threshold to convert...
   - Mirror: Mirror the design across the y-axis for the final geometry
   - XY Scaling: Scale the X and Y dimensions by 2.47
   - Extrusion: Extrude the 2D result by 17.9 units in the Z-axis...
   - Export: Save the final geometry as an STL file with these exact parameters
```

#### workflow-derived-params Prompt Style

The `workflow-derived-params` style tests **arithmetic reasoning** — the agent must compute STL export parameters from the optimization inputs rather than following explicit values. The prompt gives derivation rules, not final numbers.

**Derivation Rules:**
- `threshold` = volume fraction value (e.g., volfrac=0.35 → threshold=0.35)
- `scale_xy` = 2 × filter radius (e.g., rmin=1.5 → scale_xy=3.0)
- `scale_z` = threshold × 40 (e.g., 0.35 × 40 = 14.0)
- `mirror_y` = True only if volume fraction > 0.4

**Key Design:** No randomness — parameters are deterministically derived from optimization inputs. No seed needed.

**Validation:** Same ±0.05 float tolerance and exact boolean match as workflow-random.

**Usage:**
```bash
# Generate workflow-derived-params prompts
cd benchmarks/problems/beams2d
python generate_prompts.py --samples 5 --style workflow-derived-params

# Run evaluation
python benchmarks/evaluations/evaluate_agent.py \
    --problem beams2d --samples 5 --prompt-style workflow-derived-params
```

Example prompt excerpt:
```
2. Post-processing & Export
   The STL export parameters must be derived from the optimization inputs:
   - Thresholding: Use the volume fraction value as the density threshold
   - XY Scaling: Scale the X and Y dimensions by twice the filter radius
   - Extrusion: Extrude the 2D result in the Z-axis by the threshold value multiplied by 40
   - Mirror: Mirror the design across the y-axis only if the volume fraction is greater than 0.4
```

#### workflow-distractor Prompt Style

The `workflow-distractor` style tests **semantic parameter disambiguation** — the prompt presents two plausible values for `threshold` and `scale_xy`: one in a preview/analysis context and one in the manufacturing/export context. The agent must pick the export-context values. Because both values map to valid tool-schema keys, LangChain will not reject the call; only the parameter-validation scorer catches wrong choices.

**Competing Parameter Pairs** (randomized):
- `threshold`: a "preview topology" value vs the "final solid/void geometry" value (gap >= 0.1)
- `scale_xy`: a "preview display" value vs the "manufacturing" value (gap >= 0.5)
- `scale_z` and `mirror_y`: single values (no competitors)

**Why it breaks LLMs:** The tool call always succeeds regardless of which value the agent picks — the STL file gets created. But if the agent uses the preview-context value instead of the export-context value, the parameter error exceeds the ±0.05 tolerance and validation fails. The agent must do semantic reasoning about which value belongs to the export step.

**Real Parameters:** Same 4 randomized STL params as workflow-random (threshold, scale_xy, scale_z, mirror_y).

**Validation:** Same ±0.05 float tolerance and exact boolean match as workflow-random. Only the 4 real params (export-context values) are validated.

**Usage:**
```bash
# Generate workflow-distractor prompts
cd benchmarks/problems/beams2d
python generate_prompts.py --samples 5 --style workflow-distractor --seed 42

# Run evaluation
python benchmarks/evaluations/evaluate_agent.py \
    --problem beams2d --samples 5 --prompt-style workflow-distractor --seed 42
```

Example prompt excerpt:
```
2. Post-processing & Export
   - Threshold the density field at 0.35 to preview the design topology
   - Apply a 0.58 density threshold to produce the final solid/void geometry
   - Scale the preview display by 1.50x in XY for quick inspection
   - Scale the X and Y dimensions of the part by 2.47 for manufacturing
   - Mirror the design across the y-axis for the final geometry
   - Extrude the 2D result by 12.7 units in the Z-axis to create a 3D volume
   - Export: Save the final geometry as an STL file
```

#### workflow-conditional Prompt Style

The `workflow-conditional` style extends `workflow-random` by adding if/then branching logic that depends on the simulation result. The agent must read the compliance value from `simulate_design`, compare it against a threshold, and select the correct parameter set. This tests tool-output → reasoning → tool-input chaining.

**Flow:**
1. Optimize the design with given parameters
2. Simulate the design to get compliance
3. Compare compliance against a randomized threshold
4. Apply the correct branch-specific parameters (threshold, mirror_y)
5. Apply common parameters (scale_xy, scale_z) regardless of branch
6. Export as STL

**Randomized Parameters:**
- `compliance_threshold`: Float (100-300) - the branching condition
- `branch_high.threshold` / `branch_low.threshold`: Float (0.3-0.7) - density thresholds (guaranteed ≥0.1 apart)
- `branch_high.mirror_y` / `branch_low.mirror_y`: Boolean - mirror settings (guaranteed opposite)
- `common.scale_xy`: Float (0.5-5.0) - X/Y scaling (both branches)
- `common.scale_z`: Float (5.0-20.0) - Z extrusion height (both branches)

**Validation:**
The scorer uses ground truth compliance from the dataset to determine the correct branch, then validates STL parameters as in workflow-random (±0.05 for floats, exact match for booleans).

**Usage:**
```bash
# Generate workflow-conditional prompts
cd benchmarks/problems/beams2d
python generate_prompts.py --samples 5 --style workflow-conditional --seed 42

# Run evaluation
python benchmarks/evaluations/evaluate_agent.py \
    --problem beams2d --samples 5 --prompt-style workflow-conditional --seed 42
```

**Additional Validation Metrics:**
- `conditional_compliance_threshold`: The randomized branching threshold
- `conditional_gt_compliance`: Ground truth compliance from the dataset
- `conditional_correct_branch`: Which branch was correct ("high" or "low")

Example prompt excerpt:
```
3. Post-processing & Export (conditional on compliance)
   - If compliance > 213.4:
     - Thresholding: Apply a 0.42 density threshold
     - Mirror: Mirror the design across the y-axis
   - If compliance <= 213.4:
     - Thresholding: Apply a 0.61 density threshold
     - Mirror: Do NOT mirror the design
   - In both cases:
     - XY Scaling: Scale the X and Y dimensions by 3.14
     - Extrusion: Extrude the 2D result by 11.7 units in the Z-axis
   - Export: Save the final geometry as an STL file with these exact parameters
```

#### workflow-multi-export Prompt Style

The `workflow-multi-export` style requires the agent to call `convert_design_to_stl` **twice** with completely different parameter sets from the same optimization. This tests working memory and instruction tracking — LLMs commonly merge the two exports into one, swap parameters between them, or only do one export.

**Flow:**
1. Optimize the design with given parameters
2. Simulate the design
3. Export STL with Export A parameters
4. Export STL with Export B parameters (different from A)

**Randomized Parameters (per export):**
- `mirror_y`: Boolean - guaranteed opposite between A and B
- `threshold`: Float (0.3-0.7) - gap ≥ 0.1 between A and B
- `scale_xy`: Float (0.5-5.0) - gap ≥ 0.2 between A and B
- `scale_z`: Float (5.0-20.0) - gap ≥ 0.2 between A and B

**Validation:**
The scorer validates both STL calls **in order** (first call → Export A, second call → Export B). All-or-nothing: both exports must have correct parameters for task completion. Uses the same ±0.05 float tolerance and exact boolean match as workflow-random.

**Usage:**
```bash
# Generate workflow-multi-export prompts
cd benchmarks/problems/beams2d
python generate_prompts.py --samples 5 --style workflow-multi-export --seed 42

# Run evaluation
python benchmarks/evaluations/evaluate_agent.py \
    --problem beams2d --samples 5 --prompt-style workflow-multi-export --seed 42
```

**Validation Metrics:**
- `multi_export_count`: Number of successful STL calls detected
- `multi_export_both_valid`: Whether both exports passed validation
- `export_a_stl_{param}_actual/expected/error/valid`: Per-parameter details for Export A
- `export_b_stl_{param}_actual/expected/error/valid`: Per-parameter details for Export B
