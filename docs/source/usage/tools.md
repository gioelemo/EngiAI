# Tools

EngiAI provides a comprehensive set of tools that agents use to complete tasks. All tools are LangChain `@tool` decorated functions that agents call automatically based on user requests.

## ArXiv Tools

Search and analyze academic papers.

### `search_arxiv`

Search for papers on arXiv.

```python
from src.tools import search_arxiv

results = search_arxiv.invoke({"query": "topology optimization", "max_results": 5})
```

### `get_arxiv_paper`

Retrieve paper details by arXiv ID.

```python
from src.tools import get_arxiv_paper

paper = get_arxiv_paper.invoke({"arxiv_id": "2301.12345"})
```

Additional tools (created via factory with MMORE client):
- `download_and_analyze_paper` — Download PDF and index in MMORE
- `ask_about_papers` — Query indexed papers via RAG
- `list_analyzed_papers` — List all indexed papers

## RAG Tools

Retrieve information from your knowledge base using MMORE.

### `MMOREClient`

The MMORE client provides direct access to the document retrieval service:

```python
from src.tools import MMOREClient

mmore = MMOREClient()
results = mmore.retrieve(query="What is topology optimization?", max_matches=5)
```

### RAG tool functions (created via factory)

```python
from src.tools import create_rag_tools, MMOREClient

mmore = MMOREClient()
tools = create_rag_tools(mmore)
# Returns: [search_documents, add_document, add_url_to_knowledge_base,
#           list_documents, delete_document]
```

## HPC Tools

Interact with high-performance computing clusters via SSH/SLURM.

### `submit_slurm_job`

Submit a SLURM job script to the cluster.

```python
from src.tools.hpc import submit_slurm_job

result = submit_slurm_job.invoke(
    {
        "slurm_file": "outputs/train.slurm",
        "host_alias": "euler",
    }
)
```

### `get_slurm_job_status`

Check the status of a submitted job.

```python
from src.tools.hpc import get_slurm_job_status

status = get_slurm_job_status.invoke({"job_id": "12345"})
```

### Other HPC tools

- `test_hpc_connection` — Verify SSH connectivity
- `cancel_slurm_job` — Cancel a running job
- `download_job_outputs` — Retrieve job output files

### Job monitoring tools (`src/tools/job_monitor.py`)

Polling-based monitors that sit on top of `get_slurm_job_status`:

- `monitor_job_until_complete` — Poll a job until it finishes (or `max_checks` is reached) and optionally auto-download outputs
- `check_job_status_change` — Compare a job's current state against a cached status and return whether it changed
- `get_active_jobs_summary` — Summarize the user's active (running/pending) jobs in the SLURM queue

## Engineering Tools

Optimization and design tools using EngiBench.

Supported problem types (`DESIGN_PROBLEMS` in `src/tools/problems.py`):
- **beams2d**: 2D structural topology optimization
- **photonics2d**: 2D photonic device topology optimization
- **thermoelastic2d**: 2D coupled thermal-structural topology optimization
- **beams3d**: 3D structural topology optimization
- **thermoelastic3d**: 3D coupled thermal-structural topology optimization

The EngiOpt tools below (model download, sampling, training, evaluation) take
only `beams2d` and `photonics2d` (`SUPPORTED_PROBLEMS`).

### `optimize_design`

Run topology optimization on an EngiBench problem.

```python
from src.tools import optimize_design

result = optimize_design.invoke(
    {
        "problem_type": "beams2d",
        "volfrac": 0.3,
        "forcedist": 0.5,
    }
)
```

### All EngiBench tools

- `create_problem` — Initialize a problem instance
- `simulate_design` — Evaluate a design's objectives
- `optimize_design` — Run topology optimization
- `render_design` — Visualize the design as an image
- `get_problem_details` — Get detailed problem description
- `get_dataset_info` — Get dataset information

### EngiOpt tools

Tools for working with trained generative models:

- `download_wandb_model` — Download a model from W&B
- `load_wandb_model` — Load a downloaded model
- `sample_designs_from_model` — Generate designs from a trained model
- `generate_training_command` — Generate SLURM training scripts
- `evaluate_model` — Evaluate a trained model against baselines

#### Algorithm registry (`src/tools/algorithms.py`)

Single source of truth for supported generative algorithm IDs. Add an entry to `SUPPORTED_ALGORITHMS` (and to the `AlgorithmId` Literal) to expose a new algorithm to every EngiOpt tool automatically.

- `AlgorithmId` — Literal type of valid algorithm IDs (currently `cgan_cnn_2d`, `diffusion_2d_cond`)
- `SUPPORTED_ALGORITHMS` — Dict of algorithm metadata (class, dimensions, conditional, model, model component types)
- `ALGORITHM_IDS` — List derived from `AlgorithmId`, used by the EngiOpt tools for validation

## Export Tools

### `convert_design_to_stl`

Convert a design to STL format for 3D printing: 2D designs are extruded with [xeltofab](https://xel-to-fab.vercel.app/docs/api/extrude-2d)'s marching-cubes extruder, which produces watertight-by-construction meshes with smoother surfaces than the previous voxel-block backend; 3D designs (beams3d, thermoelastic3d) are meshed directly.

```python
from src.tools import convert_design_to_stl

result = convert_design_to_stl.invoke(
    {
        "npy_file_path": "outputs/design.npy",
        "scale_xy": 1.0,
        "scale_z": 10.0,
        "mirror_y": False,
        "threshold": 0.5,
        # Optional xeltofab pre-processing:
        "smooth_sigma": 0.0,  # Gaussian smoothing sigma (0 = off)
        "fill_holes": False,  # close single-pixel pinholes
        "min_component_area": 0,  # drop disconnected blobs smaller than this many pixels
    }
)
```

A 2D design spans its whole design grid: one pixel is `scale_xy` by `scale_xy`, and image row 0 (the loaded edge of a beams2d design) prints on top.

### `export_design_to_step`

Export the same part as a STEP solid (AP214, millimetres) that opens in SolidWorks, Fusion, Onshape or FreeCAD. It takes the same arguments as `convert_design_to_stl`; pass the same values and the CAD model and the print are one part. A 2D design exports as the STL's own extrusion, with its coplanar triangles merged into faces. A 3D design exports as a voxel solid at the design's grid, one `scale_xy` cube per voxel at or above `threshold`, with a matching voxel STL written beside it. Each file is read back before success is reported.

The tool is offered in the chat app only, never in benchmark runs, and needs the `cad` extra (`pip install -e ".[cad]"`, included in `make install` and the Docker image). `SKIP_CAD_TOOLS=true` turns it off.

### `check_design_stiffness`

Check how stiff an optimized beams2d or beams3d design still is once thresholded to solid and void, which is the part that gets exported and printed. It solves that part again with an independent finite-element solver ([scikit-fem](https://scikit-fem.readthedocs.io)) under the same supports and load, and reports:

- the optimizer's compliance for the grey design and the thresholded part's, and how much stiffer or softer the part is;
- whether solid material still carries the load to the supports, through shared faces (corner-only contacts act as hinges and do not count);
- with `youngs_modulus_mpa` and `load_n`, the deflection at the load in millimetres.

Every call first checks that the independent solver reproduces EngiBench's own compliance for the grey design (to 1e-6; it agrees to about 1e-11). If it does not, no number is reported for the thresholded part. The load position comes from the conditions `optimize_design` saved beside the design (`<design>.conditions.json`), or from `forcedist` (beams2d) or `forcedist_x`/`forcedist_y` (beams3d).

What it models: for beams2d, the design grid in plane stress, which is the exported outline at threshold 0.5 without smoothing; for beams3d, the exported voxel solid. The thermoelastic problems (a coupled heat solve) and photonics2d are not covered. Chat app only, like the STEP export.

## CLI Tools

- `execute_cli_command` — Run shell commands locally
- `open_gui_application` — Launch GUI applications (PrusaSlicer, VS Code, etc.)

## Search Tools

- `create_search_tool()` — Factory that returns a provider-neutral `web_search` tool (DuckDuckGo by default; Tavily optional)

## Human Input Tools

Tools that let an agent pause and request clarification from the user.

### `ask_human_for_clarification`

Used by the engineering agent when a user's request does not specify required numerical design parameters (e.g., volume fraction, force distance, filter radius). The agent calls this tool instead of guessing defaults; the UI surfaces the question and waits for a reply before any design tool runs.

```python
from src.tools.human_input import ask_human_for_clarification

ask_human_for_clarification.invoke(
    {
        "clarification_request": (
            "What volume fraction should I use for this beam design? "
            "Please specify a value between 0.1 and 0.9."
        ),
    }
)
```

## Next Steps

- [Learn about agents](agents.md)
- [HPC Setup Guide](hpc.md)
- [API Reference](../api/tools.rst)
