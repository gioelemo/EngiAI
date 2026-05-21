# Scripts Directory

This directory contains utility scripts and examples for the Engineering Assistant project.

## Available Scripts

### Paper Import & Database Management

#### Local Paper Import (`import_local_papers.py`)

Import papers from a local directory or mounted network share.

**Setup:**

Add to your `.env` file:
```bash
PAPERS_SOURCE_DIR=/path/to/your/papers
PAPERS_STATE_FILE=data/local_import_state.json
```

**Usage:**
```bash
# Dry run (preview)
python import_local_papers.py --dry-run

# Import papers (uses .env configuration)
python import_local_papers.py

# Or specify path directly (overrides .env)
python import_local_papers.py /Volumes/Share/Papers
```

#### MMORE Document Inspector (`inspect_mmore.py`)

Inspect documents uploaded to MMORE RAG service:

```bash
# Show all uploaded documents
python inspect_mmore.py

# Get detailed stats
python inspect_mmore.py --stats

# List all document IDs
python inspect_mmore.py --list
```

**Note**: MMORE replaces the legacy ChromaDB-based vector store with a more powerful multimodal RAG service.

**See [Paper Import Guide](../docs/PAPER_IMPORT_GUIDE.md) for detailed documentation.**

---

### 1. 3D Heatmap to STL (`3D_heatmap_to_stl.py`)

**Purpose**: Convert 3D volumetric density fields (NumPy arrays) into STL meshes. Thin wrapper around marching-cubes extraction — used to turn 3D topology-optimization outputs into printable solids.

> **Note**: For **2D** designs, use the `convert_design_to_stl` chatbot tool in [src/tools/stl_export.py](../src/tools/stl_export.py) — it wraps xeltofab's `extrude_2d` and produces watertight meshes directly. The standalone 2D scripts that used to live here have been retired.

---

### 2. Architecture Diagram Generator (`generate_architecture_diagram.py`)

**Purpose**: Generate visual architecture diagrams of the multi-agent system.

---

### Other scripts

The following scripts live in this directory but are not detailed above. Run each with `-h`/`--help` for usage. They are grouped by purpose:

**Diagrams & figures:**
- `generate_design_process_diagram.py` — design-process flow diagram
- `generate_deployment_diagram.py`, `generate_deployment_diagram_en.py` — deployment topology diagrams
- `generate_raw_scores_table.py` — LaTeX table of raw benchmark scores
- `ahp_design_weights.py` — AHP weight computation for the design-quality scorer

**Thesis / paper sync** (driven by `make sync-thesis*` / `make sync-paper-revision*`):
- `sync_thesis.py` — sync figures, tables, and prompts into the `thesis` submodule
- `sync_paper.py` — sync prompts into the `paper-revision` submodule

**Paper import & MMORE management:**
- `upload_url_to_mmore.py` — upload a URL-hosted paper to the MMORE RAG service
- `test_url_upload.py` — smoke-test URL upload path

---

## Requirements

All required dependencies (`xeltofab`, `trimesh`, `torch`, `wandb`, `engibench`, `engiopt`) are automatically installed with the project. See the main README for setup instructions.
