# Scripts Directory

This directory contains utility scripts and examples for the Engineering Assistant project.

## Available Scripts

### HPC / Cluster Setup

#### Remote EngiOpt Setup (`setup_engiopt_remote.sh`)

One-time setup for running training jobs on an HPC cluster (e.g. ETH Euler). Copy it to the cluster and run it after SSHing in. It loads the required modules, clones EngiOpt at the pinned commit into `$HOME/EngiOpt`, creates a venv at `~/venvs/engiai`, and installs the pinned `engibench` + `engiopt`.

```bash
# on the cluster login node
./setup_engiopt_remote.sh            # idempotent: reuse clone/venv, re-check pin
./setup_engiopt_remote.sh --force    # wipe and recreate clone + venv
./setup_engiopt_remote.sh --help     # full flag/env-var list
```

Defaults match the Settings UI (EngiOpt Path, Virtual Environment Path) and the pins in `pyproject.toml`. See the [HPC Integration guide](../docs/source/usage/hpc.md) for details.

---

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

**See [Paper Import Guide](../docs/source/paper_import_guide.md) for detailed documentation.**

---

### 1. Architecture Diagram Generator (`generate_architecture_diagram.py`)

**Purpose**: Generate visual architecture diagrams of the multi-agent system.

> **Note**: For converting topology-optimization arrays to STL, use the `convert_design_to_stl` chatbot tool in [src/tools/stl_export.py](../src/tools/stl_export.py) — it wraps xeltofab's `extrude_2d` and produces watertight meshes directly. The standalone 2D/3D heatmap-to-STL scripts that used to live here have been retired.

---

### Other scripts

The following scripts live in this directory but are not detailed above. Run each with `-h`/`--help` for usage. They are grouped by purpose:

**Diagrams & figures:**
- `generate_design_process_diagram.py` — design-process flow diagram
- `generate_deployment_diagram.py`, `generate_deployment_full_diagram.py`,
  `generate_deployment_simplified_diagram.py` — deployment topology diagrams
- `ahp_design_weights.py` — AHP weight computation for the design-quality scorer
- `ahp_training_code_weights.py` — AHP weight computation for the training-code composite (Eq. A5)

**Paper sync** (driven by `make sync-paper` / `make sync-paper-dry-run`):
- `sync_paper.py` — sync prompts into the JMD paper submodule; the config
  (`scripts/sync_config_jmd.yaml`) selects the target paper and prompt groups

**Paper import & MMORE management:**
- `upload_url_to_mmore.py` — upload a URL-hosted paper to the MMORE RAG service
- `smoke_url_upload.py` — operator smoke check for the URL upload path. Run by
  hand (`python scripts/smoke_url_upload.py`); its last check uploads a real
  document to whatever MMORE instance the environment points at, so it is
  deliberately not named `test_*` and is not part of the test suite
- `build_mmore_index.py` — builds/refreshes the index from
  `services/mmore/index_manifest.yaml`; backs `make mmore-index`,
  `mmore-index-eval` and `mmore-index-verify`. Full documentation:
  [rag_index.md](../docs/source/rag_index.md)

**Journal-extension analysis** (each produces a number or figure in the paper;
none is wired to a make target, so they are run by hand):
- `extract_novel_designs.py` — downloads a T6v2 trial's trained checkpoint from
  W&B, finds the agent-authored model class that strict-loads it, and renders the
  novel-design figure
- `harvest_trained_scripts.py` — pulls from Weave the exact per-trial T6v2 script
  behind each trained checkpoint, one `.py` per (model, seed) plus a CSV
  manifest. Produces the input set `portability_probe.py` consumes
- `portability_probe.py` — runs each harvested script twice, a control pass on
  its source problem and a real pass on a target problem, and classifies the
  outcome. Backs the cross-problem portability counts in the appendix
- `fix_message_counts.py` — one-off, idempotent database repair that recomputes
  `conversation.message_count` for rows written before the counting bug was
  fixed. Supports `--dry-run`; historical, not part of any workflow

---

## Requirements

All required dependencies (`xeltofab`, `trimesh`, `torch`, `wandb`, `engibench`, `engiopt`) are automatically installed with the project. See the main README for setup instructions.
