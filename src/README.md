# EngiAI - Code Structure

This document explains the modular structure of the EngiAI codebase.

## Directory Structure

```
src/
├── agents/                     # Multi-agent system implementations
│   ├── __init__.py
│   ├── base_agent.py           # Shared agent base class
│   ├── arxiv_agent.py          # ArXiv paper search
│   ├── cli_agent.py            # Local command execution (with confirmation)
│   ├── engineering_agent.py    # Topology optimization & STL export
│   ├── excalidraw_agent.py     # Whiteboard drawing via the canvas MCP server
│   ├── hpc_agent.py            # HPC/SLURM job management
│   ├── prusa_agent.py          # Prusa 3D printer control
│   ├── rag_agent.py            # Document Q&A via MMORE
│   ├── search_agent.py         # Web search (DuckDuckGo or Tavily)
│   └── supervisor_agent.py     # Supervisor routing to specialized agents
│
├── models/                     # Data models and state definitions
│   ├── __init__.py
│   └── state.py                # State schemas for agents
│
├── tools/                      # Custom tools for agents
│   ├── __init__.py
│   ├── algorithms.py           # Generative algorithm registry (AlgorithmId, SUPPORTED_ALGORITHMS)
│   ├── arxiv_tools.py          # ArXiv search tools
│   ├── cli.py                  # CLI tools
│   ├── connection.py           # SSH/HPC connection management
│   ├── mcp_client.py           # HTTP/SSE client for MCP servers (Prusa, canvas)
│   ├── mcp_tools.py            # Wraps MCP tools as LangChain tools
│   ├── engibench.py            # Engineering benchmarks (problem-agnostic)
│   ├── engiopt.py              # ML model training & optimization
│   ├── evaluate_cgan_mmd_only.py # MMD-only eval of the cgan_cnn_2d reference model
│   ├── evaluate_checkpoint.py  # CLI: one W&B checkpoint -> metrics CSV (baselines)
│   ├── functional_eval.py      # Functional eval of the agent's own sampler
│   ├── hpc.py                  # HPC cluster operations
│   ├── human_input.py          # Human-in-the-loop clarification
│   ├── job_monitor.py          # SLURM job monitoring & notifications
│   ├── mmd_eval.py             # MMD-only eval for training-code problems
│   ├── mmore_client.py         # MMORE RAG service HTTP client
│   ├── print_confirmation.py   # Human-in-the-loop gate for printer actions
│   ├── problem_conditions.py   # LLM parameters -> each problem's EngiBench config
│   ├── problems.py             # Problem registry (single source of truth)
│   ├── rag_tools.py            # RAG retrieval tools
│   ├── search.py               # Provider-neutral web search
│   ├── stl_export.py           # CAD file conversion to STL
│   ├── training_code_gen.py    # Local tools for training-code generation
│   ├── training_code_hpc.py    # Euler/SSH tools for training-code generation
│   └── web_crawler.py          # Web crawling for research
│
├── ui/                         # Web-based user interfaces (Streamlit)
│   ├── __init__.py
│   ├── README.md               # UI documentation
│   ├── activity.py             # Live activity panel (routing, tool calls)
│   ├── answer_ratings.py       # Thumbs-up/down totals by model and agent
│   ├── canvas_bridge.py        # Excalidraw canvas ↔ chat bridge
│   ├── canvas_sync.py          # Whiteboard scenes between canvas server and UI
│   ├── charts.py               # Convergence charts for an answer's optimizations
│   ├── chat.py                 # Chat view rendering
│   ├── chat_export.py          # Chat export to JSON, Markdown or PDF
│   ├── chat_management.py      # Conversation CRUD
│   ├── confirmation_handler.py # Human-in-the-loop confirmation UI
│   ├── database.py             # SQLite/PostgreSQL persistence helpers
│   ├── file_processing.py      # File upload handling
│   ├── home.py                 # Home page
│   ├── job_badges.py           # Status badges in the chat's job monitor
│   ├── media_display.py        # Image/STL rendering
│   ├── message_processing.py   # Message formatting
│   ├── pdf_export.py           # Export conversation to PDF
│   ├── settings.py             # Settings UI
│   ├── stl_view.py             # 3D viewer look (Settings and per-model popover)
│   ├── streaming.py            # Streaming response handlers
│   ├── streamlit_app.py        # Main Streamlit entry point
│   ├── voices.py               # Voice provider registry (ElevenLabs/OpenAI/Google)
│   └── wandb_report.py         # W&B report embedding
│
├── utils/                      # Utility functions
│   ├── __init__.py
│   ├── api_usage.py            # API usage monitoring / cost tracking
│   ├── input_rules.py          # Validation rules shared by server and Settings UI
│   ├── prompts.py              # System prompts for all agents
│   ├── response_recovery.py    # Local-model answer recovery (never replays tools)
│   ├── response_text.py        # Parser for the user-visible part of a reply
│   └── weave_integration.py    # Weave tracing utilities for benchmarking
│
├── checkpoint.py               # LangGraph checkpointer (PostgresSaver, else in-memory)
└── __init__.py
```

## Module Descriptions

### `agents/`
Contains agent implementations using LangGraph for workflow orchestration.

**Current agents:**
- **`SupervisorAgent`**: Main coordinator that routes conversations to specialized agents based on context
- **`EngineeringAgent`**: Handles engineering design, topology optimization, and STL export
- **`RAGAgent`**: Document Q&A over indexed papers via MMORE multimodal RAG
- **`ArXivAgent`**: Research paper search and analysis via the arXiv API
- **`SearchAgent`**: Performs web searches and retrieves technical information (DuckDuckGo by default; Tavily optional)
- **`HPCAgent`**: Manages HPC cluster operations, SLURM job submission, and monitoring
- **`CLIAgent`**: Runs local command-line commands (requires human confirmation)
- **`PrusaAgent`**: Controls Prusa 3D printers via Prusa Connect (MCP server)
- **`ExcalidrawAgent`**: Draws on the chat whiteboard via the canvas MCP server
- **`BaseAgent`**: Shared base class providing tool binding and state patterns —
  every agent above inherits its graph and node contract

**Architecture Pattern:**
The system uses a **supervisor-based multi-agent architecture**:
1. User sends message to `SupervisorAgent`
2. Supervisor analyzes the request and routes to appropriate specialized agent
3. Specialized agent uses its tools to complete the task
4. Results flow back through supervisor to user

### `tools/`
Contains LangChain tools that agents can use. Each tool is decorated with `@tool`.

**Current tools:**
- **`algorithms.py`**: Generative algorithm registry (`AlgorithmId`, `SUPPORTED_ALGORITHMS`)
- **`arxiv_tools.py`**: ArXiv paper search and metadata retrieval
- **`cli.py`**: CLI command execution
- **`connection.py`**: SSH connection management for remote HPC systems
- **`engibench.py`**: Engineering benchmark tools (problem-agnostic, works with any registered problem)
- **`engiopt.py`**: ML model training and optimization (GANs, CNNs) with W&B tracking
- **`hpc.py`**: HPC cluster operations (submit jobs, transfer files, run commands)
- **`human_input.py`**: Human-in-the-loop clarification requests
- **`job_monitor.py`**: SLURM job monitoring with status updates and notifications
- **`mmore_client.py`**: HTTP client for the MMORE multimodal RAG service
- **`problems.py`**: Problem registry (single source of truth for all supported problem types)
- **`rag_tools.py`**: Document retrieval and Q&A tools backed by MMORE
- **`search.py`**: Web search using keyless DuckDuckGo by default, with Tavily as an optional backend
- **`stl_export.py`**: Watertight STL generation from 2D (extruded) and 3D (meshed directly) designs (xeltofab marching-cubes backend)
- **`web_crawler.py`**: Web crawling for scientific article/content retrieval

#### Training-code generation

Five modules back the `training_code_*` benchmark, where the agent authors a
training script rather than calling a pre-built optimizer. Every tool below is
bound to **`HPCAgent`** — deliberately, so the whole run appears as one agent's
tool sequence rather than a trace fragmented across two agents.

- **`training_code_gen.py`**: local authoring and gating. `write_training_script`
  saves the agent's code verbatim to a uniquely timestamped file under
  `outputs/training_scripts/` (never overwriting a previous attempt) and rejects
  obvious placeholders; `validate_training_script` is the gate before any cluster
  time is spent — syntax, cross-file contracts, a forward pass, and a local
  one-epoch dry run against the real dataset.
- **`training_code_hpc.py`**: the cluster half. `generate_training_slurm` uploads
  the script and writes the job file, `validate_slurm_script` checks it,
  `dryrun_training_script` runs a one-epoch job on SLURM, and
  `diagnose_job_failure` is the recovery path.
- **`functional_eval.py`**: scores a model through the agent's *own* `sample()`
  adapter instead of the reference interface, so a model that works but does not
  match the reference architecture is still measurable. This is what the
  `*-func` and `t6v2` tiers use.
- **`mmd_eval.py`** / **`evaluate_cgan_mmd_only.py`**: MMD-only evaluation for
  the training-code problems and for the `cgan_cnn_2d` reference model
  respectively — the distribution comparison behind the graded `model_quality`
  term.

The canonical order is *write → validate → generate SLURM → validate SLURM →
dryrun → submit → monitor → evaluate*, with `diagnose_job_failure` on failure.
Note two different things share the word "dryrun": `validate_training_script`
runs a **local** one-epoch subprocess with no SSH, while `dryrun_training_script`
submits a **one-epoch SLURM job**. Submission itself uses the generic
`submit_slurm_job` from `hpc.py`; there is no training-code-specific submit tool.

### `models/`
Defines state schemas and custom types used throughout the application.

### `ui/`
Web-based user interfaces for interacting with the agent system.

**Current UIs:**
- `streamlit_app.py`: Main Streamlit chat interface entry point. The UI package is composed of focused modules:
  - `chat.py`, `chat_management.py`, `message_processing.py`, `streaming.py` — chat view, history, streaming
  - `home.py`, `settings.py` — home page and settings UI
  - `canvas_bridge.py` — Excalidraw canvas integration
  - `confirmation_handler.py` — human-in-the-loop tool-call confirmation
  - `database.py` — SQLite/PostgreSQL persistence helpers
  - `file_processing.py`, `media_display.py`, `pdf_export.py` — uploads, STL/image rendering, PDF export
  - `voices.py` — voice provider registry for speech-to-text and text-to-speech (ElevenLabs / OpenAI / Google Gemini)
  - `wandb_report.py` — W&B training report embedding

**Running the UI:**
```bash
# Option 1: Using Makefile (recommended)
make run-ui

# Option 2: Direct streamlit command
streamlit run src/ui/streamlit_app.py
```

### `utils/`
Utility functions and constants.

**Current utilities:**
- `prompts.py`: System prompts for different agents
- `api_usage.py`: API usage monitoring and cost tracking
- `weave_integration.py`: Weave tracing utilities for LLM benchmarking

## Usage

### Running the Application

**Primary Interface:**
```bash
# Run Streamlit web UI
make run-ui

# Or directly with streamlit
streamlit run src/ui/streamlit_app.py
```

### Web UI Features
The Streamlit interface (`src/ui/streamlit_app.py`) provides:
- **Chat Interface**: Conversational interaction with the multi-agent system
- **W&B Reports**: View training reports and experiment tracking
- **3D Viewer**: Visualize generated STL files directly in browser
- **Session Management**: Track current model and conversation history

## Best Practices

1. **Modular tools** - One focused tool per file
2. **Specialized agents** - Each agent handles a specific domain
3. **Type hints** - Use everywhere for better IDE support
4. **Comprehensive docstrings** - Include Args, Returns, Examples
5. **Configuration via .env** - Never hardcode credentials
6. **Test your changes** - Add tests in `tests/` mirroring structure
7. **Update documentation** - Keep this README current

## Adding New Engineering Problems

The system uses a **unified problem registry** that makes adding new problems straightforward:

**To add a new problem type:**

Both edits are in `src/tools/problems.py`.

1. **Update the DesignProblemId type**:
   ```python
   DesignProblemId = Literal[
       "beams2d",
       "photonics2d",
       "thermoelastic2d",
       "beams3d",
       "thermoelastic3d",
       "newproblem",
   ]
   ```

2. **Add the engibench import path to `_PROBLEM_IMPORTS`**:
   ```python
   _PROBLEM_IMPORTS: dict[str, tuple[str, str]] = {
       "beams2d": ("engibench.problems.beams2d.v1", "Beams2D"),
       "photonics2d": ("engibench.problems.photonics2d.v1", "Photonics2D"),
       "thermoelastic2d": ("engibench.problems.thermoelastic2d.v0", "ThermoElastic2D"),
       "beams3d": ("engibench.problems.beams3d.v0", "Beams3D"),
       "thermoelastic3d": ("engibench.problems.thermoelastic3d.v0", "ThermoElastic3D"),
       "newproblem": ("engibench.problems.yours.v0", "NewProblemClass"),
   }
   ```

   Module path and class name as **strings** — the classes are resolved on
   first lookup. Adding a top-level `from engibench import ...` here would put
   ~2 s back onto every agent and Streamlit start; `tests/test_tools/
   test_import_cost.py` fails if it happens.

Add it to `ProblemId` as well only once EngiOpt supports it: that list also
gates model download, sampling, training and evaluation, which need training
templates and committed baselines for the problem.

**That's it!** The system automatically:
- ✅ Enables the problem in the design tools (`engibench.py`)
- ✅ Updates documentation in all agent prompts
- ✅ Extracts objectives dynamically from `problem.objectives`
- ✅ Handles visualization and constraints

A problem that names a shared parameter differently, or has array conditions,
also needs an edit in `src/tools/problem_conditions.py`; see the
[contributing guide](../docs/source/contributing.md).

No need to modify `engibench.py`, `engiopt.py`, or `prompts.py` - they adapt automatically!

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test modules
pytest tests/test_agents/
pytest tests/test_tools/test_engibench.py
pytest tests/test_ui/

# Type checking
mypy src/

# Linting
ruff check src/
```

## Configuration

The system uses environment variables for configuration. Copy `.env.example` to `.env` and configure:

```bash
# API keys: one LLM key for the cloud provider in use, none for ollama: models
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=your-google-api-key
# TAVILY_API_KEY=tvly-...  # only with SEARCH_PROVIDER=tavily (search defaults to keyless DuckDuckGo)
WANDB_API_KEY=...

# Model Selection
LLM_MODEL=openai:gpt-4.1  # or google_genai:gemini-2.5-flash, ollama:llama3

# HPC Configuration
HPC_HOST_ALIAS=euler
HPC_HOSTNAME=euler.ethz.ch
HPC_USERNAME=your_username

# W&B Integration
WANDB_REPORT_URL=https://wandb.ai/your-project/...
WANDB_ENTITY=your-username
```
