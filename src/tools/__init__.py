"""
Tools module for EngiAI.

This module contains all custom tools that can be used by agents.
"""

from src.tools.arxiv_tools import (
    create_arxiv_tools,
    get_arxiv_paper,
    search_arxiv,
)
from src.tools.engibench import (
    create_problem,
    optimize_design,
    render_design,
    simulate_design,
)
from src.tools.engiopt import (
    download_wandb_model,
    load_wandb_model,
    sample_designs_from_model,
)
from src.tools.mmore_client import (
    MMOREClient,
    MMOREDuplicateFileError,
    MMOREIndexingError,
    MMOREIndexingTimeoutError,
    get_mmore_progress_callback,
    set_mmore_progress_callback,
)
from src.tools.rag_tools import create_rag_tools
from src.tools.search import create_search_tool
from src.tools.stl_export import convert_design_to_stl

# Intentionally NOT re-exported: get_dataset_info and get_problem_details
# (src.tools.engibench) and list_available_algorithms (src.tools.engiopt).
#
# This narrows the package's public surface only. It does NOT disable the
# tools: engineering_agent.py imports all three straight from the submodules
# (:11-25) and binds them in EngineeringAgent._create_tools (:64, :65, :72), so the
# agent offers them exactly like the rest. Earlier comments here claimed they
# were "disabled to reduce LLM context", which was wrong in a way worth being
# explicit about -- acting on it by unbinding them in the agent would change
# the agent's tool set and therefore every reported benchmark number.

# Intentionally NOT re-exported: src.tools.training_code_gen
# (write_training_script, validate_training_script). Its module imports the
# benchmark's contract_validator -- a deliberate src -> benchmarks dependency --
# and this package __init__ is on the startup path of agents that have nothing
# to do with training-code generation (rag_agent and arxiv_agent both do
# `from src.tools import MMOREClient`). Re-exporting here would drag benchmark
# code (and torch) into their import graph. The training-code agent imports the
# names straight from the training_code_gen submodule instead -- the same
# pattern engineering_agent already uses for the stl_export / engiopt tools.

__all__ = [
    "MMOREClient",
    "MMOREDuplicateFileError",
    "MMOREIndexingError",
    "MMOREIndexingTimeoutError",
    "convert_design_to_stl",
    "create_arxiv_tools",
    "create_problem",
    "create_rag_tools",
    "create_search_tool",
    "download_wandb_model",
    "get_arxiv_paper",
    "get_mmore_progress_callback",
    "load_wandb_model",
    "optimize_design",
    "render_design",
    "sample_designs_from_model",
    "search_arxiv",
    "set_mmore_progress_callback",
    "simulate_design",
]
