"""
Unified agent evaluation script for benchmarking across different problem types.

This script uses Weave's evaluation framework to track and visualize agent performance
on engineering design tasks across multiple problem types and LLM models.

Usage:
    python evaluate_agent.py --problem beams2d --model gpt-4o --samples 5
Reference: https://docs.wandb.ai/weave/guides/core-types/evaluations
"""

# Suppress Pydantic warnings BEFORE any imports that might trigger them
import warnings

warnings.filterwarnings(
    "ignore",
    message=".*'repr' attribute.*Field.*",
)
warnings.filterwarnings(
    "ignore",
    message=".*'frozen' attribute.*Field.*",
)

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import uuid  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypedDict  # noqa: E402

import weave  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402

# Suppress Weave serialization warnings (non-critical, caused by ModelMetaclass in LangChain)
logging.getLogger("langchain_core.callbacks.manager").setLevel(logging.ERROR)

# Set SKIP_MCP to avoid Prusa MCP server connection issues during evaluation
os.environ["SKIP_MCP"] = "true"
# Suppress UI-only prompt sections (suggested_prompts) during evaluation
os.environ["EVAL_MODE"] = "true"

# Note: SKIP_MMORE is now controlled by the --mmore / --no-mmore CLI flag

# Add project root and services to path to import src and prusa_mcp_server modules
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "services"))

# Results directory structure:
# benchmarks/evaluations/results/models/{model_name}/{problem}/{prompt_style}/{rag_status}/
# where rag_status is "rag" (--mmore), "no_rag" (--no-mmore), or "empty_rag" (--empty-rag)
# EVAL_RESULTS_BASE_DIR overrides the root so a throwaway / smoke run can land its
# results (and the evaluate_model CSVs via EVAL_RESULTS_DIR) somewhere isolated
# instead of overwriting a real grid cell. Unset -> the canonical location.
RESULTS_BASE_DIR = Path(
    os.getenv("EVAL_RESULTS_BASE_DIR", "benchmarks/evaluations/results/models")
)


def _get_rag_dir(rag_mode: str) -> str:
    """Return the RAG subdirectory name based on the rag mode.

    Args:
        rag_mode: One of "rag", "no_rag", or "empty_rag".
    """
    return rag_mode


# Import output quality scorers
from benchmarks.evaluations.scripted_workflow import (  # noqa: E402
    SCRIPTED_MODEL_NAME,
    SCRIPTED_PROBLEMS,
    ScriptedWorkflowModel,
)
from benchmarks.evaluations.single_agent import (  # noqa: E402
    SINGLE_AGENT_PROBLEMS,
    SingleAgent,
)
from benchmarks.problems.training_code_beams2d.generate_prompts import (  # noqa: E402
    DEFAULT_ALGORITHM as TRAINING_CODE_DEFAULT_ALGORITHM,
)
from benchmarks.problems.training_code_beams2d.generate_prompts import (  # noqa: E402
    TRAINING_CODE_STYLES,
)

# Imported for its import-time side effect, not for a name: contract_validator
# raises RuntimeError if PROBLEM_MANIFEST or ALGORITHM_MANIFEST is missing its
# default entry, which is how a degraded engibench install is caught before a
# run starts rather than part-way through scoring. src.tools.training_code_gen
# used to pull this in transitively; it now imports benchmarks.shared lazily so
# that the Streamlit app does not pay for it, which left the harness -- the one
# place that actually wants the check -- without it.
from benchmarks.shared import contract_validator  # noqa: E402, F401
from benchmarks.shared.problem_registry import PROBLEMS, list_problems  # noqa: E402
from benchmarks.shared.scorers import (  # noqa: E402
    score_hpc_workflow,
    score_output_quality,
    score_rag_evaluation,
    score_task_completion,
    score_tool_use,
    score_training_code,
)

# The baseline preflight probes with the SCORER's own lookup so the two cannot
# disagree about what "has a committed baseline" means.
from benchmarks.shared.scorers.training_code_scorer import (  # noqa: E402
    baseline_mmd,
)
from config import config, get_setting_from_db  # noqa: E402
from src.agents.supervisor_agent import SupervisorAgent  # noqa: E402
from src.models.state import MessagesState  # noqa: E402
from src.tools.algorithms import ALGORITHM_IDS  # noqa: E402
from src.tools.engibench import clear_session_state, set_session_id  # noqa: E402
from src.tools.hpc import (  # noqa: E402
    cancel_session_jobs,
    reset_submit_count,
    set_submit_budget,
)
from src.tools.mmd_eval import MMD_ONLY_ENV_VAR  # noqa: E402
from src.tools.problems import PROBLEM_ID_ENV_VAR  # noqa: E402
from src.utils.weave_integration import init_weave  # noqa: E402

# ``TRAINING_CODE_DEFAULT_ALGORITHM`` is imported above as an alias of
# generate_prompts.DEFAULT_ALGORITHM -- the value ``--algorithm`` falls back to when
# unspecified. Every algorithm embeds its name in the prompt filename and gets its
# own results subtree (model/problem/<algorithm>/style/rag), so cgan_cnn_2d and
# diffusion_2d_cond stay symmetric; this only selects the default.

# Problems whose per-design engibench simulation is too expensive to run in the
# eval (photonics2d: optimize() is a 200-step FDFD solve, ~80 min for 50 designs).
# For these the harness sets TRAINING_CODE_MMD_ONLY so the baseline + grid eval
# compute mmd/dpp directly and skip the solve; model_quality (mmd-based) is
# unchanged. hpc_train_photonics2d needs it too: its evaluate_model step runs the
# same photonics eval, which cannot finish inside evaluate_model's 30-min
# subprocess timeout. beams2d is absent -> it keeps the full engiopt metric oracle.
_MMD_ONLY_PROBLEMS = frozenset({"training_code_photonics2d", "hpc_train_photonics2d"})


def _algorithm_path_parts(problem: str, algorithm: str) -> list[str]:
    """Results-path segment naming the training-code algorithm.

    ``[algorithm]`` for every training-code algorithm, so each lands in its own
    ``model/problem/<algorithm>/style/rag`` subtree — ``cgan_cnn_2d`` and
    ``diffusion_2d_cond`` are symmetric (mirroring how ``hpc_train_beams2d``
    separates algorithms into their own folders). Empty for non-training-code
    problems, which keep the flat ``model/problem/style/rag`` layout.
    """
    if problem.startswith("training_code_"):
        return [algorithm]
    return []


def _resolve_training_code_prompt_file(
    prompt_file: str, problem: str, algorithm: str, prompt_style: str
) -> str:
    """Insert the algorithm segment into a training-code prompt filename.

    Every training-code algorithm gets ``_{algorithm}`` inserted just before the
    style (matching ``generate_prompts._output_filename``), so ``cgan_cnn_2d`` and
    ``diffusion_2d_cond`` are named symmetrically. No-op for other problems.
    """
    if not problem.startswith("training_code_"):
        return prompt_file
    return prompt_file.replace(
        f"_{prompt_style}.json", f"_{algorithm}_{prompt_style}.json"
    )


def _preflight_baseline_coverage(
    problem: str, prompts: list[dict[str, Any]], n_eval: int
) -> bool:
    """Every ``(problem, algorithm, seed)`` about to run must have a committed baseline.

    ``model_quality`` is 0.55 of the composite and is graded as
    ``baseline_mmd / agent_mmd``. Without a committed baseline for a cell the trial
    is UNSCORABLE -- a null score, and a null composite with it. That is the correct
    outcome (see ``_model_quality``), but discovering it *after* a grid has burned
    GPU hours is not: the whole run yields no quality numbers.

    So the check runs here, before any agent starts, and probes with the scorer's own
    ``baseline_mmd``. Reusing that function rather than re-implementing a
    file-exists test is the point -- preflight and scorer then cannot disagree about
    what "has a baseline" means, including its rejection of unreadable files and
    non-positive MMDs.

    Returns ``True`` if the run may proceed.
    """
    if not problem.startswith("training_code_"):
        return True

    # Resolve (algorithm, seed) EXACTLY as score_training_code does -- dict.get
    # with the metadata value as the default, NOT `or CLI-value`. The difference
    # is not cosmetic: the eval metadata never carries `algorithm`, so for a
    # prompt file whose conditions omit it the scorer resolves None and marks
    # every trial unscorable. A preflight that substituted the CLI --algorithm
    # here would find the baseline, green-light the grid, and let through the one
    # failure it exists to prevent. Today's generators always stamp
    # conditions.algorithm, so this is latent -- which is exactly when a
    # divergence is worth removing.
    cells = sorted(
        {
            (
                (p.get("conditions") or {}).get("algorithm", None),
                (p.get("conditions") or {}).get("seed", None),
            )
            for p in prompts[:n_eval]
        },
        # Sort by string: a seed is not guaranteed numeric, and _baseline_mmd
        # tolerates a non-numeric one by returning None. Calling int() here would
        # turn that into a traceback instead of the message below.
        key=lambda c: (str(c[0]), str(c[1])),
    )
    missing = [(a, s) for a, s in cells if baseline_mmd(problem, a, s) is None]

    print(f"🔍 Baseline coverage: {len(cells) - len(missing)}/{len(cells)} cells")
    if not missing:
        return True

    print("❌ Preflight failed — no committed baseline for:")
    for algo, seed in missing:
        # A None algorithm/seed has no actionable path to print -- say what is
        # actually wrong instead of inviting a hunt for `..._seedNone_metrics.csv`.
        if algo is None or seed is None:
            absent = " and ".join(
                n for n, v in (("algorithm", algo), ("seed", seed)) if v is None
            )
            print(
                f"    • {problem}: a prompt is missing conditions.{absent}, so no "
                "baseline can be resolved for it. Regenerate the prompts."
            )
            continue
        print(
            f"    • {problem} / {algo} / seed {seed}"
            f"  (expected benchmarks/problems/{problem}/data/baseline/"
            f"{algo}_seed{seed}_metrics.csv)"
        )
    print("    Every trial in those cells would score UNSCORABLE on model_quality,")
    print("    taking training_code_score with it. Commit the baselines first.")
    print("    (bypass with --skip-preflight; set ENGIAI_ALLOW_UNGRADED_QUALITY=1")
    print("     to additionally restore the old ungraded 1.0 — smoke runs only)")
    return False


def _prompts_record_dataset_rows(
    problem: str, dataset_name: str, prompts: list[dict[str, Any]], n_eval: int
) -> bool:
    """Every design prompt about to run must name the dataset row it was built from.

    The output-quality scorer compares the agent's design with that row, and
    refuses a prompt without one: ``example_id`` is only the prompt's position,
    and reading the dataset there compared designs with another prompt's
    reference (fixed for the stored trials by #601). A prompt file generated
    before the row was recorded would score every trial 0 on design quality,
    so it is refused here, before any agent runs. Problems without a dataset
    have no reference design and are not checked.

    Returns ``True`` if the run may proceed.
    """
    if not dataset_name:
        return True
    missing = sum(1 for p in prompts[:n_eval] if p.get("dataset_row") is None)
    if not missing:
        return True
    print(
        f"❌ {missing} of {min(n_eval, len(prompts))} prompts name no dataset_row, "
        "so their designs cannot be scored against the right reference."
    )
    print(
        "    The prompt file predates it. Regenerate it with "
        f"benchmarks/problems/{problem}/generate_prompts.py: the same seed draws "
        "the same rows and parameters."
    )
    return False


def _preflight_training_run(model_name: str) -> bool:
    """Fail-fast credential / wandb-routing checks for training-code + HPC runs.

    These runs bake the LOCAL ``WANDB_API_KEY`` / ``HF_TOKEN`` into the submitted
    SLURM script (``src/tools/engiopt.py``) and afterwards download the trained
    artifact locally with ``evaluate_model``. None of these preconditions error
    loudly when missing — instead the cluster job can't authenticate, no artifact
    is uploaded, and ``model_quality`` (0.55 of the composite) silently reads 0.0
    on *every* trial. Surfacing them here stops a whole grid from quietly scoring
    against nothing.

    Returns ``True`` if the run may proceed, ``False`` if a hard precondition is
    missing (caller should abort).
    """
    errors: list[str] = []
    warns: list[str] = []

    # 1. LLM API key for the selected provider.
    provider = model_name.split(":", 1)[0] if ":" in model_name else ""
    if provider == "openai" and not config.openai_api_key:
        errors.append("OPENAI_API_KEY is empty (required for openai:* models).")
    elif provider in ("google_genai", "google", "gemini") and not config.google_api_key:
        errors.append("GOOGLE_API_KEY is empty (required for google_genai:* models).")

    # 2 + 3. Credentials baked into the SLURM script from the LOCAL env at submit
    # time — empty here means the cluster job can't authenticate.
    if not os.getenv("WANDB_API_KEY"):
        errors.append(
            "WANDB_API_KEY is empty — the SLURM job can't authenticate to wandb, so "
            "no model artifact is uploaded and model_quality reads 0.0 every trial."
        )
    if not os.getenv("HF_TOKEN"):
        errors.append(
            "HF_TOKEN is empty — engibench dataset download on the cluster will fail."
        )

    # 4. wandb entity: the SLURM job uploads the trained artifact and
    # ``evaluate_model`` downloads it locally; both resolve the entity from
    # WANDB_ENTITY (the job via the exported ``slurm_wandb_entity``), so it must be
    # set or the download can't locate the run.
    #
    # The *project* deliberately gets no check: training pins
    # ``wandb.init(project=args.wandb_project)`` with ``wandb_project="engiopt"`` and
    # the run command passes no ``--wandb-project``, while ``evaluate_model`` defaults
    # ``wandb_project="engiopt"`` — so both ends are hardcoded to the same project. The
    # ``slurm_wandb_project`` setting only sets an exported ``WANDB_PROJECT`` that the
    # explicit ``init(project=...)`` arg ignores, so it can't actually create a
    # mismatch. (Comparing it on both sides would just compare it to itself.)
    try:
        entity = get_setting_from_db(
            "slurm_wandb_entity", os.getenv("WANDB_ENTITY", "")
        )
    except Exception as exc:  # pragma: no cover - settings DB is optional
        entity = os.getenv("WANDB_ENTITY", "")
        warns.append(f"Could not read wandb settings DB ({exc}); used env fallback.")

    if not entity:
        errors.append(
            "wandb entity is empty (set WANDB_ENTITY or the slurm_wandb_entity setting) "
            "— evaluate_model won't know which entity to download the artifact from."
        )

    print("🔒 Preflight (training-run credentials + wandb routing):")
    print(f"    model provider: {provider or '(none)'}")
    print(f"    wandb entity:   {entity or '(EMPTY)'}")
    print("    wandb project:  engiopt (fixed — training + evaluate_model both pin it)")
    print(f"    WANDB_API_KEY:  {'set' if os.getenv('WANDB_API_KEY') else 'MISSING'}")
    print(f"    HF_TOKEN:       {'set' if os.getenv('HF_TOKEN') else 'MISSING'}")
    for w in warns:
        print(f"    ⚠️  {w}")
    if errors:
        print("❌ Preflight failed — fix before launching a grid:")
        for e in errors:
            print(f"    • {e}")
        print("    (bypass with --skip-preflight if you know what you're doing)")
        return False
    print("✅ Preflight passed.")
    return True


class ProblemConfig(TypedDict):
    """Configuration for a problem type."""

    dataset_name: str
    prompt_file: str


# Problem-specific configurations
# NOTE: The --scorers flag controls which metrics are computed during evaluation:
# - "output_quality": Per-design metrics (IoU, pixel accuracy, constraints, objectives)
# - "all": output_quality + task_completion + tool_use (comprehensive per-design metrics)
# - "task_completion": Check if render_design tool was called successfully
# - "tool_use": Tool efficiency and sequence correctness
# Global metrics (MMD, DPP, RVC, IOG, COG, FOG) are computed offline by compute_global_metrics.py
# Build PROBLEM_CONFIGS from the central problem registry to avoid duplication
PROBLEM_CONFIGS: dict[str, ProblemConfig] = {
    name: {
        "dataset_name": problem.dataset_name,
        "prompt_file": problem.prompt_file_template.replace(
            "{problem}", name
        ),  # Replace placeholder
    }
    for name, problem in PROBLEMS.items()
}

# Configure logger for this module
logger = logging.getLogger(__name__)


def build_predict_output(
    messages: list[Any],
    *,
    model_name: str,
    temperature: float,
    llm_seed: int | None,
    response_override: str | None = None,
) -> dict[str, Any]:
    """Assemble the predict() result dict from a message history.

    Shared by the normal path and the recursion-limit salvage path so a
    churned-out trial is still scored, not dropped. ``response_override`` supplies
    the response text when there is no clean final AI message (salvage).
    """
    final_message = messages[-1] if messages else None

    # Extract the final response text from messages.
    response_content: str
    if response_override is not None:
        response_content = response_override
    elif final_message is not None:
        content = final_message.content
        # content can be None, a list of content blocks, or a str; normalise
        if content is None:
            response_content = ""
        elif isinstance(content, list):
            response_content = " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
        else:
            response_content = content
    else:
        response_content = ""

    # Extract tool calls (debug info + downstream design/param extraction).
    tool_calls_info = [
        {
            "name": tool_call.get("name", "unknown"),
            "args": tool_call.get("args", {}),
        }
        for msg in messages
        if hasattr(msg, "tool_calls") and msg.tool_calls
        for tool_call in msg.tool_calls
    ]

    # Log optimize_design calls to see what config is being passed.
    for tc in tool_calls_info:
        if tc["name"] == "optimize_design":
            args = tc["args"]
            # Check for config: either problem_config dict or flat parameters
            problem_config = args.get("problem_config", None)
            # Flat config params (LLM may use aliases)
            flat_config_keys = {
                "volume_fraction",
                "volfrac",
                "force_distribution",
                "forcedist",
                "rmin",
                "lambda1",
                "lambda2",
                "blur_radius",
                "weight",
            }
            has_flat_params = any(args.get(k) is not None for k in flat_config_keys)

            logger.debug(
                "optimize_design called with problem_config=%s, flat_params=%s",
                problem_config,
                {k: args.get(k) for k in flat_config_keys if args.get(k) is not None},
            )
            if problem_config is None and not has_flat_params:
                logger.warning(
                    "NO CONFIG - agent is not passing configuration parameters!"
                )

    # On the salvage path there is no real agent response, so report length 0 --
    # the synthetic marker would otherwise read like a tiny genuine reply.
    response_length = 0 if response_override is not None else len(response_content)

    return {
        "response": response_content,
        "model": model_name,
        "temperature": temperature,
        "llm_seed": llm_seed,
        "response_length": response_length,
        "agent_type": getattr(final_message, "name", "unknown"),
        # Full message history for design extraction
        "messages": messages,
        "tool_calls_info": tool_calls_info,  # Debug info
    }


class EngineeringAgent(weave.Model):
    """Weave Model wrapper for the multi-agent supervisor system.

    ``agent_config="single"`` runs the single-agent baseline instead
    (``single_agent.py``) through the same trial handling: session state, step
    limit, salvage and job cleanup.
    """

    model_name: str
    temperature: float = 0.7
    llm_seed: int | None = None
    problem_type: str = "beams2d"
    rag_read_only: bool = False
    agent_config: str = "supervisor"

    @weave.op()
    def predict(self, prompt: str) -> dict[str, Any]:
        """
        Generate a response to an engineering design prompt using the multi-agent system.

        Args:
            prompt: User prompt for engineering design

        Returns:
            Dictionary with response and metadata
        """
        # Generate unique thread_id for this evaluation
        thread_id = f"eval_{uuid.uuid4().hex[:8]}"

        # Set session ID for state isolation - prevents data corruption in batch evaluations
        set_session_id(thread_id)
        # Fresh per-trial submission budget (no-op unless a budget was set).
        reset_submit_count(thread_id)

        try:
            # Initialize the supervisor (or the single agent) with the configured model
            system_class = (
                SingleAgent if self.agent_config == "single" else SupervisorAgent
            )
            supervisor = system_class(
                model_name=self.model_name,
                temperature=self.temperature,
                seed=self.llm_seed,
                rag_read_only=self.rag_read_only,
            )

            # Convert prompt to message format
            state = MessagesState(messages=[HumanMessage(content=prompt)])

            # Set recursion_limit to prevent infinite loops (e.g., models repeatedly
            # calling ask_human_for_clarification without stopping).
            # HPC training workflows need a higher limit due to multi-agent routing
            # and long monitoring tool calls.
            recursion_limit = (
                200
                if self.problem_type.startswith(("hpc_train_", "training_code_"))
                else 50
            )
            config_dict = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": recursion_limit,
            }

            # Invoke the supervisor agent. A training_code_* trial can exhaust its
            # agent loop (LangGraph recursion_limit) while self-correcting; rather than
            # drop the whole trial, salvage the partial conversation from the
            # checkpointer so the scorer still records it (typically as a failure).
            try:
                result = supervisor.invoke(state, config_dict)
                result_messages = list(result["messages"])
                response_override: str | None = None
            except GraphRecursionError:
                logger.warning(
                    "Trial %s hit the recursion limit (%d); salvaging partial trace "
                    "for scoring instead of dropping the trial.",
                    thread_id,
                    recursion_limit,
                )
                result_messages = self._salvage_messages(supervisor, config_dict)
                response_override = "[recursion limit reached]"

            return self._build_predict_output(
                result_messages, response_override=response_override
            )
        finally:
            # Cancel any in-flight SLURM jobs this trial submitted BEFORE clearing the
            # recorded ids, so a dead/aborted trial leaves no orphans on the cluster.
            cancel_session_jobs(thread_id)
            # Clean up session state to prevent memory leaks in batch evaluations
            clear_session_state(thread_id)
            reset_submit_count(thread_id)

    def _salvage_messages(
        self, supervisor: SupervisorAgent | SingleAgent, config_dict: dict[str, Any]
    ) -> list[Any]:
        """Best-effort recovery of a trial's messages after a recursion-limit abort.

        The agent graph is compiled with a checkpointer, so the accumulated state is
        still readable via ``get_state(thread_id)`` even though ``invoke()`` raised.
        Returns an empty list if the snapshot is unavailable -- the trial is then
        scored on an empty trace (a failure), still better than dropping it entirely.
        """
        try:
            snapshot = supervisor.graph.get_state(config_dict)
            return list(snapshot.values.get("messages", []))
        except Exception:  # salvage must never raise
            logger.warning(
                "Failed to salvage messages from checkpointer", exc_info=True
            )
            return []

    def _build_predict_output(
        self, messages: list[Any], response_override: str | None = None
    ) -> dict[str, Any]:
        """Assemble the predict() result dict from a message history."""
        return build_predict_output(
            messages,
            model_name=self.model_name,
            temperature=self.temperature,
            llm_seed=self.llm_seed,
            response_override=response_override,
        )


def prepare_evaluation_dataset(
    prompts: list[dict[str, Any]],
    sample_size: int,
    eval_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Prepare prompts for Weave evaluation format.

    Args:
        prompts: List of prompt dictionaries
        sample_size: Number of samples to include
        eval_metadata: Evaluation metadata dict containing:
            - problem_type: Type of problem being evaluated
            - dataset_name: Name of the HuggingFace dataset for ground truth
            - seed: Optional seed to use for all prompts in this evaluation (optimization seed)
            - prompt_style: Style of prompt (full, natural, workflow-random, ...)
            - mmore_enabled: Whether MMORE RAG system is enabled
            - model_name: LLM model used for evaluation
            - temperature: Model temperature setting
            - llm_seed: LLM random seed for reproducibility

    Returns:
        List of evaluation examples in Weave format
    """
    seed = eval_metadata.get("seed")
    eval_dataset = []

    for i, prompt_data in enumerate(prompts[:sample_size]):
        prompt = prompt_data["prompt"]

        # Add seed instruction for dataset-sampled problems (beams2d, etc.).
        # Skip for fixed-prompt problems (HPC, RAG) — seeds are either
        # embedded in the prompt or irrelevant, and appending a global seed
        # creates contradictions.
        dataset_name = eval_metadata.get("dataset_name", "")
        if seed is not None and dataset_name:
            prompt = f"{prompt}\n\nIMPORTANT: Use seed={seed} when calling tools."

        eval_dataset.append(
            {
                "prompt": prompt,
                "conditions": prompt_data["conditions"],
                "metadata": {
                    **prompt_data.get("metadata", {}),
                    "example_id": prompt_data.get("example_id", i),
                    # The row the scorer compares the design with. Only
                    # design prompts have one; adding a None to the others
                    # would change their metadata and republish their Weave
                    # datasets for nothing.
                    **(
                        {"dataset_row": prompt_data["dataset_row"]}
                        if "dataset_row" in prompt_data
                        else {}
                    ),
                    "dataset_split": prompt_data.get("dataset_split", "test"),
                    **eval_metadata,  # Include all evaluation metadata
                    # Efficiency scoring: optimal tool call info
                    # Default assumes optimize → simulate → render sequence
                    "optimal_call_count": prompt_data.get("optimal_call_count", 3),
                    "optimal_tool_calls": prompt_data.get(
                        "optimal_tool_calls",
                        [
                            {"name": "optimize_design", "count": 1},
                            {"name": "simulate_design", "count": 1},
                            {"name": "render_design", "count": 1},
                        ],
                    ),
                    # STL parameter validation for workflow-random prompts
                    "stl_expected_params": prompt_data.get("stl_expected_params"),
                },
                "target": prompt_data.get("target", {}),
            }
        )

    return eval_dataset


AGENT_CONFIGS = ("supervisor", "single", "scripted")


def resolve_model_name(args: argparse.Namespace) -> str:
    """The model name a run is recorded under, which also names its results folder."""
    if getattr(args, "agent_config", "supervisor") == "scripted":
        return SCRIPTED_MODEL_NAME
    return args.model or config.llm_model


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate engineering agent on design tasks"
    )
    parser.add_argument(
        "--problem",
        type=str,
        default="beams2d",
        choices=list_problems(),
        help="Problem type to evaluate",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model to use (defaults to config.llm_model)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="Number of samples to evaluate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Model temperature (defaults to config.llm_temperature)",
    )
    parser.add_argument(
        "--llm-seed",
        type=int,
        default=None,
        help="LLM random seed for model reproducibility (defaults to config.llm_seed)",
    )
    parser.add_argument(
        "--scorers",
        type=str,
        default="all",
        choices=["output_quality", "task_completion", "tool_use", "all"],
        help=(
            "Metrics to compute: "
            "'output_quality' (per-design metrics only), "
            "'task_completion' (check if render_design tool was called successfully), "
            "'tool_use' (compute tool use efficiency and sequence correctness)"
            "'all' (output_quality + task_completion + tool_use for comprehensive metrics), "
        ),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to use for prompts (default: test)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for optimization (e.g., 1, 2, 3). Run multiple times with different seeds to collect statistics.",
    )
    parser.add_argument(
        "--run",
        type=int,
        default=None,
        help="Run number for repeated evaluations (e.g., 1, 2, 3). Uses a fixed optimization seed across all runs. Combine with --seed to override the default optimization seed.",
    )
    parser.add_argument(
        "--prompt-style",
        type=str,
        default="full",
        choices=[
            "full",
            "natural",
            "workflow-random",
            "workflow-derived-params",
            "workflow-distractor",
            "workflow-conditional",
            "workflow-multi-export",
            "rag-eval",
            "hpc-train-cgan",
            "hpc-train-diff",
            "hpc-train-natural-cgan",
            "hpc-train-natural-diff",
            # training_code_beams2d tier x verbosity (incl. the *-func tiers),
            # derived from generate_prompts so new styles auto-wire in.
            *TRAINING_CODE_STYLES,
        ],
        help="Prompt style to use (default: full). Determines optimal tool sequence expectations.",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default=TRAINING_CODE_DEFAULT_ALGORITHM,
        choices=ALGORITHM_IDS,
        help=(
            "Source algorithm for training_code_* problems (default: "
            f"{TRAINING_CODE_DEFAULT_ALGORITHM}). Selects the algorithm-specific "
            "prompt file and keeps its results in a separate subtree. Ignored by "
            "other problems."
        ),
    )
    parser.add_argument(
        "--max-submit-jobs",
        type=int,
        default=3,
        help=(
            "Per-trial cap on full training-job submissions for training_code_* "
            "problems (self-correction budget; default: 3). The local dryrun and "
            "the cluster dryrun job are not counted. Ignored by other problems."
        ),
    )
    rag_group = parser.add_mutually_exclusive_group()
    rag_group.add_argument(
        "--mmore",
        dest="rag_mode",
        action="store_const",
        const="rag",
        help="Enable MMORE RAG system for document retrieval",
    )
    rag_group.add_argument(
        "--no-mmore",
        dest="rag_mode",
        action="store_const",
        const="no_rag",
        help="Disable MMORE RAG system (default)",
    )
    rag_group.add_argument(
        "--empty-rag",
        dest="rag_mode",
        action="store_const",
        const="empty_rag",
        help="RAG tools available but index is empty (control condition)",
    )
    parser.set_defaults(rag_mode="no_rag")
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help=(
            "Skip the training-run credential/wandb preflight check. The preflight "
            "guards against a silently-unscoreable grid (missing WANDB_API_KEY/HF_TOKEN, "
            "provider LLM key, or empty wandb entity); only bypass it deliberately."
        ),
    )
    parser.add_argument(
        "--agent-config",
        choices=AGENT_CONFIGS,
        default="supervisor",
        help=(
            "What answers the prompts: 'supervisor' (the multi-agent system, as in the "
            "paper), 'single' (one agent with every specialist's tools and no "
            "supervisor; workflow and retrieval problems only, needs "
            "EVAL_RESULTS_BASE_DIR) or 'scripted' (no LLM: the expected tools in order "
            "with the prompt's own parameters; workflow problems only, results under "
            "scripted_workflow/)."
        ),
    )
    args = parser.parse_args()
    if args.agent_config == "scripted" and args.problem not in SCRIPTED_PROBLEMS:
        parser.error(
            f"--agent-config scripted supports {', '.join(SCRIPTED_PROBLEMS)} only"
        )
    if args.agent_config == "single":
        if args.problem not in SINGLE_AGENT_PROBLEMS:
            parser.error(
                f"--agent-config single supports {', '.join(SINGLE_AGENT_PROBLEMS)} only"
            )
        # Its runs carry the model's own name, so without a separate results root
        # they would land in, and overwrite, the supervisor's folder for that model.
        if not os.getenv("EVAL_RESULTS_BASE_DIR"):
            parser.error(
                "--agent-config single needs EVAL_RESULTS_BASE_DIR, so that its "
                "results do not overwrite the supervisor's for the same model"
            )

    # --run = tracking identifier (1, 2, 3, …) with a fixed optimization seed.
    # --seed = optimization seed that also serves as tracking identifier.
    # When --run is used without --seed, default optimization seed to 1.
    if args.run is not None and args.seed is None:
        args.seed = 1
    args.run_id = args.run if args.run is not None else args.seed

    return args


def load_prompts(problem: str, prompt_file_name: str) -> list[dict[str, Any]] | None:
    """Load prompts from problem-specific directory.

    Args:
        problem: Problem type
        prompt_file_name: Name of the prompt file

    Returns:
        List of prompts or None if file not found
    """
    prompt_file = (
        Path(__file__).parent.parent
        / "problems"
        / problem
        / "data"
        / "generated"
        / prompt_file_name
    )
    print(f"📂 Loading prompts from: {prompt_file}")

    if not prompt_file.exists():
        print(f"❌ Error: File not found: {prompt_file}")
        print(f"Please run generate_prompts.py for {problem} first.")
        return None

    with prompt_file.open() as f:
        return json.load(f)


def get_or_create_dataset(
    eval_dataset: list[dict[str, Any]], dataset_name: str, num_samples: int
) -> weave.Dataset:
    """Get existing dataset or create new one if needed.

    Args:
        eval_dataset: Prepared evaluation dataset
        dataset_name: Name for the Weave dataset
        num_samples: Expected number of samples

    Returns:
        Weave Dataset object
    """
    try:
        dataset = weave.ref(dataset_name).get()
        # Check prompts AND metadata so stale cached datasets are refreshed
        existing_prompts = [row.get("prompt", "") for row in dataset.rows]
        new_prompts = [row.get("prompt", "") for row in eval_dataset]
        existing_meta = [row.get("metadata", {}) for row in dataset.rows]
        new_meta = [row.get("metadata", {}) for row in eval_dataset]
        if existing_prompts == new_prompts and existing_meta == new_meta:
            print(
                f"📦 Using existing evaluation dataset from Weave ({len(dataset.rows)} samples)"
            )
        else:
            print(
                f"⚠️  Dataset prompts changed (had {len(dataset.rows)}, need {num_samples}). Recreating..."
            )
            dataset = weave.Dataset(name=dataset_name, rows=eval_dataset)  # type: ignore[arg-type]
            weave.publish(dataset)
            print("📦 Published new evaluation dataset to Weave")
    except Exception:
        dataset = weave.Dataset(name=dataset_name, rows=eval_dataset)  # type: ignore[arg-type]
        weave.publish(dataset)
        print(f"📦 Published new evaluation dataset to Weave ({num_samples} samples)")
    return dataset


def create_contextual_scorer(
    scorer_func: Any,
    scorer_type: str,
) -> Any:
    """Create a scorer wrapper with evaluation context in its trace name.

    Model name and problem type are excluded to enable cross-model and cross-problem
    metric comparison in Weave UI.

    Args:
        scorer_func: Original scorer function to wrap
        scorer_type: Scorer identifier (e.g., "output_quality", "task_completion")

    Returns:
        Wrapped scorer function with contextual trace name
    """
    # Create trace name with just the scorer type
    # Model name and problem type are excluded to enable cross-model and cross-problem comparison
    trace_name = scorer_type

    @weave.op(name=trace_name)
    def contextual_scorer(
        output: dict[str, Any],
        target: dict[str, Any],
        conditions: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Contextual wrapper that delegates to the original scorer."""
        # Weave passes `conditions` from the top-level dataset row field; merge it
        # into metadata so all scorers can access it via metadata["conditions"].
        full_metadata = {**metadata, "conditions": conditions}
        return scorer_func(output, target, full_metadata)

    # Set the __name__ attribute so it displays correctly
    contextual_scorer.__name__ = scorer_type  # type: ignore[attr-defined]
    return contextual_scorer


def print_evaluation_summary(evaluation_results: Any, scorers: list[Any]) -> None:
    """Print a summary of evaluation results."""
    print()
    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print()

    # Get scores from results
    if hasattr(evaluation_results, "rows"):
        results_data = evaluation_results.rows
        print(f"Total examples evaluated: {len(results_data)}")
        print()

        # Calculate aggregate scores
        print("Scorer Performance:")
        for scorer in scorers:
            scorer_name = scorer.__name__
            # Get scores for this scorer
            scores = [
                row.get(scorer_name, {}).get("score", 0)
                for row in results_data
                if scorer_name in row
            ]
            if scores:
                avg_score = sum(scores) / len(scores)
                print(f"  • {scorer_name}: {avg_score:.1%}")

        print()
        print("✅ Evaluation complete! View detailed results in Weave dashboard.")


async def main() -> None:  # noqa: PLR0911, PLR0912, PLR0915
    """Main execution function."""
    args = parse_arguments()

    # Set SKIP_MMORE based on CLI flag (must be set before importing agent modules)
    # "rag" and "empty_rag" both need MMORE client initialized (tools available).
    # "no_rag" disables the MMORE client entirely (no RAG tools).
    mmore_enabled = args.rag_mode in ("rag", "empty_rag")
    os.environ["SKIP_MMORE"] = "false" if mmore_enabled else "true"
    # Empty-RAG mode: tools exist but retrieve/list return empty results.
    os.environ["MMORE_EMPTY_RAG"] = "true" if args.rag_mode == "empty_rag" else "false"
    # Reset MMORE cache to pick up the new env var value
    config.reset_mmore_cache()

    # For RAG evaluation problems disable ArXiv and web search so MMORE is the only
    # document source.  This keeps the RAG-on vs RAG-off comparison clean: the only
    # variable is whether MMORE (search_documents) is available, not whether the agent
    # can reach the paper via ArXiv or Tavily as an alternative route.
    _is_rag_eval = args.problem == "rag_beams2d"
    os.environ["SKIP_ARXIV"] = "true" if _is_rag_eval else "false"
    os.environ["SKIP_SEARCH"] = "true" if _is_rag_eval else "false"

    # Disable SLURM email notifications for HPC training benchmarks to avoid spam
    os.environ["SKIP_SLURM_EMAIL"] = (
        "true" if args.problem.startswith(("hpc_train_", "training_code_")) else "false"
    )

    # Bind the whole training-code pipeline (SLURM training, local dry-run, contract
    # validation, model eval) to this benchmark's engibench problem, so the prompts can
    # stay problem-agnostic and any registered training_code_* problem "just works".
    # For training_code_beams2d this resolves to beams2d (the tool default) -> no change.
    if args.problem.startswith("training_code_"):
        os.environ[PROBLEM_ID_ENV_VAR] = args.problem.removeprefix("training_code_")
    # MMD-only eval for problems whose per-design simulation is prohibitively
    # expensive (photonics2d: ~80 min/seed). model_quality is graded on mmd
    # alone, so this reproduces the identical score while skipping the solve;
    # beams2d keeps the full engiopt metric oracle (flag stays unset).
    if args.problem in _MMD_ONLY_PROBLEMS:
        os.environ[MMD_ONLY_ENV_VAR] = "1"

    # Set results directory for evaluate_model tool so HPC training CSVs
    # land in the per-model/prompt-style directory instead of the flat results/ root.
    model_safe_env = resolve_model_name(args).replace("/", "_").replace(":", "_")
    rag_dir_env = _get_rag_dir(args.rag_mode)
    eval_results_dir = str(
        RESULTS_BASE_DIR.joinpath(
            model_safe_env,
            args.problem,
            *_algorithm_path_parts(args.problem, args.algorithm),
            args.prompt_style,
            rag_dir_env,
        )
    )
    os.environ["EVAL_RESULTS_DIR"] = eval_results_dir

    # Get problem configuration
    problem_config = PROBLEM_CONFIGS[args.problem]
    model_name = resolve_model_name(args)
    temperature = (
        args.temperature if args.temperature is not None else config.llm_temperature
    )
    llm_seed = args.llm_seed if args.llm_seed is not None else config.llm_seed

    # Select base scorers based on command line argument
    base_scorers = []
    scorer_types = []

    if args.scorers == "output_quality":
        # Only per-design metrics from output quality scorer
        base_scorers = [score_output_quality]
        scorer_types = ["output_quality"]
    elif args.scorers == "task_completion":
        # Task completion scorer: checks if render_design was called successfully
        base_scorers = [score_task_completion]
        scorer_types = ["task_completion"]
    elif args.scorers == "tool_use":
        # Tool use scorer: compute efficiency ratio and sequence correctness
        base_scorers = [score_tool_use]
        scorer_types = ["tool_use"]
    else:
        # "all" (the argparse default): comprehensive evaluation with all scorers
        base_scorers = [
            score_output_quality,
            score_task_completion,
            score_tool_use,
        ]
        scorer_types = ["output_quality", "task_completion", "tool_use"]

    # Substitute the primary scorer based on problem registry configuration.
    # Problems with a non-default primary_scorer (e.g., rag_evaluation, hpc_workflow)
    # replace score_output_quality with their domain-specific scorer.
    scorer_map = {
        "output_quality": score_output_quality,
        "rag_evaluation": score_rag_evaluation,
        "hpc_workflow": score_hpc_workflow,
        "training_code": score_training_code,
    }
    problem_reg = PROBLEMS[args.problem]
    primary_scorer_type = problem_reg.primary_scorer
    if primary_scorer_type != "output_quality":
        primary_scorer_func = scorer_map[primary_scorer_type]
        base_scorers = [
            primary_scorer_func if s is score_output_quality else s
            for s in base_scorers
        ]
        scorer_types = [
            primary_scorer_type if t == "output_quality" else t for t in scorer_types
        ]

    # HPC training requires WandB for model download after training
    if args.problem.startswith(("hpc_train_", "training_code_")):
        os.environ["USE_WANDB"] = "True"
        # Fail fast on missing credentials / wandb routing before burning a grid
        # that would silently score model_quality=0 on every trial.
        if not args.skip_preflight and not _preflight_training_run(model_name):
            return
        print()

    # Wrap scorers with evaluation context for better trace naming in Weave UI
    scorers = [
        create_contextual_scorer(scorer_func, scorer_type)
        for scorer_func, scorer_type in zip(base_scorers, scorer_types, strict=True)
    ]

    print("=" * 60)
    print(f"ENGINEERING AGENT EVALUATION ({args.problem})")
    print("=" * 60)
    print()
    print(f"Problem Type: {args.problem}")
    print(f"Model: {model_name}")
    print(f"Temperature: {temperature}")
    print(f"LLM Seed: {llm_seed}")
    print(f"Dataset Split: {args.split}")
    print(f"Prompt Style: {args.prompt_style}")
    _rag_mode_labels = {
        "rag": "enabled",
        "no_rag": "disabled",
        "empty_rag": "empty index",
    }
    print(f"MMORE RAG: {_rag_mode_labels.get(args.rag_mode, args.rag_mode)}")
    print(
        f"ArXiv: {'disabled (rag eval)' if args.problem == 'rag_beams2d' else 'enabled'}"
    )
    print(f"Max Samples: {args.samples}")
    if args.run_id is not None:
        run_label = "Run" if args.run is not None else "Seed"
        print(f"{run_label}: {args.run_id}")
    print(f"Scorer Set: {args.scorers}")
    print(f"Active Scorers: {[s.__name__ for s in scorers]}")

    # Debug: print the expected trace names
    safe_model = model_name.replace("/", "_").replace(":", "_")
    _mmore_suffixes = {
        "rag": "mmore_on",
        "no_rag": "mmore_off",
        "empty_rag": "mmore_empty",
    }
    mmore_suffix = _mmore_suffixes.get(args.rag_mode, "mmore_off")
    # Scorer names exclude model name and problem type to enable cross-model and cross-problem comparison
    expected_scorer_names = scorer_types
    expected_eval_run_name = (
        f"{safe_model}_{args.problem}_{args.prompt_style}_{mmore_suffix}_evaluation"
    )
    if args.run_id is not None:
        run_suffix = "run" if args.run is not None else "seed"
        expected_eval_run_name += f"_{run_suffix}_{args.run_id}"

    print("Expected Weave trace names:")
    print(f"  Evaluation: {expected_eval_run_name}")
    print(f"  Scorers: {expected_scorer_names}")
    print()

    # Initialize Weave
    print("🔧 Initializing Weave...")
    if not init_weave():
        print("❌ Error: Weave initialization failed")
        return
    print("✅ Weave initialized successfully!")
    print()

    # Construct prompt filename dynamically based on args
    prompt_file_template = problem_config["prompt_file"]
    prompt_file = prompt_file_template.format(
        problem=args.problem,
        split=args.split,
        style=args.prompt_style,
        n_samples=args.samples,
        seed=args.seed if args.seed is not None else 0,
    )
    # Non-default training-code algorithms (e.g. diffusion_2d_cond) embed the
    # algorithm in the prompt filename; the default keeps the original name.
    prompt_file = _resolve_training_code_prompt_file(
        prompt_file, args.problem, args.algorithm, args.prompt_style
    )

    # Load prompts
    prompts = load_prompts(args.problem, prompt_file)
    if prompts is None:
        return

    # Cap samples to actual number of prompts available
    n_eval = min(args.samples, len(prompts))
    print(f"✅ Loaded {len(prompts)} prompts")
    print(f"📊 Evaluating on {n_eval} samples")

    # Not behind --skip-preflight: that skips probes of the environment, and
    # skipping this one only gets a run whose design scores are all 0.
    if not _prompts_record_dataset_rows(
        args.problem, problem_config["dataset_name"], prompts, n_eval
    ):
        return

    # Baseline coverage is only knowable once the prompts (and so the per-example
    # seeds) are loaded, which is why this sits here rather than beside the
    # credential preflight above.
    if not args.skip_preflight and not _preflight_baseline_coverage(
        args.problem, prompts, n_eval
    ):
        return
    print()

    # Prepare evaluation dataset
    eval_metadata = {
        "problem_type": args.problem,
        "dataset_name": problem_config["dataset_name"],
        "seed": args.seed,  # Only --seed adds "Use seed=N" prompt instruction
        "run_id": args.run_id,  # Tracking identifier (from --run or --seed)
        "prompt_style": args.prompt_style,
        "mmore_enabled": args.rag_mode in ("rag", "empty_rag"),
        "rag_mode": args.rag_mode,
        "model_name": model_name,
        "temperature": temperature,
        "llm_seed": llm_seed,
        "max_submit_jobs": args.max_submit_jobs,
    }
    # Activate the per-trial submission budget for training_code_* runs only
    # (None elsewhere = no cap, no behavior change). Enforced in submit_slurm_job.
    set_submit_budget(
        args.max_submit_jobs if args.problem.startswith("training_code_") else None
    )
    eval_dataset = prepare_evaluation_dataset(prompts, args.samples, eval_metadata)

    # Get or create Weave dataset (include sample count to avoid conflicts)
    dataset_name = f"{args.problem}_{args.prompt_style}_{mmore_suffix}_eval_dataset_{safe_model}_n{args.samples}"
    if args.run_id is not None:
        run_suffix = "run" if args.run is not None else "seed"
        dataset_name += f"_{run_suffix}_{args.run_id}"
    dataset = get_or_create_dataset(eval_dataset, dataset_name, len(eval_dataset))
    print()

    # Create agent model
    agent: weave.Model
    if args.agent_config == "scripted":
        print("🤖 Creating the scripted workflow baseline (no LLM)...")
        agent = ScriptedWorkflowModel(problem_type=args.problem)
    else:
        print(
            "🤖 Creating the single agent (no supervisor)..."
            if args.agent_config == "single"
            else "🤖 Creating multi-agent system..."
        )
        agent = EngineeringAgent(
            model_name=model_name,
            temperature=temperature,
            llm_seed=llm_seed,
            problem_type=args.problem,
            rag_read_only=args.problem == "rag_beams2d",
            agent_config=args.agent_config,
        )
    print()

    # Define evaluation
    print("🔍 Running evaluation...")
    eval_type_name = f"{args.problem}_{args.prompt_style}_{mmore_suffix}_agent_eval_{model_name.replace('/', '_')}_{args.scorers}"
    if args.run_id is not None:
        run_suffix = "run" if args.run is not None else "seed"
        eval_type_name += f"_{run_suffix}_{args.run_id}"
    evaluation = weave.Evaluation(
        name=eval_type_name,
        dataset=dataset,
        scorers=scorers,
    )

    # Create contextual evaluation run name
    safe_model = model_name.replace("/", "_").replace(":", "_")
    eval_run_name = (
        f"{safe_model}_{args.problem}_{args.prompt_style}_{mmore_suffix}_evaluation"
    )
    if args.run_id is not None:
        run_suffix = "run" if args.run is not None else "seed"
        eval_run_name += f"_{run_suffix}_{args.run_id}"

    # Results dir + run manifest, written BEFORE launching the evaluation so the
    # INTENDED trials/seeds are recorded even if evaluate() hard-crashes mid-run —
    # that's the drop-out case the manifest exists to make recoverable. A crashed
    # trial leaves no Weave score row, so offline aggregation otherwise can't tell a
    # cell that lost 2/5 trials from one that genuinely ran 3/3 (drop-out =
    # intended minus extracted).
    model_safe = model_name.replace("/", "_").replace(":", "_")
    rag_dir = _get_rag_dir(args.rag_mode)
    results_dir = RESULTS_BASE_DIR.joinpath(
        model_safe,
        args.problem,
        *_algorithm_path_parts(args.problem, args.algorithm),
        args.prompt_style,
        rag_dir,
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    try:
        _sample_prompts = prompts[:n_eval]
        manifest_record = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "problem": args.problem,
            "model": model_name,
            "agent_config": args.agent_config,
            "prompt_style": args.prompt_style,
            "algorithm": getattr(args, "algorithm", None),
            "rag_mode": args.rag_mode,
            "scorers": args.scorers,
            "intended_trials": n_eval,
            "seeds": [p.get("conditions", {}).get("seed") for p in _sample_prompts],
            "example_ids": [
                p.get("example_id", i) for i, p in enumerate(_sample_prompts)
            ],
            "llm_seed": llm_seed,
            "temperature": temperature,
            "weave_eval_run_name": eval_run_name,
            "weave_dataset_name": dataset_name,
        }
        manifest_path = results_dir / "run_manifest.jsonl"
        with manifest_path.open("a") as _mf:
            _mf.write(json.dumps(manifest_record) + "\n")
        print(
            f"📝 Run manifest: {manifest_path} "
            f"(intended trials: {n_eval}, seeds: {manifest_record['seeds']})"
        )
    except Exception as _exc:  # pragma: no cover - manifest is best-effort
        logger.warning("Could not write run manifest: %s", _exc)

    # Wrap evaluation.evaluate() in a named weave op for custom trace naming
    @weave.op(name=eval_run_name)
    async def run_evaluation(eval_obj: Any, agent_obj: Any) -> Any:
        """Run evaluation with custom trace name."""
        return await eval_obj.evaluate(agent_obj)

    # Run evaluation (async) with custom trace name
    results = await run_evaluation(evaluation, agent)

    # Print summary
    print_evaluation_summary(results, scorers)

    await asyncio.sleep(30)  # Wait for Weave to sync evaluation results

    # HPC training evaluation — no HuggingFace ground-truth, design quality scored offline.
    if args.problem.startswith(("hpc_train_", "training_code_")):
        print()
        print("=" * 60)
        print("HPC TRAINING EVALUATION RESULTS")
        print("=" * 60)
        print()
        print("Next steps:")
        print("  1. Run extract_data.py to export per-example HPC workflow metrics:")
        print(
            f"     python benchmarks/evaluations/extract_data.py"
            f" --problem {args.problem} --prompt-style {args.prompt_style}"
            f" --rag-status {rag_dir}"
        )
        print("  2. Run compute_hpc_metrics.py to compute design quality vs EngiBench:")
        print(
            f"     python benchmarks/evaluations/compute_hpc_metrics.py"
            f" --problem {args.problem}"
        )
        print()
        print("Evaluation complete!")
        print("View detailed results in Weave dashboard")
        return

    # RAG evaluation — no HuggingFace ground-truth designs, so skip global metrics.
    # Per-example results are in Weave; use extract_data.py to export to JSON.
    if args.problem == "rag_beams2d":
        print()
        print("=" * 60)
        print("RAG EVALUATION RESULTS")
        print("=" * 60)
        print()
        _rag_status_labels = {
            "rag": "enabled (RAG on)",
            "no_rag": "disabled (RAG off)",
            "empty_rag": "empty index (RAG tools available, no documents)",
        }
        mmore_status = _rag_status_labels.get(args.rag_mode, args.rag_mode)
        print(f"MMORE RAG: {mmore_status}")
        print()
        print("Next steps:")
        print("  1. Run extract_data.py to export per-example RAG metrics to JSON:")
        print(
            f"     python benchmarks/evaluations/extract_data.py"
            f" --problem {args.problem} --prompt-style {args.prompt_style}"
            f" --rag-status {rag_dir}"
            f"  # filters rag_beams2d runs using RAG status/metadata; pass --eval-name to narrow if needed"
        )
        print(
            '  2. Run "python benchmarks/evaluations/plots/run_all.py'
            f' --problem {args.problem}" to generate RAG plots across models.'
        )
        print()
        print("🎉 Evaluation complete!")
        print("📊 View detailed results in Weave dashboard")
        return

    # Compute global metrics for all scorer types (all scorers now support design extraction)
    # Skip for task_completion and tool_use scorers which don't extract designs
    if args.scorers == "task_completion":
        print()
        print("=" * 60)
        print("TASK COMPLETION RESULTS")
        print("=" * 60)
        print()
        print("Task completion scorer does not compute global metrics.")
        print("Check Weave dashboard for per-example success_rate scores.")
        print()
        print("🎉 Evaluation complete!")
        print("📊 View detailed results in Weave dashboard")
        return

    if args.scorers == "tool_use":
        print()
        print("=" * 60)
        print("TOOL USE RESULTS")
        print("=" * 60)
        print()
        print("Tool use scorer does not compute global metrics.")
        print(
            "Check Weave dashboard for per-example efficiency_ratio (tool call efficiency)."
        )
        print()
        print("🎉 Evaluation complete!")
        print("📊 View detailed results in Weave dashboard")
        return

    print()
    print("=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print()
    print("✅ Agent evaluation finished successfully!")
    print("📊 View detailed per-example results in Weave dashboard")
    print()
    print("Next steps:")
    print("  1. Run extract_data.py to export per-design metrics to JSON")
    print("  2. Run compute_global_metrics.py to calculate global metrics per seed")
    print(
        f'  3. Run "python benchmarks/evaluations/plots/run_all.py --problem {args.problem}" '
        "to create visualizations"
    )
    print()
    print("🎉 Evaluation complete!")


if __name__ == "__main__":
    # Configure logging only when run as a script -- not at module scope, since
    # tests import this module and configuring the root logger on import would
    # hijack pytest's capture.
    #
    # force=True is load-bearing. By this point the agent-stack import above has
    # already installed a root StreamHandler as a side effect, so a plain
    # basicConfig() is a silent no-op and leaves the harness inheriting whatever
    # a transitive dependency happened to set. Taking ownership here means the
    # level and format are ours, and a dependency bump that drops that accidental
    # configuration cannot silently take all harness logging with it.
    #
    # Root rather than a per-package handler because this module's own logger is
    # "__main__" when run as a script, and the useful records come from three
    # different trees (__main__, benchmarks.*, src.*). The cost is that noisy
    # third parties would be unmuted at INFO too, so the ones that matter are
    # pinned back to WARNING just below -- httpx alone would otherwise add one
    # "HTTP Request: POST ... 200 OK" line per LLM call.
    #
    # stderr keeps diagnostics out of the stdout stream the suite scripts and
    # eval CSVs read.
    _level = os.getenv("ENGIAI_LOG_LEVEL", "INFO").upper()
    if _level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        # A convenience knob must not be able to abort a multi-hour grid run.
        print(
            f"Ignoring invalid ENGIAI_LOG_LEVEL={_level!r}; using INFO",
            file=sys.stderr,
        )
        _level = "INFO"

    logging.basicConfig(
        level=_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stderr,
        force=True,
    )
    for _noisy in ("httpx", "httpcore", "urllib3", "weave", "wandb", "matplotlib"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    asyncio.run(main())
