"""
Tests for unified EngiBench tools.

These tests focus on the unified tool API (create_problem, simulate_design, etc.)
and utility functions that don't depend on legacy tool implementations.

NOTE: Tests marked as @pytest.mark.slow are SKIPPED in CI (runs with -m "not slow").
They only run when you explicitly run pytest locally without the marker filter.
"""

import dataclasses
import json
from pathlib import Path

import matplotlib
import numpy as np
import pytest

# Skip these tests if engibench is not available
pytest.importorskip("scipy")
pytest.importorskip("cvxopt")
pytest.importorskip("engibench")

from src.tools.engibench import (
    EXPECTED_ARRAY_DIMENSIONS,
    _problem_states,
    _serialize_optimization_step,
    _session_id_var,
    clear_session_state,
    create_problem,
    get_current_session_id,
    get_dataset_info,
    get_initial_design,
    get_problem_class,
    get_problem_details,
    get_problem_state,
    get_unified_last_design,
    optimize_design,
    render_design,
    set_initial_design,
    set_session_id,
    set_unified_last_design,
    simulate_design,
)
from src.tools.problems import SUPPORTED_PROBLEMS


@pytest.mark.unit
@pytest.mark.parametrize("problem", SUPPORTED_PROBLEMS)
def test_create_problem_basic(problem):
    """Create a problem instance for each supported problem type."""
    result = create_problem.invoke({"problem_type": problem, "seed": 0})

    assert result["success"] is True
    assert result["problem_type"] == problem
    assert "design_space" in result


@pytest.mark.unit
@pytest.mark.parametrize("problem", SUPPORTED_PROBLEMS)
def test_simulate_design_random_and_reuse(problem):
    """Simulate a random design and then reuse the stored design."""
    # Ensure problem instance exists
    create_problem.invoke({"problem_type": problem, "seed": 0})

    # First call: random design (suppress numerical warnings from FEM)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        r1 = simulate_design.invoke(
            {"problem_type": problem, "design_description": "random design", "seed": 1}
        )
    assert r1["success"] is True

    # Last design should be stored
    last = get_unified_last_design(problem)
    assert last is not None

    # Second call: request last design
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        r2 = simulate_design.invoke(
            {"problem_type": problem, "design_description": "last design", "seed": 2}
        )
    assert r2["success"] is True


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture(autouse=True)
def reset_state(tmp_path, monkeypatch):
    """Reset the module state before each test and configure temp cache dirs."""
    # Set HuggingFace cache to temp directory to avoid downloading to $SCRATCH
    hf_cache = tmp_path / ".cache" / "huggingface"
    hf_cache.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HF_HOME", str(hf_cache / "hub"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(hf_cache / "datasets"))
    monkeypatch.setenv("TRANSFORMERS_CACHE", str(hf_cache / "transformers"))

    # Reset unified engibench state
    _problem_states.clear()
    yield
    # Cleanup after test
    _problem_states.clear()


# ============================================================================
# UNIT TESTS - Fast tests without engibench dependency
# ============================================================================


@pytest.mark.unit
def test_state_getters_and_setters_basic():
    """Test basic state management with _problem_states."""
    assert isinstance(_problem_states, dict)
    assert len(_problem_states) == 0  # Should start empty


@pytest.mark.unit
def test_get_dataset_info_unsupported_problem():
    """Test get_dataset_info with unsupported problem type."""
    result = get_dataset_info.invoke({"problem_type": "unsupported"})

    assert result["success"] is False
    assert "error" in result
    assert "not supported" in result["error"].lower()


@pytest.mark.unit
def test_get_problem_details_unsupported_problem():
    """Test get_problem_details with unsupported problem type."""
    result = get_problem_details.invoke({"problem_type": "unsupported"})

    assert result["success"] is False
    assert "error" in result
    assert "not supported" in result["error"].lower()


@pytest.mark.unit
def test_expected_array_dimensions_constant():
    """Test that EXPECTED_ARRAY_DIMENSIONS constant is defined."""
    assert EXPECTED_ARRAY_DIMENSIONS == 2


@pytest.mark.unit
def test_matplotlib_backend_configuration():
    """Test that matplotlib is configured with non-interactive backend."""
    # After importing engibench module, backend should be 'Agg'
    backend = matplotlib.get_backend()
    assert backend == "Agg" or backend.startswith("agg")


# ============================================================================
# STATE MANAGEMENT TESTS
# ============================================================================


@pytest.fixture(autouse=True)
def _clean_engibench_state():
    """Reset problem states and session ID between tests."""
    _problem_states.clear()
    _session_id_var.set(None)
    yield
    _problem_states.clear()
    _session_id_var.set(None)


@pytest.mark.unit
def test_get_problem_class_valid():
    """Known problem type returns a class."""
    cls = get_problem_class("beams2d")
    assert isinstance(cls, type)


@pytest.mark.unit
def test_get_problem_class_case_insensitive():
    """Problem type lookup is case-insensitive."""
    cls = get_problem_class("Beams2D")
    assert isinstance(cls, type)


@pytest.mark.unit
def test_get_problem_class_invalid():
    """Unknown problem type raises ValueError."""
    with pytest.raises(ValueError, match="Unknown problem type"):
        get_problem_class("nope")


@pytest.mark.unit
def test_session_id_set_get():
    """set_session_id / get_current_session_id roundtrip."""
    set_session_id("sess_42")
    assert get_current_session_id() == "sess_42"


@pytest.mark.unit
def test_session_id_default():
    """Unset session ID defaults to 'default'."""
    assert get_current_session_id() == "default"


@pytest.mark.unit
def test_get_problem_state_creates_new():
    """First call creates a fresh state dict with expected keys."""
    set_session_id("s1")
    state = get_problem_state("beams2d")
    assert state["last_design"] is None
    assert state["initial_design"] is None


@pytest.mark.unit
def test_get_problem_state_returns_existing():
    """Calling twice returns the same dict object."""
    set_session_id("s1")
    state1 = get_problem_state("beams2d")
    state2 = get_problem_state("beams2d")
    assert state1 is state2


@pytest.mark.unit
def test_unified_last_design_set_get():
    """set/get_unified_last_design roundtrip."""
    set_session_id("s1")
    get_problem_state("beams2d")  # initialize
    arr = np.ones((10, 10))
    set_unified_last_design("beams2d", arr)
    result = get_unified_last_design("beams2d")
    assert result is not None
    np.testing.assert_array_equal(result, arr)


@pytest.mark.unit
def test_initial_design_set_get():
    """set/get_initial_design roundtrip."""
    set_session_id("s1")
    get_problem_state("beams2d")
    arr = np.zeros((5, 5))
    set_initial_design("beams2d", arr)
    result = get_initial_design("beams2d")
    assert result is not None
    np.testing.assert_array_equal(result, arr)


@pytest.mark.unit
def test_clear_session_state():
    """clear_session_state removes the session's data."""
    set_session_id("s1")
    get_problem_state("beams2d")
    assert "s1" in _problem_states
    clear_session_state("s1")
    assert "s1" not in _problem_states


@pytest.mark.unit
def test_clear_session_state_current():
    """clear_session_state() with no arg clears current session."""
    set_session_id("s1")
    get_problem_state("beams2d")
    clear_session_state()
    assert "s1" not in _problem_states


@pytest.mark.unit
def test_session_isolation():
    """Two sessions do not share state."""
    set_session_id("s1")
    get_problem_state("beams2d")
    set_unified_last_design("beams2d", np.ones((3, 3)))

    set_session_id("s2")
    assert get_unified_last_design("beams2d") is None


# ============================================================================
# PROBLEM INFO TESTS
# ============================================================================


@pytest.mark.slow
@pytest.mark.parametrize("problem", SUPPORTED_PROBLEMS)
def test_get_problem_details(problem):
    """Test getting detailed problem information for all supported problems."""
    result = get_problem_details.invoke({"problem_type": problem})

    assert result["success"] is True
    assert result["problem_type"] == problem
    assert "design_space" in result
    assert "design_space_shape" in result
    # Verify shape is a tuple with 2 dimensions (for 2D problems)
    assert isinstance(result["design_space_shape"], tuple)
    assert len(result["design_space_shape"]) == 2

    assert "objectives" in result
    assert "conditions" in result
    assert "dataset_id" in result


@pytest.mark.slow
@pytest.mark.parametrize("problem", SUPPORTED_PROBLEMS)
def test_get_dataset_info(problem):
    """Test getting dataset information for all supported problems."""
    result = get_dataset_info.invoke({"problem_type": problem})

    assert result["success"] is True
    assert "dataset_id" in result
    assert "splits" in result
    assert "features" in result
    # total_samples may vary; ensure key exists and is non-negative when present
    if "total_samples" in result:
        assert isinstance(result["total_samples"], int)
        assert result["total_samples"] >= 0


@pytest.mark.slow
@pytest.mark.parametrize("problem", SUPPORTED_PROBLEMS)
def test_render_design_writes_files(tmp_path, problem):
    """Test that render_design writes PNG and NPY files to the provided outputs dir."""
    # Create outputs path under tmp_path so we don't pollute repo
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()

    create_problem.invoke({"problem_type": problem, "seed": 0})

    save_path = str(out_dir / "test_design.png")
    res = render_design.invoke(
        {
            "problem_type": problem,
            "design_description": "random design",
            "save_path": save_path,
        }
    )
    assert res["success"] is True

    # Check files exist
    png_path = out_dir / Path(res["save_path"]).name
    npy_path = out_dir / Path(res["npy_path"]).name
    assert png_path.exists()
    assert npy_path.exists()


@pytest.mark.slow
@pytest.mark.parametrize("problem", SUPPORTED_PROBLEMS)
def test_optimize_design_smoke(problem):
    """Smoke test for optimize_design (kept slow)."""
    create_problem.invoke({"problem_type": problem, "seed": 0})

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        res = optimize_design.invoke(
            {
                "problem_type": problem,
                "starting_point": "random",
                "constraints": {},
                "seed": 0,
                "save_result": False,
            }
        )
    assert res["success"] is True
    assert "design_shape" in res


# ============================================================================
# THERMOELASTIC2D
# ============================================================================
# Its dataset is a 361 MB download, so these tests never touch it: the optimizer
# starts from a uniform design, and a sample preset reads a one-row fake.


@pytest.fixture
def thermoelastic(tmp_path, monkeypatch):
    """ThermoElastic2D capped at 3 iterations, whose test split has one sample.

    The sample keeps EngiBench's supports and heat sink but moves the load, so
    its compliance differs from the default layout's.
    """
    from engibench.problems.thermoelastic2d.utils import (
        get_res_bounds,
        indices_to_binary_matrix,
    )
    from engibench.problems.thermoelastic2d.v0 import ThermoElastic2D

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ThermoElastic2D.Config, "max_iter", 3)
    row = dataclasses.asdict(ThermoElastic2D.Conditions())
    bottom = get_res_bounds(65, 65)[3]
    load = indices_to_binary_matrix([bottom[10]], 65, 65)
    row |= {"force_elements_x": load, "force_elements_y": load}
    row = {key: np.asarray(value).tolist() for key, value in row.items()}
    monkeypatch.setattr(
        ThermoElastic2D, "dataset", property(lambda _self: {"test": [row]})
    )


def _quiet(tool, args):
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return tool.invoke(args)


@pytest.mark.unit
@pytest.mark.usefixtures("thermoelastic")
def test_thermoelastic_optimizes_from_a_uniform_start_with_small_output():
    """EngiBench recommends a uniform start; per-step design arrays stay out."""
    res = _quiet(
        optimize_design,
        {"problem_type": "thermoelastic2d", "volume_fraction": 0.25, "weight": 0.7},
    )

    assert res["success"] is True, res
    assert res["design_shape"] == [64, 64]
    assert "ignored_parameters" not in res
    initial = get_initial_design("thermoelastic2d")
    assert initial is not None
    np.testing.assert_allclose(initial, 0.25)
    assert {key for step in res["optimization_info"] for key in step} <= {
        "obj_values",
        "step",
        "obj_values_update",
    }
    assert len(json.dumps(res)) < 5000


@pytest.mark.unit
@pytest.mark.usefixtures("thermoelastic")
def test_thermoelastic_simulates_on_the_layout_it_was_optimized_for():
    """Without a preset, simulate reuses the optimization's: any other layout
    gives a compliance off by orders of magnitude."""
    base = {"problem_type": "thermoelastic2d", "volume_fraction": 0.3}
    res = _quiet(optimize_design, base | {"boundary_conditions": "test:0"})
    assert res["success"] is True, res

    on_the_design = {**base, "design_description": "optimized design"}
    reused = _quiet(simulate_design, on_the_design)
    explicit = _quiet(
        simulate_design, on_the_design | {"boundary_conditions": "test:0"}
    )
    default = _quiet(
        simulate_design, on_the_design | {"boundary_conditions": "default"}
    )

    assert "(on boundary_conditions 'test:0', as optimized)" in reused["message"]
    assert reused["structural_compliance"] == explicit["structural_compliance"]
    assert reused["structural_compliance"] != default["structural_compliance"]
    assert {
        "structural_compliance",
        "thermal_compliance",
        "volume_fraction_error",
    } <= set(reused)


@pytest.mark.unit
@pytest.mark.usefixtures("thermoelastic")
@pytest.mark.parametrize(
    ("preset", "recorded"), [("test:0", "test:0"), (None, "default")]
)
def test_thermoelastic_saves_the_layout_it_was_optimized_on(
    monkeypatch, preset, recorded
):
    """Its masks come in the run's config: problem.conditions are only EngiBench's defaults."""
    from engibench.problems.thermoelastic2d.utils import (
        get_res_bounds,
        indices_to_binary_matrix,
    )
    from engibench.problems.thermoelastic2d.v0 import ThermoElastic2D

    from src.tools.design_conditions import conditions_path, load_conditions, mask

    monkeypatch.setenv("EVAL_MODE", "false")
    monkeypatch.delenv("SKIP_CAD_TOOLS", raising=False)
    args = {"problem_type": "thermoelastic2d", "volume_fraction": 0.25}

    res = _quiet(
        optimize_design, args | ({"boundary_conditions": preset} if preset else {})
    )

    assert res["success"] is True, res
    record = load_conditions(res["design_path"])
    assert record is not None
    conditions = record["conditions"]
    assert (record["boundary_conditions"], conditions["volume_fraction_target"]) == (
        recorded,
        0.25,
    )
    defaults = ThermoElastic2D.Conditions()
    load = (
        indices_to_binary_matrix([get_res_bounds(65, 65)[3][10]], 65, 65)
        if preset
        else defaults.force_elements_y
    )
    np.testing.assert_array_equal(mask(conditions["force_elements_y"]), load)
    np.testing.assert_array_equal(
        mask(conditions["fixed_elements"]), defaults.fixed_elements
    )
    # As the nodes they set: four 65x65 masks in full are 17k numbers.
    assert conditions_path(res["design_path"]).stat().st_size < 3000


@pytest.mark.unit
@pytest.mark.usefixtures("thermoelastic")
def test_thermoelastic_create_problem_shows_the_requested_conditions():
    """ThermoElastic2D takes no config when built; its defaults must not show."""
    res = create_problem.invoke(
        {
            "problem_type": "thermoelastic2d",
            "problem_config": {
                "volfrac": 0.25,
                "weight": 0.7,
                "boundary_conditions": "test:0",
            },
        }
    )

    assert res["success"] is True, res
    conditions = res["conditions"]
    assert conditions["volume_fraction_target"] == 0.25
    assert conditions["weight"] == 0.7
    assert conditions["force_elements_x"] == "65x65 node mask, 1 node set"
    assert "boundary_conditions 'test:0'" in res["message"]


@pytest.mark.unit
def test_thermoelastic_details_explain_the_masks():
    res = get_problem_details.invoke({"problem_type": "thermoelastic2d"})

    assert res["success"] is True, res
    assert res["conditions"]["heatsink_elements"] == "65x65 node mask, 3 nodes set"
    assert "boundary_conditions parameter" in res["boundary_conditions"]
    assert "boundary_conditions" not in get_problem_details.invoke(
        {"problem_type": "beams2d"}
    )


@pytest.mark.unit
def test_a_parameter_the_problem_does_not_take_is_named_back():
    """beams2d used to fail on ``weight`` with a TypeError from EngiBench."""
    res = create_problem.invoke(
        {"problem_type": "beams2d", "problem_config": {"volfrac": 0.4, "weight": 0.5}}
    )

    assert res["success"] is True, res
    assert res["ignored_parameters"] == ["weight"]
    assert (
        "beams2d takes only volfrac, rmin, forcedist, overhang_constraint"
        in (res["message"])
    )


@pytest.mark.unit
def test_serialized_steps_drop_design_sized_arrays():
    from engibench.core import OptiStep

    field = np.zeros((4, 4))
    step = OptiStep(
        obj_values=np.array([1.0, 2.0]),
        step=1,
        x=field,
        x_sensitivities=field,
        x_update=field,
    )

    assert _serialize_optimization_step(step) == {
        "obj_values": [1.0, 2.0],
        "step": 1,
        "obj_values_update": None,
    }


# ============================================================================
# BEAMS3D
# ============================================================================
# Like thermoelastic2d, it optimizes from a uniform start, so these tests never
# load its dataset.


@pytest.fixture
def beams3d(tmp_path, monkeypatch):
    """Beams3D capped at 3 iterations.

    Its cap is fixed when the config is built, so ``optimize`` is wrapped
    instead of patching a class attribute.
    """
    from engibench.problems.beams3d.v0 import Beams3D

    monkeypatch.chdir(tmp_path)
    optimize = Beams3D.optimize

    def capped(self, starting_point, config=None):
        return optimize(self, starting_point, {**(config or {}), "max_iter": 3})

    monkeypatch.setattr(Beams3D, "optimize", capped)


@pytest.mark.unit
@pytest.mark.usefixtures("beams3d")
def test_beams3d_optimizes_and_simulates_from_a_uniform_start():
    load = {"forcedist_x": 0.3, "forcedist_y": 0.5}
    res = _quiet(
        optimize_design,
        {"problem_type": "beams3d", "volume_fraction": 0.25, "rmin": 1.5, **load},
    )

    assert res["success"] is True, res
    assert res["design_shape"] == [16, 16, 16]
    assert "ignored_parameters" not in res
    initial = get_initial_design("beams3d")
    assert initial is not None
    np.testing.assert_allclose(initial, 0.25)
    assert len(json.dumps(res)) < 5000, "per-step 3D arrays must be dropped"

    sim = _quiet(
        simulate_design,
        {"problem_type": "beams3d", "design_description": "optimized design", **load},
    )
    assert sim["success"] is True, sim
    assert sim["c"] > 0


@pytest.mark.unit
def test_beams3d_names_its_own_load_parameters():
    """A beams2d ``forcedist`` is not silently taken as a 3D load position."""
    res = create_problem.invoke(
        {
            "problem_type": "beams3d",
            "problem_config": {"volfrac": 0.25, "forcedist": 0.2, "forcedist_x": 0.3},
        }
    )

    assert res["success"] is True, res
    assert res["conditions"].forcedist_x == 0.3
    assert res["ignored_parameters"] == ["forcedist"]
    assert (
        "beams3d takes only volfrac, rmin, forcedist_x, forcedist_y" in (res["message"])
    )


@pytest.mark.unit
def test_beams3d_renders_as_a_3d_plot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    design = np.zeros((16, 16, 16), dtype=np.float32)
    design[:, :, :4] = 1.0
    set_unified_last_design("beams3d", design)

    res = render_design.invoke(
        {"problem_type": "beams3d", "design_description": "optimized design"}
    )

    assert res["success"] is True, res
    assert res["design_shape"] == (16, 16, 16)
    assert Path(res["save_path"]).exists()


# ============================================================================
# THERMOELASTIC3D
# ============================================================================


@pytest.fixture
def thermoelastic3d(tmp_path, monkeypatch):
    """ThermoElastic3D capped at 3 iterations, whose test split has one sample.

    The sample keeps EngiBench's defaults but moves the vertical load to
    another top corner.
    """
    from engibench.problems.thermoelastic3d.v0 import ThermoElastic3D

    monkeypatch.chdir(tmp_path)
    optimize = ThermoElastic3D.optimize

    def capped(self, starting_point, config=None):
        return optimize(self, starting_point, {**(config or {}), "max_iter": 3})

    monkeypatch.setattr(ThermoElastic3D, "optimize", capped)
    row = dataclasses.asdict(ThermoElastic3D.conditions)
    load = np.zeros_like(row["force_elements_z"])
    load[-1, 0, -1] = 1
    row = {key: np.asarray(value).tolist() for key, value in row.items()}
    row["force_elements_z"] = load.tolist()
    monkeypatch.setattr(
        ThermoElastic3D, "dataset", property(lambda _self: {"test": [row]})
    )


@pytest.mark.unit
@pytest.mark.usefixtures("thermoelastic3d")
def test_thermoelastic3d_runs_on_a_sample_layout_and_simulates_on_it():
    base = {"problem_type": "thermoelastic3d", "volume_fraction": 0.3, "weight": 0.8}
    res = _quiet(optimize_design, base | {"boundary_conditions": "test:0"})

    assert res["success"] is True, res
    assert res["design_shape"] == [16, 16, 16]
    assert "ignored_parameters" not in res
    initial = get_initial_design("thermoelastic3d")
    assert initial is not None
    np.testing.assert_allclose(initial, 0.3)

    on_the_design = {**base, "design_description": "optimized design"}
    reused = _quiet(simulate_design, on_the_design)
    default = _quiet(
        simulate_design, on_the_design | {"boundary_conditions": "default"}
    )

    assert "(on boundary_conditions 'test:0', as optimized)" in reused["message"]
    assert reused["structural_compliance"] != default["structural_compliance"]


@pytest.fixture
def frozen_clock(monkeypatch):
    """Every file name gets the same timestamp, as within one millisecond."""
    import datetime as real_datetime

    from src.tools import engibench

    moment = real_datetime.datetime(2026, 12, 28, 12, 0, 0, 123000)

    class Frozen(real_datetime.datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ARG003
            return moment

    monkeypatch.setattr(engibench.datetime, "datetime", Frozen)


@pytest.mark.unit
def test_versioned_paths_differ_across_tool_calls(frozen_clock, tmp_path):  # noqa: ARG001
    """Two tool calls in one millisecond must not share a file name.

    LangGraph runs each tool call in a copy of its caller's context, in sequence
    or on a thread pool. A counter kept in a context variable stayed at 0 in
    every copy, so the second export overwrote the first.
    """
    import contextvars
    from concurrent.futures import ThreadPoolExecutor

    from src.tools.engibench import _build_versioned_path

    def one_call():
        return _build_versioned_path(tmp_path / "x.stl", "beams2d", "_exported")

    in_sequence = [contextvars.copy_context().run(one_call) for _ in range(3)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        in_parallel = list(
            pool.map(lambda _: contextvars.copy_context().run(one_call), range(50))
        )

    names = [path.name for path in in_sequence + in_parallel]
    assert len(set(names)) == len(names)
    assert all(
        name.startswith("beams2d_design_exported_20261228_120000_123_")
        and name.endswith(".stl")
        for name in names
    )


@pytest.mark.unit
@pytest.mark.parametrize("taken_suffix", [".png", ".npy"])
def test_versioned_path_skips_a_name_another_process_took(
    frozen_clock,  # noqa: ARG001
    tmp_path,
    monkeypatch,
    taken_suffix,
):
    """A name already on disk is skipped, and so is one whose .npy is there.

    render_design saves the design as .npy beside its image, so an image name is
    free only if both are.
    """
    import itertools

    from src.tools import engibench

    monkeypatch.setattr(engibench, "_filename_counter", itertools.count())
    stem = "beams2d_design_initial_20261228_120000_123"
    (tmp_path / f"{stem}_0{taken_suffix}").touch()

    path = engibench._build_versioned_path(tmp_path / "x.png", "beams2d", "_initial")

    assert path.name == f"{stem}_1.png"
