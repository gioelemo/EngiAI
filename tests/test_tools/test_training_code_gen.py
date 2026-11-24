"""Tests for src/tools/training_code_gen.py.

Two local-testable workflow tools:

  * ``write_training_script`` -- persists code + a syntax flag. No torch/engibench
    needed; tests redirect the output dir via ``monkeypatch.chdir``.
  * ``validate_training_script`` -- syntax -> section-4 contracts -> family ->
    forward pass. The synthetic candidates here import only ``torch`` (never
    engibench) so they load identically on the GitHub Actions runner, where
    engibench's ``list_problems()`` initializer raises ``AttributeError:
    __file__`` (the same bug the contract_validator tests guard against). Each
    candidate is crafted to isolate one check:

      - a pure-MLP generator passes symbol/signature/forward but fails ``family``,
      - a too-big-kernel generator passes ``family`` but crashes in ``forward``,
      - an upsample-too-small generator passes ``family`` but returns the wrong
        spatial shape.

    The happy path validates the real (un-blanked) source-of-truth and is skipped
    where engibench can't import.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import pytest

from benchmarks.shared.algorithm_contracts import AlgorithmContract
from src.tools.training_code_gen import (
    _check_family_and_forward,
    validate_training_script,
    write_training_script,
)

_SOURCE_OF_TRUTH = (
    Path(__file__).resolve().parents[1].parent
    / "benchmarks"
    / "problems"
    / "training_code_beams2d"
    / "templates"
    / "cgan_cnn_2d"
    / "cgan_cnn_2d.py"
)

# --- Synthetic candidates (torch-only; CI-safe) -----------------------------

_MLP_GENERATOR = textwrap.dedent(
    """
    import torch as th
    from torch import nn

    class NetG(nn.Module):
        def __init__(self, latent_dim, n_conds, design_shape):
            super().__init__()
            self.design_shape = design_shape
            self.lin = nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])

        def forward(self, z, c):
            b = z.shape[0]
            x = th.cat([z.reshape(b, -1), c.reshape(b, -1)], dim=1)
            return self.lin(x).reshape(b, 1, self.design_shape[0], self.design_shape[1])

    Generator = NetG
    """
)

_FORWARD_CRASH_GENERATOR = textwrap.dedent(
    """
    import torch as th
    from torch import nn

    class NetG(nn.Module):
        def __init__(self, latent_dim, n_conds, design_shape):
            super().__init__()
            self.design_shape = design_shape
            # Conv2d kernel 7 over a 1x1 input feature map -> raises at forward.
            self.conv = nn.Conv2d(latent_dim, 1, kernel_size=7)

        def forward(self, z, c):
            return self.conv(z)

    Generator = NetG
    """
)

_WRONG_SHAPE_GENERATOR = textwrap.dedent(
    """
    import torch as th
    from torch import nn

    class NetG(nn.Module):
        def __init__(self, latent_dim, n_conds, design_shape):
            super().__init__()
            self.design_shape = design_shape
            # 1x1 -> 7x7: runs, but the wrong spatial size (not design_shape).
            self.deconv = nn.ConvTranspose2d(latent_dim, 1, kernel_size=7)

        def forward(self, z, c):
            return self.deconv(z)

    Generator = NetG
    """
)

_MULTI_CHANNEL_GENERATOR = textwrap.dedent(
    """
    import torch as th
    from torch import nn
    from torch.nn import functional as F

    class NetG(nn.Module):
        def __init__(self, latent_dim, n_conds, design_shape):
            super().__init__()
            self.design_shape = design_shape
            # out_channels = 3: right spatial dims, but 3x too many values
            # per sample -> the eval's reshape(n_samples, *design_shape) crashes.
            self.deconv = nn.ConvTranspose2d(latent_dim, 3, kernel_size=7)

        def forward(self, z, c):
            out = self.deconv(z)  # (B, 3, 7, 7)
            return F.interpolate(out, size=self.design_shape)  # (B, 3, 50, 100)

    Generator = NetG
    """
)


_NON_MODULE_GENERATOR = textwrap.dedent(
    """
    # Generator constructs fine but is a plain object, not a torch.nn.Module.
    class NetG:
        def __init__(self, latent_dim, n_conds, design_shape):
            self.design_shape = design_shape

    Generator = NetG
    """
)


_TUPLE_RETURN_GENERATOR = textwrap.dedent(
    """
    import torch as th
    from torch import nn

    class NetG(nn.Module):
        def __init__(self, latent_dim, n_conds, design_shape):
            super().__init__()
            self.design_shape = design_shape
            self.deconv = nn.ConvTranspose2d(latent_dim, 1, kernel_size=7)

        def forward(self, z, c):
            # A common PyTorch slip: returning a tuple instead of the tensor.
            return self.deconv(z), c

    Generator = NetG
    """
)


def _write(tmp_path: Path, name: str, code: str) -> Path:
    path = tmp_path / name
    path.write_text(code)
    return path


# --- write_training_script --------------------------------------------------


@pytest.mark.unit
def test_write_training_script_persists_and_reports_syntax(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = "x = 1\ny = 2\n"
    result = write_training_script.invoke({"code": code})

    assert result["success"] is True
    assert result["syntax_ok"] is True
    assert result["syntax_error"] is None
    assert result["num_lines"] == 3  # two assignments + trailing newline line
    written = Path(result["script_path"])
    assert written.exists()
    assert written.read_text() == code
    assert written.parent == Path("outputs") / "training_scripts"
    # Versioned filename: <stem>_<YYYYMMDD_HHMMSS>_<ms>_<counter>.py
    # Default stem is cgan_cnn_2d_candidate.
    assert written.name.startswith("cgan_cnn_2d_candidate_")
    assert written.suffix == ".py"


@pytest.mark.unit
def test_write_training_script_retries_on_path_collision(tmp_path, monkeypatch):
    """An existing file at the chosen versioned path triggers a retry, not an overwrite.

    Models the cross-process race where two processes' independent
    ``itertools.count()`` counters both pick the same path in the same
    millisecond. ``Path.open("x")`` raises ``FileExistsError``; we should
    transparently get a fresh counter and try again, leaving the colliding
    file untouched.
    """
    from src.tools import training_code_gen as tcg

    monkeypatch.chdir(tmp_path)
    output_dir = Path("outputs") / "training_scripts"
    output_dir.mkdir(parents=True, exist_ok=True)

    collision_path = output_dir / "would_collide.py"
    collision_path.write_text("PRE-EXISTING -- must not be overwritten")
    fresh_path = output_dir / "fresh.py"

    # Patch the path-builder to first return the colliding path (forces retry),
    # then a fresh path (succeeds). The fake's signature has to accept the
    # same kwargs (stem, subdir) as the real helper.
    paths = iter([collision_path, fresh_path])

    def _fake_versioned_path(stem: str, subdir: str | None = None) -> Path:  # noqa: ARG001
        return next(paths)

    monkeypatch.setattr(tcg, "_versioned_training_path", _fake_versioned_path)

    result = write_training_script.invoke({"code": "new content\n"})

    assert result["success"] is True
    assert Path(result["script_path"]).name == "fresh.py"
    assert fresh_path.read_text() == "new content\n"
    # The colliding file is untouched.
    assert collision_path.read_text() == "PRE-EXISTING -- must not be overwritten"


@pytest.mark.unit
def test_write_training_script_versions_every_call(tmp_path, monkeypatch):
    """Successive writes produce distinct paths -- no iteration is lost on disk."""
    monkeypatch.chdir(tmp_path)
    paths = {
        write_training_script.invoke({"code": f"x = {i}\n"})["script_path"]
        for i in range(3)
    }
    assert len(paths) == 3, f"expected 3 distinct files, got {paths}"


@pytest.mark.unit
def test_write_training_script_flags_syntax_error_but_still_writes(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    result = write_training_script.invoke({"code": "def broken(:\n    pass\n"})

    # The file is still persisted so the agent can inspect and fix it,
    # but syntax_ok flags the problem.
    assert result["success"] is True
    assert result["syntax_ok"] is False
    assert "SyntaxError" in result["syntax_error"]
    assert Path(result["script_path"]).exists()


@pytest.mark.unit
def test_write_training_script_rejects_empty_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = write_training_script.invoke({"code": "   \n  "})
    assert result["success"] is False
    assert "empty" in result["error"].lower()


@pytest.mark.unit
def test_write_training_script_groups_iterations_by_subdir(tmp_path, monkeypatch):
    """``subdir`` lands the file under outputs/training_scripts/<subdir>/."""
    monkeypatch.chdir(tmp_path)
    result = write_training_script.invoke({"code": "x = 1\n", "subdir": "t2-terse"})
    written = Path(result["script_path"])
    assert written.parent == Path("outputs") / "training_scripts" / "t2-terse"
    assert written.exists()
    assert written.name.startswith("cgan_cnn_2d_candidate_")


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_subdir",
    ["../escape", "a/b", "with space", "$(whoami)", "back\\slash", ""],
)
def test_write_training_script_rejects_unsafe_subdir(tmp_path, monkeypatch, bad_subdir):
    """Unsafe ``subdir`` (traversal, separators, metacharacters) is rejected."""
    monkeypatch.chdir(tmp_path)
    result = write_training_script.invoke({"code": "x = 1\n", "subdir": bad_subdir})
    assert result["success"] is False
    assert "Unsafe subdir" in result["error"]
    # Nothing written: the validator rejected before touching disk.
    assert not (Path("outputs") / "training_scripts").exists() or not list(
        (Path("outputs") / "training_scripts").rglob("*.py")
    )


@pytest.mark.unit
@pytest.mark.parametrize("bad_filename", [".py", "..py", "...", "."])
def test_write_training_script_dotfile_filename_falls_back_to_canonical_stem(
    tmp_path, monkeypatch, bad_filename
):
    """Pathological dotfile-style filenames don't produce hidden output files.

    ``Path(".py").stem == ".py"`` (Python's dotfile convention), so without
    guarding it the output would be ``.py_<timestamp>.py`` -- a hidden file
    the agent can't easily inspect. Fall back to the canonical stem instead.
    """
    monkeypatch.chdir(tmp_path)
    result = write_training_script.invoke({"code": "x = 1\n", "filename": bad_filename})
    written = Path(result["script_path"])
    assert written.exists()
    assert written.name.startswith("cgan_cnn_2d_candidate_"), written.name
    # Not a hidden file.
    assert not written.name.startswith(".")


@pytest.mark.unit
def test_write_training_script_normalizes_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # A directory part is dropped, a missing suffix is added, and the
    # caller-provided stem prefixes the timestamped versioned name.
    result = write_training_script.invoke(
        {"code": "x = 1\n", "filename": "/etc/evil/my_script"}
    )
    written = Path(result["script_path"])
    assert written.name.startswith("my_script_")
    assert written.suffix == ".py"
    assert written.parent == Path("outputs") / "training_scripts"


@pytest.mark.unit
def test_write_training_script_rejects_placeholder(tmp_path, monkeypatch):
    """A natural-language placeholder (the agent's incremental-edit attempt) is
    rejected with an instructive error -- no junk file is written."""
    monkeypatch.chdir(tmp_path)
    result = write_training_script.invoke(
        {"code": "<the previous full script with DataLoader num_workers=0>\n"}
    )
    assert result["success"] is False
    assert "placeholder" in result["error"].lower()
    assert "verbatim" in result["error"].lower()
    # Nothing persisted.
    assert not list((tmp_path / "outputs" / "training_scripts").glob("**/*.py"))


@pytest.mark.unit
def test_write_training_script_rejects_ellipsis_stub(tmp_path, monkeypatch):
    """A syntactically-valid skeleton with a `...`-stub body is rejected -- a
    plain syntax check would pass it (this is the gpt-5.4-mini failure mode)."""
    monkeypatch.chdir(tmp_path)
    code = "import torch\n\n\nclass NetG(torch.nn.Module):\n    ...\n"
    result = write_training_script.invoke({"code": code})
    assert result["success"] is False
    assert "stub body" in result["error"]
    assert "NetG" in result["error"]


@pytest.mark.unit
def test_write_training_script_accepts_complete_file(tmp_path, monkeypatch):
    """A complete file with real bodies (no placeholder, no `...` stub) is written
    -- the guard must not false-positive on a genuine candidate."""
    monkeypatch.chdir(tmp_path)
    code = (
        "import torch\n\n\n"
        "class NetG(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = torch.nn.Linear(10, 10)\n\n"
        "    def forward(self, z):\n"
        "        return self.fc(z)\n"
    )
    result = write_training_script.invoke({"code": code})
    assert result["success"] is True
    assert result["syntax_ok"] is True


# --- validate_training_script: syntax ---------------------------------------


@pytest.mark.unit
def test_validate_missing_file():
    result = validate_training_script.invoke({"script_path": "does_not_exist.py"})
    assert result["success"] is False
    # Same shape as every other return: a missing file is a failed precondition
    # check, not a divergent error-only dict, so result["checks"] never KeyErrors.
    assert result["failed"] == ["file_found"]
    assert result["checks"]["file_found"]["ok"] is False
    assert "not found" in result["message"]


@pytest.mark.unit
def test_validate_syntax_error_short_circuits(tmp_path):
    path = _write(tmp_path, "bad_syntax.py", "def broken(:\n    pass\n")
    result = validate_training_script.invoke({"script_path": str(path)})

    assert result["success"] is False
    assert result["failed"] == ["syntax"]
    # The other checks aren't even attempted -- one clear signal.
    assert set(result["checks"]) == {"syntax"}
    assert result["checks"]["syntax"]["ok"] is False


# --- validate_training_script: problem_id / algorithm_id ---------------------


@pytest.mark.unit
def test_validate_unknown_problem_id_short_circuits(tmp_path):
    """An unknown problem_id is reported as a single ``problem_lookup`` check.

    Guards against a confusing cascade where the downstream contracts all
    fail with vague errors because the validator can't pick a problem
    contract. The lookup error names the bad id and lists the available
    ones so the caller can correct it immediately.
    """
    path = _write(tmp_path, "any.py", "x = 1\n")
    result = validate_training_script.invoke(
        {"script_path": str(path), "problem_id": "not_a_real_problem"}
    )
    assert result["success"] is False
    assert result["failed"] == ["problem_lookup"]
    assert set(result["checks"]) == {"problem_lookup"}
    assert "not_a_real_problem" in result["checks"]["problem_lookup"]["detail"]


@pytest.mark.unit
def test_validate_unknown_algorithm_id_short_circuits(tmp_path):
    """An unknown algorithm_id is reported as a single ``algorithm_lookup`` check."""
    path = _write(tmp_path, "any.py", "x = 1\n")
    result = validate_training_script.invoke(
        {"script_path": str(path), "algorithm_id": "not_a_real_algo"}
    )
    assert result["success"] is False
    assert result["failed"] == ["algorithm_lookup"]
    assert set(result["checks"]) == {"algorithm_lookup"}
    assert "not_a_real_algo" in result["checks"]["algorithm_lookup"]["detail"]


@pytest.mark.unit
def test_validate_derives_algorithm_from_filename_stem(tmp_path):
    """With no explicit algorithm_id, the algorithm is inferred from the
    candidate's filename stem -- so a diffusion-named candidate is checked
    against the diffusion contract, not the cGAN default. Matches
    generate_training_slurm's stem-based --algo derivation, so the filename stem
    is the single source of truth across write -> validate -> submit.

    The symbol check's detail names the contract's expected primary class, which
    reveals which algorithm contract was selected.
    """
    diff = _write(tmp_path, "diffusion_2d_cond_candidate.py", "x = 1\n")
    res_diff = validate_training_script.invoke(
        {"script_path": str(diff), "run_local_dryrun": False}
    )
    # Diffusion contract selected from the stem -> looks for UNet2DConditionModel.
    assert "UNet2DConditionModel" in res_diff["checks"]["symbol"]["detail"]

    cgan = _write(tmp_path, "cgan_cnn_2d_candidate.py", "x = 1\n")
    res_cgan = validate_training_script.invoke(
        {"script_path": str(cgan), "run_local_dryrun": False}
    )
    # cGAN contract -> looks for Generator.
    assert "Generator" in res_cgan["checks"]["symbol"]["detail"]


@pytest.mark.unit
def test_validate_unrecognized_stem_falls_back_to_cgan(tmp_path):
    """A candidate whose stem isn't a supported-algorithm prefix falls back to
    the cGAN default (preserving historical behaviour)."""
    path = _write(tmp_path, "my_run_v2.py", "x = 1\n")
    result = validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": False}
    )
    assert "Generator" in result["checks"]["symbol"]["detail"]


@pytest.mark.unit
def test_validate_explicit_algorithm_id_overrides_stem(tmp_path):
    """An explicit algorithm_id wins over the filename-stem inference."""
    # diffusion-named file, but explicitly validated as cGAN.
    path = _write(tmp_path, "diffusion_2d_cond_candidate.py", "x = 1\n")
    result = validate_training_script.invoke(
        {
            "script_path": str(path),
            "algorithm_id": "cgan_cnn_2d",
            "run_local_dryrun": False,
        }
    )
    assert "Generator" in result["checks"]["symbol"]["detail"]


@pytest.mark.unit
def test_validate_with_gan_2d_uses_gan_mlp_handler(tmp_path):
    """A pure-MLP candidate validated under ``algorithm_id="gan_2d"`` passes
    the family check (gan_2d's GanMlpHandler accepts MLPs); the same
    candidate fails the family check under the default cgan_cnn_2d
    (CGanCnnHandler requires Conv*). Proves the dispatcher routes via the
    new algorithm_id kwarg.
    """
    # Minimal MLP candidate matching gan_2d's (latent_dim, design_shape)
    # constructor + (z,) forward signature.
    src = textwrap.dedent(
        """
        import numpy as np
        import torch as th
        from torch import nn

        class Generator(nn.Module):
            def __init__(self, latent_dim, design_shape):
                super().__init__()
                self.design_shape = design_shape
                self.lin = nn.Linear(latent_dim, int(np.prod(design_shape)))

            def forward(self, z):
                return self.lin(z).view(z.size(0), *self.design_shape)
        """
    )
    path = _write(tmp_path, "gan2d_like.py", src)

    # Under gan_2d, the family check passes (GanMlpHandler -- MLP is fine).
    result_gan = validate_training_script.invoke(
        {"script_path": str(path), "algorithm_id": "gan_2d", "run_local_dryrun": False}
    )
    assert result_gan["checks"]["family"]["ok"] is True, result_gan["checks"]["family"]
    assert "linear_layers" in result_gan["checks"]["family"]

    # Under the default cgan_cnn_2d, the family check fails (CGanCnnHandler --
    # the candidate doesn't take an n_conds kwarg, so construction fails).
    result_cgan_cnn = validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": False}
    )
    # Either construction (no n_conds) or family check (no Conv) fails.
    assert result_cgan_cnn["success"] is False


# --- validate_training_script: family vs forward isolation ------------------


@pytest.mark.unit
def test_validate_mlp_generator_fails_family_not_forward(tmp_path):
    path = _write(tmp_path, "mlp_gen.py", _MLP_GENERATOR)
    result = validate_training_script.invoke({"script_path": str(path)})

    checks = result["checks"]
    # An MLP constructs and forwards to the right shape ...
    assert checks["symbol"]["ok"] is True
    assert checks["signature"]["ok"] is True
    assert checks["forward_pass"]["ok"] is True
    # ... but it's the wrong algorithm family.
    assert checks["family"]["ok"] is False
    assert checks["family"]["conv_layers"] == []
    assert "family" in result["failed"]
    assert result["success"] is False


@pytest.mark.unit
def test_validate_too_big_kernel_passes_family_crashes_forward(tmp_path):
    path = _write(tmp_path, "crash_gen.py", _FORWARD_CRASH_GENERATOR)
    result = validate_training_script.invoke({"script_path": str(path)})

    checks = result["checks"]
    # A conv layer is present, so the family check is satisfied ...
    assert checks["family"]["ok"] is True
    assert checks["family"]["conv_layers"] == ["Conv2d"]
    # ... but the forward pass raises (kernel larger than the 1x1 input).
    assert checks["forward_pass"]["ok"] is False
    assert "forward pass raised" in checks["forward_pass"]["detail"]
    assert "forward_pass" in result["failed"]


@pytest.mark.unit
def test_validate_wrong_output_shape_fails_forward(tmp_path):
    path = _write(tmp_path, "wrong_shape_gen.py", _WRONG_SHAPE_GENERATOR)
    result = validate_training_script.invoke({"script_path": str(path)})

    checks = result["checks"]
    assert checks["family"]["ok"] is True
    # Forward runs but the spatial dims are 7x7, not (50, 100).
    assert checks["forward_pass"]["ok"] is False
    assert checks["forward_pass"]["output_shape"][-2:] == [7, 7]
    assert "not reshapeable" in checks["forward_pass"]["detail"]


@pytest.mark.unit
def test_validate_multi_channel_output_fails_forward(tmp_path):
    """An out_channels != 1 generator has the right spatial dims but 3x the values.

    Right family, right H/W, but the eval companion's
    reshape(n_samples, *design_shape) needs exactly design_shape[0]*design_shape[1]
    values per sample -- so this must fail the forward (reshapeability) check.
    """
    path = _write(tmp_path, "multi_channel_gen.py", _MULTI_CHANNEL_GENERATOR)
    result = validate_training_script.invoke({"script_path": str(path)})

    checks = result["checks"]
    assert checks["family"]["ok"] is True
    # Spatial dims are correct (50, 100) ...
    assert checks["forward_pass"]["output_shape"][-2:] == [50, 100]
    # ... but there are 3 channels, so per-sample value count is 3x too big.
    assert checks["forward_pass"]["ok"] is False
    assert "reshapeable" in checks["forward_pass"]["detail"]
    assert "forward_pass" in result["failed"]


@pytest.mark.unit
def test_validate_tuple_return_fails_forward_preserves_family(tmp_path):
    """A generator returning a tuple fails forward cleanly, family stays correct.

    The non-Tensor return is handled inside the forward check (not via the
    caller's catch-all backstop), so the already-computed family result -- the
    generator IS convolutional -- is preserved rather than blanked.
    """
    path = _write(tmp_path, "tuple_return_gen.py", _TUPLE_RETURN_GENERATOR)
    result = validate_training_script.invoke({"script_path": str(path)})

    checks = result["checks"]
    assert checks["family"]["ok"] is True  # preserved, not collateral damage
    assert checks["family"]["conv_layers"] == ["ConvTranspose2d"]
    assert checks["forward_pass"]["ok"] is False
    assert "returned tuple" in checks["forward_pass"]["detail"]


@pytest.mark.unit
def test_validate_non_module_generator_fails_cleanly(tmp_path):
    """A Generator that constructs but isn't an nn.Module fails -- doesn't crash.

    Calling gen.eval() / gen.modules() on a non-Module would raise
    AttributeError; the validator must return a structured failing check
    instead of propagating it.
    """
    path = _write(tmp_path, "non_module_gen.py", _NON_MODULE_GENERATOR)
    result = validate_training_script.invoke({"script_path": str(path)})

    checks = result["checks"]
    assert checks["family"]["ok"] is False
    assert checks["forward_pass"]["ok"] is False
    assert "not a torch.nn.Module" in checks["family"]["detail"]
    assert "family" in result["failed"]


@pytest.mark.unit
def test_validate_reports_all_eight_check_names(tmp_path):
    """A full validation reports all eight checks (the 7 static ones + dryrun)."""
    path = _write(tmp_path, "mlp_named.py", _MLP_GENERATOR)
    # opt-out keeps this test fast and CI-safe (the subprocess would need
    # engibench-loadable data; we just want to inspect the check key set).
    result = validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": False}
    )
    assert set(result["checks"]) == {
        "syntax",
        "symbol",
        "signature",
        "checkpoint",
        "artifact_name",
        "family",
        "forward_pass",
        "local_dryrun",
    }


@pytest.mark.unit
def test_validate_local_dryrun_skipped_when_earlier_check_fails(tmp_path):
    """A failing static check skips the expensive subprocess (and credits no penalty).

    The synthetic MLP fails ``family`` (no Conv2d/ConvTranspose2d). The dryrun
    must NOT run -- subprocess cost is wasted when a cheaper check already gave
    a verdict -- and must not be in ``failed`` (the original failure already is).
    """
    path = _write(tmp_path, "mlp_skip.py", _MLP_GENERATOR)
    result = validate_training_script.invoke({"script_path": str(path)})
    assert result["checks"]["local_dryrun"]["ok"] is True
    assert "skipped" in result["checks"]["local_dryrun"]["detail"]
    assert "local_dryrun" not in result["failed"]
    # The original failure (family) is still reported.
    assert "family" in result["failed"]


@pytest.mark.unit
def test_validate_local_dryrun_opt_out(tmp_path):
    """``run_local_dryrun=False`` skips the subprocess and is not a failure."""
    path = _write(tmp_path, "mlp_optout.py", _MLP_GENERATOR)
    result = validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": False}
    )
    assert result["checks"]["local_dryrun"]["ok"] is True
    assert "opt-out" in result["checks"]["local_dryrun"]["detail"]


@pytest.mark.unit
def test_validate_local_dryrun_failure_propagates(monkeypatch):
    """A failing dryrun lands in ``failed``, flips ``success``, and surfaces in ``message``.

    The synthetic candidates all fail an earlier static check (which skips the
    dryrun), so to exercise the *failed-dryrun* aggregation path we need a
    candidate that passes the seven static checks. The source-of-truth does --
    monkeypatch ``_run_local_dryrun`` to inject a failure, isolating this test
    to the aggregator (no subprocess spawn, runs in milliseconds). Guards the
    engibench import for CI parity.
    """
    try:
        import engibench.utils.all_problems  # noqa: F401
    except Exception as e:  # pragma: no cover - environment-specific guard
        pytest.skip(f"engibench.utils.all_problems is not importable: {e}")

    from src.tools import training_code_gen as tcg

    monkeypatch.setattr(
        tcg,
        "_run_local_dryrun",
        lambda _path, problem_id, *, force_single_worker=True: {  # noqa: ARG005
            "ok": False,
            "detail": "injected dryrun failure",
        },
    )

    result = validate_training_script.invoke(
        {"script_path": str(_SOURCE_OF_TRUTH), "run_local_dryrun": True}
    )

    # The static checks pass; only the (injected) dryrun fails.
    assert result["failed"] == ["local_dryrun"]
    assert result["success"] is False
    assert result["checks"]["local_dryrun"]["ok"] is False
    assert "injected dryrun failure" in result["message"]


@pytest.mark.unit
def test_validate_dryrun_threads_problem_id_to_subprocess(monkeypatch):
    """``problem_id`` flows through validate_training_script -> _run_local_dryrun.

    Captures the value the dryrun sees rather than the subprocess ``--problem-id``
    flag itself (we'd need a real engibench install + subprocess to exercise
    the flag). Guards a regression where a future refactor drops the kwarg.
    """
    try:
        import engibench.utils.all_problems  # noqa: F401
    except Exception as e:  # pragma: no cover - environment-specific guard
        pytest.skip(f"engibench.utils.all_problems is not importable: {e}")

    from src.tools import training_code_gen as tcg

    captured: dict[str, object] = {}

    def _capture(_path, problem_id, *, force_single_worker=True):
        captured["problem_id"] = problem_id
        captured["force_single_worker"] = force_single_worker
        return {"ok": True, "detail": "captured"}

    monkeypatch.setattr(tcg, "_run_local_dryrun", _capture)

    validate_training_script.invoke(
        {
            "script_path": str(_SOURCE_OF_TRUTH),
            "run_local_dryrun": True,
            "problem_id": "photonics2d",
        }
    )

    assert captured["problem_id"] == "photonics2d"
    # The source-of-truth is a fill-tier (non-agent-declared) candidate, whose
    # preserved B1 Args define --n-cpu, so single-worker loading is forced on.
    assert captured["force_single_worker"] is True


@pytest.mark.unit
def test_dryrun_argv_forces_single_worker(monkeypatch, tmp_path):
    """``_run_local_dryrun`` appends ``--n-cpu 0`` iff ``force_single_worker``.

    A candidate's idiomatic ``num_workers=args.n_cpu`` spawns DataLoader workers
    that crash opaquely under macOS ``spawn``, before any candidate code runs;
    forcing ``--n-cpu 0`` loads the same data in-process. Captures the argv via a
    fake ``subprocess.run`` so the test never spawns (fast + CI-safe on Linux).
    """
    from types import SimpleNamespace

    from src.tools import training_code_gen as tcg

    script = tmp_path / "cand.py"
    script.write_text("pass\n")
    seen: dict[str, list[str]] = {}

    def _fake_run(argv, **_kw):
        seen["argv"] = list(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(tcg.subprocess, "run", _fake_run)

    tcg._run_local_dryrun(script, "beams2d", force_single_worker=True)
    argv = seen["argv"]
    assert "--n-cpu" in argv and argv[argv.index("--n-cpu") + 1] == "0"

    tcg._run_local_dryrun(script, "beams2d", force_single_worker=False)
    assert "--n-cpu" not in seen["argv"]


@pytest.mark.unit
def test_dryrun_keeps_wandb_data_in_its_tempdir(monkeypatch, tmp_path):
    """``WANDB_DATA_DIR`` points inside the dryrun's tempdir, whatever the user set.

    wandb stages every ``log_artifact`` file under ``<data dir>/artifacts/staging``
    and an offline run never uploads it, so a data dir outside the tempdir kept
    every dryrun's checkpoints forever.
    """
    from types import SimpleNamespace

    from src.tools import training_code_gen as tcg

    script = tmp_path / "cand.py"
    script.write_text("pass\n")
    monkeypatch.setenv("WANDB_DATA_DIR", str(tmp_path / "users-own-data-dir"))
    seen: dict[str, Any] = {}

    def _fake_run(_argv, **kw):
        seen.update(kw)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(tcg.subprocess, "run", _fake_run)
    tcg._run_local_dryrun(script, "beams2d")

    data_dir = Path(seen["env"]["WANDB_DATA_DIR"])
    assert data_dir.is_relative_to(seen["cwd"])
    assert seen["env"]["WANDB_MODE"] == "offline"


@pytest.mark.slow
def test_offline_artifacts_are_staged_inside_the_dryrun(monkeypatch, tmp_path):
    """A real offline ``log_artifact`` stages into the dryrun's tempdir, then goes.

    Runs wandb for real, so it checks the variable wandb actually reads rather
    than the name this module sets.
    """
    from src.tools import training_code_gen as tcg

    users_data_dir = tmp_path / "users-own-data-dir"
    report = tmp_path / "report.json"
    monkeypatch.setenv("WANDB_DATA_DIR", str(users_data_dir))
    monkeypatch.setenv("ENGIAI_TEST_REPORT", str(report))
    script = tmp_path / "logs_an_artifact.py"
    script.write_text(
        "import json, os, pathlib\n"
        "import wandb\n"
        "from wandb.sdk.artifacts.staging import get_staging_dir\n"
        "run = wandb.init(project='engiai-dryrun-staging-test')\n"
        "pathlib.Path('model.pth').write_bytes(b'0' * 1024)\n"
        "artifact = wandb.Artifact('model', type='model')\n"
        "artifact.add_file('model.pth')\n"
        "run.log_artifact(artifact)\n"
        "staging = get_staging_dir()\n"
        "pathlib.Path(os.environ['ENGIAI_TEST_REPORT']).write_text(\n"
        "    json.dumps({'staging': staging, 'staged': os.listdir(staging)}))\n"
        "run.finish()\n"
    )

    result = tcg._run_local_dryrun(script, "beams2d")

    assert result["ok"], result["detail"]
    seen = json.loads(report.read_text())
    assert seen["staged"], "the script staged nothing, so the test proves nothing"
    staging = Path(seen["staging"])
    assert staging.name == "staging"
    assert "engiai_local_dryrun_" in str(staging)
    assert not staging.exists(), "the tempdir, and the staged copy, outlived the dryrun"
    assert not (users_data_dir / "artifacts" / "staging").exists()


@pytest.mark.unit
def test_dryrun_draws_the_image_grid_once(monkeypatch, tmp_path):
    """``--sample-interval`` must exceed one epoch's batches at ``--batch-size 4``.

    The template draws a 25-design grid whenever ``batches_done %
    sample_interval == 0``. Batch 0 always qualifies, which is the coverage the
    dryrun wants; an interval of 1 also redrew it after each of beams2d's 970
    batches, which was 423 s of a 457 s CPU dryrun and timed the run out on CI.
    """
    from types import SimpleNamespace

    from src.tools import training_code_gen as tcg

    script = tmp_path / "cand.py"
    script.write_text("pass\n")
    seen: dict[str, list[str]] = {}

    def _fake_run(argv, **_kw):
        seen["argv"] = list(argv)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(tcg.subprocess, "run", _fake_run)
    tcg._run_local_dryrun(script, "beams2d", force_single_worker=True)
    argv = seen["argv"]

    batch_size = int(argv[argv.index("--batch-size") + 1])
    interval = int(argv[argv.index("--sample-interval") + 1])
    # More batches than a 10^6-sample epoch has at this batch size; beams2d's
    # training split is 3,880 samples, photonics2d's smaller.
    assert interval > 10**6 // batch_size


# --- validate_training_script: happy path on the real source-of-truth -------


@pytest.mark.unit
def test_validate_unblanked_source_of_truth_passes_everything():
    """The real (un-blanked) cGAN training file passes every static check.

    Imports engibench (top-level ``from engibench.utils.all_problems import
    BUILTIN_PROBLEMS``); on the Linux CI runner that raises ``AttributeError:
    __file__``, so skip there -- same guard as the contract_validator tests.

    Opts out of ``local_dryrun`` to keep the test fast (~0.5s vs ~30-60s for a
    full one-epoch subprocess run); the slow variant below exercises that
    explicitly.
    """
    try:
        import engibench.utils.all_problems  # noqa: F401
    except Exception as e:  # pragma: no cover - environment-specific guard
        pytest.skip(f"engibench.utils.all_problems is not importable: {e}")

    result = validate_training_script.invoke(
        {"script_path": str(_SOURCE_OF_TRUTH), "run_local_dryrun": False}
    )

    assert result["success"] is True, result["message"]
    assert result["failed"] == []
    assert result["checks"]["family"]["ok"] is True
    assert result["checks"]["forward_pass"]["ok"] is True
    # The reference generator is convolutional (ConvTranspose2d upsampling).
    assert "ConvTranspose2d" in result["checks"]["family"]["conv_layers"]
    assert result["checks"]["forward_pass"]["output_shape"][-2:] == [50, 100]


@pytest.mark.slow
def test_validate_local_dryrun_passes_source_of_truth():
    """End-to-end: a 1-epoch local subprocess run of the canonical file completes.

    Slowest test in the file (~30-60s on CPU + an HF dataset download on first
    invocation). Marked slow so it only runs with `-m slow`. Validates that the
    subprocess plumbing (env, cwd, args, timeout) actually works end-to-end
    against real engibench data -- the equivalent of what bit the user on the
    cluster before this check existed.
    """
    try:
        import engibench.utils.all_problems  # noqa: F401
    except Exception as e:  # pragma: no cover - environment-specific guard
        pytest.skip(f"engibench.utils.all_problems is not importable: {e}")

    result = validate_training_script.invoke(
        {"script_path": str(_SOURCE_OF_TRUTH), "run_local_dryrun": True}
    )
    assert result["checks"]["local_dryrun"]["ok"] is True, result["checks"][
        "local_dryrun"
    ]["detail"]
    assert result["success"] is True, result["message"]


# ---------------------------------------------------------------------------
# Contract-driven _check_family_and_forward (PR 2). The function now
# consumes an AlgorithmContract for class-name lookup instead of the
# hard-coded "Generator". These tests verify both the happy path and
# the explicit NotImplementedError for non-cgan/gan families (the
# explicit guard catches a non-cgan contract reaching cgan-shaped code
# rather than silently passing the wrong check).
# ---------------------------------------------------------------------------


def _make_cgan_contract(class_name: str = "MyGen") -> AlgorithmContract:
    # Algo name carries the ``_cnn_`` substring so the dispatcher routes
    # this contract to CGanCnnHandler (the candidate below is a Conv
    # generator with the spatial-z, conditional cgan_cnn shape).
    return AlgorithmContract(
        algo="fake_cgan_cnn_2d",
        family="cgan",
        model_types=("mygen", "discriminator"),
        class_names={"mygen": class_name, "discriminator": "Discriminator"},
        primary_model_type="mygen",
    )


@pytest.mark.unit
def test_check_family_and_forward_uses_contract_class_name(tmp_path: Path) -> None:
    """``_check_family_and_forward`` looks up the contract's class name.

    The candidate exposes ``MyGen`` (NOT ``Generator``); under a contract
    whose ``class_names[primary_model_type]`` is ``"MyGen"``, the family
    + forward checks resolve it. Under the default cgan_cnn_2d contract
    (looking for ``"Generator"``), they skip with "no Generator symbol".
    """
    src = textwrap.dedent(
        """
        import torch as th
        from torch import nn

        class MyGen(nn.Module):
            def __init__(self, latent_dim, n_conds, design_shape):
                super().__init__()
                self.design_shape = design_shape
                self.deconv = nn.ConvTranspose2d(latent_dim, 1, kernel_size=(50, 100))

            def forward(self, z, c):
                return self.deconv(z)
        """
    )
    path = _write(tmp_path, "mygen_candidate.py", src)
    # Import via the same path the validator uses so we don't duplicate
    # the engibench-priming dance here.
    from benchmarks.shared.contract_validator import (
        _import_candidate,
    )

    mod = _import_candidate(path)

    contract = _make_cgan_contract(class_name="MyGen")
    family, forward = _check_family_and_forward(
        mod,
        latent_dim=32,
        n_conds=4,
        design_shape=(50, 100),
        contract=contract,
    )
    assert family["ok"] is True
    assert "ConvTranspose2d" in family["conv_layers"]
    assert forward["ok"] is True
    assert forward["output_shape"][-2:] == [50, 100]

    # Under the default (cgan_cnn_2d, class_name="Generator") the same
    # module is skipped cleanly -- no Generator symbol.
    family_default, forward_default = _check_family_and_forward(
        mod,
        latent_dim=32,
        n_conds=4,
        design_shape=(50, 100),
    )
    assert family_default["ok"] is False
    assert "Generator" in family_default["detail"]
    assert forward_default["ok"] is False


@pytest.mark.unit
def test_check_family_and_forward_skips_numel_check_for_pixelcnn() -> None:
    """PixelCNN++ forward produces mixture-of-logistics distribution
    parameters with shape ``(B, 3*nr_logistic_mix, H, W)`` -- the eval
    companion samples autoregressively then reshapes the *post-sampling*
    tensor to ``design_shape``. The raw forward output cannot satisfy
    ``numel == B * prod(design_shape)`` by construction.

    Without the pixelcnn skip-branch, validate_training_script would
    deterministically report ``forward_pass.ok = False`` on a correctly
    trained PixelCNN candidate. Pins the skip so a future refactor
    can't silently regress this -- the consequence would be every
    PixelCNN training script the agent generates being misjudged.
    """
    from benchmarks.shared.algorithm_contracts import ALGORITHM_MANIFEST
    from benchmarks.shared.contract_validator import _import_candidate

    # The real engiopt source -- a candidate that ANY agent producing a
    # correct pixel_cnn_pp_2d training script should match.
    engiopt = pytest.importorskip("engiopt")
    src_path = (
        Path(engiopt.__file__).parent
        / "generators"
        / "pixel_cnn_pp_2d"
        / "pixel_cnn_pp_2d.py"
    )
    if not src_path.exists():
        pytest.skip(f"engiopt pixel_cnn_pp_2d source not found at {src_path}")

    mod = _import_candidate(src_path)
    contract = ALGORITHM_MANIFEST["pixel_cnn_pp_2d"]

    # 16x16 keeps the test fast -- the numel mismatch is independent of
    # design_shape size.
    family, forward = _check_family_and_forward(
        mod,
        latent_dim=32,
        n_conds=2,
        design_shape=(16, 16),
        contract=contract,
    )
    assert family["ok"] is True, family["detail"]
    assert forward["ok"] is True, forward["detail"]
    # The detail message names the architecture so the user understands
    # why the numel check was skipped.
    assert "PixelCNN" in forward["detail"]
    assert "mixture-of-logistics" in forward["detail"]


@pytest.mark.unit
def test_check_family_and_forward_rejects_unsupported_family() -> None:
    """A contract without a registered :class:`FamilyHandler` raises ``NotImplementedError``.

    Guards against an unhandled-family contract reaching this
    function and accidentally being judged by the cGAN-CNN family's
    spatial-z assertions. PR 8 closes the last engiopt handler gap
    (pixelcnn + diffusion_1d); the fixture retargets to the
    ``surrogate`` placeholder family for "anything we haven't
    shipped". (Prior retargets: diffusion -> vqgan (PR 5) -> pixelcnn
    (PR 6/7) -> surrogate (PR 8).)
    """
    unsupported_contract = AlgorithmContract(
        algo="fake_surrogate",
        family="surrogate",
        model_types=("model",),
        class_names={"model": "Sampler"},
        primary_model_type="model",
    )
    with pytest.raises(NotImplementedError, match="No FamilyHandler"):
        _check_family_and_forward(
            object(),  # mod isn't reached -- the guard fires first.
            latent_dim=32,
            n_conds=4,
            design_shape=(50, 100),
            contract=unsupported_contract,
        )


# --- validate_training_script: T6 v2 (agent-declared interface) --------------
_V2_VALIDATE_CANDIDATE = """
import torch as th
from torch import nn

CONTRACT = {
    "family": "cvae_flat",
    "model_class": "CVAE",
    "conditioning_layout": "flat_2d",
    "checkpoint_filename": "weights.pth",
    "checkpoint_key": "net",
    "artifact_suffix": "model",
    "sample_args": ["model", "conditions", "n_samples", "latent_dim", "design_shape", "device"],
    "latent_dim": 8,
}


class CVAE(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.design_shape = tuple(design_shape)
        self.dec = nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])

    def forward(self, z, c):  # FLAT conditioning -- crashes on a spatial tensor
        x = th.cat([z, c], dim=1)
        return th.sigmoid(self.dec(x)).view(z.shape[0], *self.design_shape)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    z = th.randn(n_samples, latent_dim, device=device)
    with th.no_grad():
        return model(z, conditions)


if __name__ == "__main__":  # not executed on validate-import; only scanned statically
    import argparse

    import wandb

    p = argparse.ArgumentParser()
    p.add_argument("--problem-id")
    p.add_argument("--algo")
    p.add_argument("--seed")
    args = p.parse_args()
    model = CVAE(8, 4, (50, 100))
    th.save({"net": model.state_dict()}, CONTRACT["checkpoint_filename"])
    art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
    art.add_file(CONTRACT["checkpoint_filename"])
    wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])
"""


@pytest.mark.unit
def test_validate_training_script_v2_agent_declared(tmp_path: Path) -> None:
    """A T6 v2 candidate (top-level CONTRACT, novel family, flat conditioning, own
    checkpoint key) validates end-to-end under its agent-declared contract: the
    build-based checks + the routed/name-bound sample check pass, and family +
    forward_pass are SKIPPED (no FamilyHandler for a novel family; the sample check
    exercises the forward path instead)."""
    path = _write(tmp_path, "cvae_flat_candidate.py", _V2_VALIDATE_CANDIDATE)
    result = validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": False, "require_sample": True}
    )
    checks = result["checks"]
    assert checks["signature"]["ok"], checks["signature"]  # built via agent constructor
    assert checks["checkpoint"]["ok"], checks["checkpoint"]  # round-trips under 'net'
    assert checks["artifact_name"]["ok"], checks["artifact_name"]
    assert checks["sample"]["ok"], checks["sample"]  # flat routed + `conditions` bound
    # family + forward_pass are non-applicable for a novel family -> skipped ok.
    assert checks["family"]["ok"] and "agent-declared" in checks["family"]["detail"]
    assert checks["forward_pass"]["ok"]
    assert "agent-declared" in checks["forward_pass"]["detail"]
    assert result["success"], result


@pytest.mark.unit
def test_validate_training_script_v2_forces_sample_check(tmp_path: Path) -> None:
    """A v2 candidate has NO static forward verification (family/forward skipped), so
    the sample check is forced ON even when the caller passes require_sample=False --
    a novel family can't be reported valid with an entirely unchecked forward."""
    path = _write(tmp_path, "cvae_flat_candidate.py", _V2_VALIDATE_CANDIDATE)
    result = validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": False, "require_sample": False}
    )
    assert "sample" in result["checks"]  # forced on despite require_sample=False
    assert result["checks"]["sample"]["ok"], result["checks"]["sample"]


@pytest.mark.unit
def test_validate_dryrun_skips_single_worker_for_agent_declared(
    tmp_path: Path, monkeypatch
) -> None:
    """A T6 v2 (agent-declared) candidate does NOT get ``--n-cpu 0`` forced.

    Its author-written Args aren't guaranteed to expose ``--n-cpu`` (the SLURM
    runner never passes it, and only the fill tiers keep the preserved B1 Args
    that define it), so forcing the flag would false-fail the dryrun on an
    unrecognized argument. The guard is ``force_single_worker=not
    contract.agent_declared``."""
    from src.tools import training_code_gen as tcg

    path = _write(tmp_path, "cvae_flat_candidate.py", _V2_VALIDATE_CANDIDATE)
    captured: dict[str, object] = {}

    # problem_id must keep its name: the call site passes it by keyword.
    def _capture(_path, problem_id, *, force_single_worker=True):  # noqa: ARG001
        captured["force_single_worker"] = force_single_worker
        return {"ok": True, "detail": "captured"}

    monkeypatch.setattr(tcg, "_run_local_dryrun", _capture)
    validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": True, "require_sample": True}
    )
    assert captured["force_single_worker"] is False


@pytest.mark.unit
def test_t6v2_boilerplate_verbatim_candidate_validates(tmp_path: Path) -> None:
    """Regression-lock the t6v2 BOILERPLATE's own shape: fill its marked section with a
    trivial model + sample (keeping the CONTRACT, the literal checkpoint/artifact, and
    the dataset plumbing verbatim) and run the full validate -- it must pass every check.
    Guards the boilerplate itself (not just a parallel hand-written candidate) against a
    regression like the subscript-key trap."""
    from benchmarks.problems.training_code_beams2d.generate_prompts import (
        _T6V2_BOILERPLATE,
    )

    # The agent fills these two placeholders; use a trivial flat model + sample. The
    # boilerplate only imports `torch as th`, so reach nn via th.nn.
    model_impl = (
        "class Generator(th.nn.Module):\n"
        "    def __init__(self, latent_dim, n_conds, design_shape):\n"
        "        super().__init__()\n"
        "        self.design_shape = tuple(design_shape)\n"
        "        self.dec = th.nn.Linear(latent_dim + n_conds, design_shape[0] * design_shape[1])\n"
        "\n"
        "    def forward(self, z, c):\n"
        "        z = z.reshape(z.shape[0], -1)\n"
        "        c = c.reshape(c.shape[0], -1)\n"
        "        out = th.sigmoid(self.dec(th.cat([z, c], 1)))\n"
        "        return out.view(z.shape[0], *self.design_shape)\n"
        "\n"
        "\n"
        "def sample(model, conditions, n_samples, latent_dim, design_shape, device):\n"
        "    z = th.randn(n_samples, latent_dim, device=device)\n"
        "    with th.no_grad():\n"
        "        return model(z, conditions)\n"
    )
    src = _T6V2_BOILERPLATE.replace(
        "model = ...  # <- your trained model instance (an nn.Module)",
        "model = Generator(args.latent_dim, n_conds, design_shape)",
    )
    assert "model = Generator(" in src  # the placeholder was actually replaced
    src = src.replace(
        'if __name__ == "__main__":', model_impl + '\n\nif __name__ == "__main__":', 1
    )

    path = _write(tmp_path, "cvae_flat_candidate.py", src)
    result = validate_training_script.invoke(
        {"script_path": str(path), "run_local_dryrun": False, "require_sample": True}
    )
    assert result["failed"] == [], result["checks"]
    assert result["success"], result
