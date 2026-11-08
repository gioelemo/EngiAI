"""Settings-page contracts checked through Streamlit's own AppTest harness.

These assertions used to live only in `tests/e2e/`, where they were both wrong
and unstable, and the two problems were independent:

* Wrong, because #425 renamed the streaming widget and flipped two defaults
  without touching the suite. Nothing surfaced it for four months, since
  `e2e.yml` was `workflow_dispatch`-only and the suite is `slow`-marked, so the
  per-PR `pytest -m "not slow"` job deselects it. #454 fixed the assertions.
* Unstable, because driving Streamlit through a browser means waiting on a React
  tree that re-mounts. #455 removed one race (tests resuming mid-rerun on
  `networkidle`), but a swallowed sidebar click survives it: Playwright clicks a
  node Streamlit has replaced, the handler never fires, nothing starts, and the
  test asserts against the page it never left.

AppTest sidesteps the second class entirely rather than mitigating it. It runs
the page function in-process and hands back the element tree, so there is no DOM
to re-mount, no click to swallow and no idle state to poll; `set_value(...).run()`
is synchronous. The whole module runs in roughly the time one browser test needs
to boot, and it is `unit`-marked, so unlike the e2e suite it actually gates a PR.

It is a complement, not a replacement. AppTest never renders, so CSS, the
whiteboard's custom component and real navigation still need the browser suite —
see `tests/e2e/test_ui_e2e.py`.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from src.utils.input_rules import (
    HOSTNAME_PATTERN,
    QUOTED_PATH_PATTERN,
    UNQUOTED_PATH_PATTERN,
    USERNAME_PATTERN,
    WANDB_NAME_PATTERN,
)

with contextlib.suppress(ImportError):
    from streamlit.testing.v1 import AppTest

if TYPE_CHECKING:
    from streamlit.testing.v1 import AppTest as AppTestType

_SETTINGS_PAGE = Path(__file__).resolve().parents[2] / "src" / "ui" / "settings.py"

# The page is a `st.Page(settings.render)` target rather than a standalone
# script, and `render()` runs on import under `__main__` -- which is the name
# AppTest executes it under, so pointing at the file is enough.
_TIMEOUT = 60

_TYPEWRITER_LABEL = "Enable typewriter animation"
_JOB_MONITOR_LABEL = "Job Monitor Refresh (seconds)"


@pytest.fixture
def settings_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """An unrun AppTest for the settings page, backed by a throwaway database.

    `_load_settings_from_db` seeds `st.session_state` from whatever rows exist,
    so a test asserting a *default* has to start from an empty database or it is
    really asserting whatever a previous run persisted. `DatabaseManager` reads
    `DATABASE_URL` when it is constructed, not at import, so redirecting the env
    var here is enough to isolate each test.
    """
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'settings.db'}")
    monkeypatch.setenv("SKIP_MCP", "true")
    monkeypatch.setenv("SKIP_MMORE", "true")
    return AppTest.from_file(str(_SETTINGS_PAGE), default_timeout=_TIMEOUT)


def _checkbox(app: AppTestType, label: str) -> Any:
    """The one checkbox carrying `label`, failing loudly when it is gone.

    Matching on the label is deliberate: the #425 regression was a *rename*, and
    a lookup that silently returned nothing would reproduce the original bug,
    where `/Enable streaming/i` matched no element and an assertion about its
    state passed or failed for the wrong reason.
    """
    matches = [c for c in app.checkbox if c.label == label]
    assert matches, (
        f"no checkbox labelled {label!r}; labels: {[c.label for c in app.checkbox]}"
    )
    return matches[0]


def _labels(elements: Any) -> list[str]:
    return [e.label for e in elements]


@pytest.mark.unit
def test_typewriter_animation_is_off_by_default(settings_app: AppTestType) -> None:
    """The typewriter toggle must start off.

    It replays an already-finished response rather than streaming the model, so
    `DEFAULT_SETTINGS["enable_streaming"]` is False and the feature is opt-in.
    """
    app = settings_app.run()

    assert not app.exception
    assert _checkbox(app, _TYPEWRITER_LABEL).value is False


@pytest.mark.unit
def test_typewriter_animation_can_be_enabled(settings_app: AppTestType) -> None:
    """Toggling the checkbox must take effect on the next run."""
    app = settings_app.run()

    _checkbox(app, _TYPEWRITER_LABEL).set_value(True).run()

    assert not app.exception
    assert _checkbox(app, _TYPEWRITER_LABEL).value is True


@pytest.mark.unit
def test_job_monitor_refresh_defaults_to_60_seconds(
    settings_app: AppTestType,
) -> None:
    """The job-monitor interval must default to 60s on an empty database."""
    app = settings_app.run()

    matches = [n for n in app.number_input if n.label == _JOB_MONITOR_LABEL]
    assert matches, f"number inputs: {_labels(app.number_input)}"
    assert matches[0].value == 60


@pytest.mark.unit
def test_api_usage_reports_the_keyless_search_provider(
    settings_app: AppTestType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the keyless provider the panel must report DuckDuckGo and no credits.

    `_render_search_usage` returns before `_render_tavily_usage` for the keyless
    provider, so "Refresh Usage Stats" is genuinely absent here. The e2e test
    asserted that button and so failed from #425 onward, when `duckduckgo`
    became the default.

    The provider is pinned rather than left to the ambient default on purpose.
    `config` is a session-wide singleton, and `tests/test_config` rebuilds it via
    `importlib.reload`; relying on the default made this test pass alone and fail
    in the full suite.
    """
    import config as config_module

    monkeypatch.setattr(config_module.config, "search_provider", "duckduckgo")

    app = settings_app.run()

    headings = [m.value for m in app.markdown if m.value.startswith("## ")]
    assert any("API Usage Monitor" in h for h in headings), headings
    assert any("Web Search" in h for h in headings), headings
    assert any("DuckDuckGo is enabled" in s.value for s in app.success)
    assert not any("Refresh Usage" in label for label in _labels(app.button))


@pytest.mark.unit
def test_api_usage_shows_tavily_panel_when_configured(
    settings_app: AppTestType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selecting Tavily must surface its usage panel instead.

    This is the branch the browser suite cannot reach: the provider is fixed for
    the lifetime of the server process the e2e fixture starts, so testing both
    sides there would mean a second server. `config` is a module-level singleton
    built at import, so patch the attribute rather than the environment.
    """
    import config as config_module

    monkeypatch.setattr(config_module.config, "search_provider", "tavily")

    app = settings_app.run()

    assert not app.exception
    assert any("Refresh Usage" in label for label in _labels(app.button))
    assert not any("DuckDuckGo is enabled" in s.value for s in app.success)


@pytest.mark.unit
def test_export_buttons_are_disabled_without_messages(
    settings_app: AppTestType,
) -> None:
    """With no conversation the exports must render as disabled buttons.

    `_render_export_button` switches widget type on `has_messages`: a real
    `st.download_button` when there is something to export, and a disabled
    `st.button` otherwise. Asserting the type is sharper than the e2e check,
    which queried `role=button` and matched either one.
    """
    app = settings_app.run()

    disabled = [b for b in app.button if "Export JSON" in b.label]
    assert disabled, f"buttons: {_labels(app.button)}"
    assert disabled[0].disabled is True
    assert not app.download_button


@pytest.mark.unit
def test_export_buttons_become_downloads_with_messages(
    settings_app: AppTestType,
) -> None:
    """A conversation in session state must turn all three exports into downloads."""
    settings_app.session_state["messages"] = [
        {"role": "user", "content": "optimise a beam"},
        {"role": "assistant", "content": "done"},
    ]

    app = settings_app.run()

    labels = _labels(app.download_button)
    assert any("Export JSON" in label for label in labels), labels
    assert any("Export MD" in label for label in labels), labels
    assert any("Export PDF" in label for label in labels), labels
    assert not any("Export JSON" in label for label in _labels(app.button))


@pytest.mark.unit
def test_each_export_serves_the_right_file_type(settings_app: AppTestType) -> None:
    """Each export must hand Streamlit a file of its own type.

    Replaces the one browser test that waited on a real download. That test
    asserted a single thing the rest of the suite did not --
    ``suggested_filename == "chat_export.json"`` -- and paid for it with a chat
    turn, three navigations and a 30s timeout; it was the last remaining flake in
    `tests/e2e/`, timing out on CI while the same commit passed on a rerun.

    The extension is the part a browser acts on, and Streamlit derives the media
    URL's suffix from the filename it was handed, so asserting the suffix checks
    the same plumbing without a browser. The `chat_export` stem is cosmetic and
    not worth a flaky test. The payloads themselves are covered directly in
    `test_pure_logic.py`, which exercises `_get_json_export_data` and
    `_get_markdown_export_data` with and without messages.
    """
    settings_app.session_state["messages"] = [
        {"role": "user", "content": "optimise a beam"}
    ]
    app = settings_app.run()

    served = {b.label: b.proto.url.rsplit(".", 1)[-1] for b in app.download_button}
    assert len(served) == 3, served
    for label, suffix in served.items():
        if "JSON" in label:
            assert suffix == "json", served
        elif "MD" in label:
            assert suffix == "md", served
        elif "PDF" in label:
            assert suffix == "pdf", served
        else:  # pragma: no cover - a new export would need its own assertion
            raise AssertionError(f"unrecognised export button {label!r}")


@pytest.mark.unit
def test_clearing_the_conversation_disables_the_exports(
    settings_app: AppTestType,
) -> None:
    """The Clear button must empty the history and disable the exports with it.

    One of the two assertions the browser suite could not hold: there, the chat
    turn was still in flight when the test clicked Clear, so the finishing turn
    wrote messages back afterwards and the exports re-enabled from a non-empty
    history. In-process there is no turn to outrun -- `click().run()` returns
    after the rerun Clear triggers.
    """
    settings_app.session_state["messages"] = [{"role": "user", "content": "hi"}]
    app = settings_app.run()
    assert app.download_button, "exports should start enabled with a conversation"

    clear = [b for b in app.button if b.label.endswith("Clear")]
    assert len(clear) == 1, f"expected one Clear button, got {_labels(clear)}"
    clear[0].click().run()

    assert not app.download_button
    assert all(b.disabled for b in app.button if "Export" in b.label)
    # Queued, not drawn: the rerun would discard it. `main` shows it as a toast.
    assert app.session_state["_flash_messages"] == [("Conversation cleared!", "✅")]


@pytest.mark.unit
def test_export_md_and_pdf_are_disabled_without_messages(
    settings_app: AppTestType,
) -> None:
    """Not just JSON -- all three exports must be disabled on an empty chat."""
    app = settings_app.run()

    disabled = {b.label: b.disabled for b in app.button if "Export" in b.label}
    assert len(disabled) == 3, disabled
    assert all(disabled.values()), disabled


# ── 3D viewer ─────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_3d_viewer_defaults(settings_app: AppTestType) -> None:
    """The viewer's four controls must come up on their documented defaults.

    Bundled deliberately: these are one `DEFAULT_SETTINGS` block, and a single
    run can check all of them, where the browser suite spent four page loads.
    """
    app = settings_app.run()

    assert next(s for s in app.selectbox if s.label == "Material").value == "material"
    assert next(c for c in app.color_picker if c.label == "Color").value == "#0069B4"
    assert next(s for s in app.slider if s.label == "Opacity").value == 1.0
    assert next(t for t in app.toggle if t.label == "Auto-rotate").value is True


@pytest.mark.unit
def test_3d_material_can_be_changed_to_flat(settings_app: AppTestType) -> None:
    """The material selectbox must offer and accept the other render modes."""
    app = settings_app.run()

    material = next(s for s in app.selectbox if s.label == "Material")
    assert set(material.options) == {"material", "flat", "wireframe"}

    material.set_value("flat").run()

    assert next(s for s in app.selectbox if s.label == "Material").value == "flat"


# ── jobs and media ────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_auto_monitor_jobs_is_off_by_default(settings_app: AppTestType) -> None:
    """Submitting a job must not silently start monitoring it."""
    app = settings_app.run()

    assert _checkbox(app, "Automatically monitor submitted jobs").value is False


@pytest.mark.unit
def test_media_defaults(settings_app: AppTestType) -> None:
    """Media must default to the repo's outputs directory, and not auto-save."""
    app = settings_app.run()

    save_dir = next(t for t in app.text_input if t.label == "Save directory")
    # `value` is Optional on the element wrapper, so coalesce rather than
    # chaining off it -- an unset field should fail the assertion, not raise.
    assert (save_dir.value or "").endswith("outputs"), save_dir.value
    assert _checkbox(app, "Auto-save displayed media").value is False


@pytest.mark.unit
def test_folder_maintenance_buttons_are_offered(settings_app: AppTestType) -> None:
    """Both destructive folder actions must be present to be found at all."""
    app = settings_app.run()

    labels = _labels(app.button)
    assert any("Clear Output Folder" in label for label in labels), labels
    assert any("Clear Artifact Folder" in label for label in labels), labels


# ── voice ─────────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_voice_is_off_by_default_and_says_so(settings_app: AppTestType) -> None:
    """Voice must be opt-in, and the page must explain what enabling it unlocks."""
    app = settings_app.run()

    assert any("Voice Interaction" in m.value for m in app.markdown)
    assert _checkbox(app, "Enable voice features").value is False
    assert any("Enable voice features" in i.value for i in app.info)


@pytest.mark.unit
def test_enabling_voice_reveals_its_controls(settings_app: AppTestType) -> None:
    """Enabling voice must reveal the provider radio and all three sub-toggles.

    This replaces five browser tests that each paid a page load and a
    `dispatch_event` click to assert one revealed widget. The reveal is one
    conditional branch in `_render_voice_settings`, so one run covers it.

    The TTS picker is asserted separately, because it is provider-dependent --
    see `test_tts_model_picker_depends_on_the_provider`.
    """
    app = settings_app.run()

    _checkbox(app, "Enable voice features").set_value(True).run()

    provider = [r for r in app.radio if "provider" in r.label.lower()]
    assert provider, f"radios: {_labels(app.radio)}"
    assert set(provider[0].options) == {"ElevenLabs", "OpenAI", "Google Gemini"}
    for label in (
        "Enable microphone input",
        "Enable voice responses",
        "Auto-play responses",
    ):
        assert _checkbox(app, label).value is True, label


@pytest.mark.parametrize(
    ("provider", "offers_models"),
    [("ElevenLabs", False), ("OpenAI", True), ("Google Gemini", True)],
)
@pytest.mark.unit
def test_tts_model_picker_depends_on_the_provider(
    settings_app: AppTestType, provider: str, offers_models: bool
) -> None:
    """Only providers offering more than one TTS model render the picker.

    `_render_voice_settings` gates the selectbox on ``len(spec.tts_models) > 1``,
    and ElevenLabs takes its model from the environment instead, so it renders
    none.

    The provider is selected explicitly rather than left at its default. The
    default is environment-dependent -- it resolved to OpenAI on a developer
    machine with a real .env and to ElevenLabs on CI's placeholder keys -- which
    is exactly how the first version of this assertion passed locally and failed
    in CI. The browser test this replaces clicked Google first for the same
    reason; dropping that step was the bug.
    """
    app = settings_app.run()
    _checkbox(app, "Enable voice features").set_value(True).run()

    radio = next(r for r in app.radio if "provider" in r.label.lower())
    radio.set_value(provider).run()

    has_picker = any(s.label == "TTS Model" for s in app.selectbox)
    assert has_picker is offers_models, (
        f"{provider}: expected picker={offers_models}, "
        f"selectboxes={_labels(app.selectbox)}"
    )
    # Every provider offers a voice, whether or not it offers a model.
    assert any(s.label == "Assistant Voice" for s in app.selectbox)


# ── HPC connection ────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_hpc_defaults_to_ssh_config_mode(settings_app: AppTestType) -> None:
    """The connection must default to the key-based SSH config path."""
    app = settings_app.run()

    auth = next(r for r in app.radio if r.label == "Authentication Mode")
    assert auth.value == "SSH Config (default)"
    assert any("Test SSH Config Connection" in label for label in _labels(app.button))


@pytest.mark.unit
def test_password_auth_reveals_the_credential_inputs(
    settings_app: AppTestType,
) -> None:
    """Switching to password auth must reveal hostname, username and password."""
    app = settings_app.run()

    auth = next(r for r in app.radio if r.label == "Authentication Mode")
    auth.set_value("Password Authentication").run()

    labels = _labels(app.text_input)
    for field in ("Hostname", "Username", "Password"):
        assert field in labels, f"{field} missing from {labels}"


# ── sections ──────────────────────────────────────────────────────────────────


@pytest.mark.unit
def test_slurm_section_is_present(settings_app: AppTestType) -> None:
    """The SLURM configuration section must render its heading."""
    app = settings_app.run()

    headings = [m.value for m in app.markdown if m.value.startswith("## ")]
    assert any("SLURM Cluster Configuration" in h for h in headings), headings


@pytest.mark.unit
def test_about_section_reports_the_version(settings_app: AppTestType) -> None:
    """The About expander must carry the released version.

    The release job bumps ``src.__version__``; a number typed into the page
    instead said 1.1.0 through every release from 2.0 to 2.10, while a check
    for the word "Version" kept passing.

    AppTest reads an expander's children whatever its open state, so unlike the
    browser test this needs no click on the summary.
    """
    from src import __version__

    app = settings_app.run()

    about = [e for e in app.expander if e.label == "About"]
    assert about, f"expanders: {[e.label for e in app.expander]}"
    assert any(f"Version: {__version__}" in m.value for m in about[0].markdown)


# ── validation ────────────────────────────────────────────────────────────────

# Stands for "whatever rule the input type brings" -- type="email" comes with
# Streamlit's own email pattern, which is not ours to pin.
_BUILT_IN = "built-in"

# key -> (validate regex, _BUILT_IN or None, required, reruns on change, type).
# The SLURM fields save the moment a value is committed, so the browser check is
# all that keeps a bad one out of the database; the SSH fields are only read by
# the Save and Test buttons, so typing in them need not rerun the page.
_EXPECTED_FIELDS = {
    "slurm_venv_path_widget": (UNQUOTED_PATH_PATTERN, True, True, "default"),
    "slurm_project_path_widget": (UNQUOTED_PATH_PATTERN, True, True, "default"),
    "slurm_email_user_widget": (_BUILT_IN, False, True, "email"),
    "slurm_wandb_entity_widget": (WANDB_NAME_PATTERN, False, True, "default"),
    "slurm_wandb_project_widget": (WANDB_NAME_PATTERN, True, True, "default"),
    "slurm_logs_dir_widget": (QUOTED_PATH_PATTERN, True, True, "default"),
    "hf_home_remote_widget": (QUOTED_PATH_PATTERN, True, True, "default"),
    "hf_datasets_cache_remote_widget": (QUOTED_PATH_PATTERN, True, True, "default"),
    "ssh_host_input": (HOSTNAME_PATTERN, True, False, "default"),
    "ssh_user_input": (USERNAME_PATTERN, True, False, "default"),
    "ssh_password_input": (None, True, False, "password"),
}


@pytest.mark.unit
def test_settings_fields_carry_their_validation(settings_app: AppTestType) -> None:
    """Every checked field must reach the browser with its rule attached.

    AppTest cannot run the check itself (it happens in the browser, and the e2e
    suite covers that); this pins the wiring, which is what a later edit to a
    field would most easily lose.
    """
    app = settings_app.run()
    next(r for r in app.radio if r.label == "Authentication Mode").set_value(
        "Password Authentication"
    ).run()

    fields = {t.key: t.proto for t in app.text_input}
    for key, (pattern, required, reruns, kind) in _EXPECTED_FIELDS.items():
        proto = fields[key]
        if pattern == _BUILT_IN:
            assert proto.validate_regex, f"{key} lost its type's built-in rule"
        else:
            assert (proto.validate_regex or None) == pattern, key
            assert proto.validate_message or pattern is None, f"{key} has no message"
        assert proto.required is required, key
        assert proto.ignore_rerun is (not reruns), key
        type_enum = proto.DESCRIPTOR.fields_by_name["type"].enum_type
        assert type_enum.values_by_number[proto.type].name.lower() == kind, key


# --- CAD agent ------------------------------------------------------------------


@pytest.mark.unit
def test_the_cad_edit_mode_starts_on_apply_and_saves_ask_me_first(
    settings_app: AppTestType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("build123d")
    from src.ui.database import DatabaseManager

    monkeypatch.setenv("EVAL_MODE", "false")
    monkeypatch.delenv("SKIP_CAD_TOOLS", raising=False)
    app = settings_app.run()
    switch = app.button_group(key="cad_edit_mode_widget")

    assert switch.value == "apply"
    switch.set_value("propose").run()

    assert not app.exception
    db = DatabaseManager(database_url=f"sqlite:///{tmp_path / 'settings.db'}")
    assert db.get_setting("cad_edit_mode") == "propose"


@pytest.mark.unit
def test_the_cad_card_is_hidden_while_the_agent_is_off(
    settings_app: AppTestType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SKIP_CAD_TOOLS", "true")

    app = settings_app.run()

    assert not app.exception
    assert "cad_edit_mode_widget" not in [g.key for g in app.button_group]
