"""scripts/export_cad_log.py: the study log from the command line."""

from __future__ import annotations

import csv
import io
import logging

import pytest

from scripts import export_cad_log
from src.cad.spec import load_spec, spec_hash
from src.cad.store import Built, By, PartStore
from src.cad.templates import template_spec
from src.ui.database import DatabaseManager

pytestmark = pytest.mark.unit


@pytest.fixture
def database(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'chat.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    store = PartStore(DatabaseManager(database_url=url))
    spec = load_spec(template_spec("plate"))
    built = Built(spec.model_dump(mode="json"), spec_hash(spec), "k" * 64, {})
    for conversation in ("chat-1", "chat-2"):
        store.create(conversation, built, By("agent"))
    return url


def test_all_conversations_go_to_the_file(database, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    out = tmp_path / "log.csv"

    assert export_cad_log.main(["--all", "--out", str(out)]) == 0

    rows = list(csv.DictReader(io.StringIO(out.read_text())))
    assert [r["conversation"] for r in rows] == ["chat-1", "chat-2"]
    assert f"Connected to: {database}" in caplog.text
    assert "Wrote 2 events to" in caplog.text


@pytest.mark.usefixtures("database")
def test_one_conversation_can_go_to_stdout(capsys):
    assert export_cad_log.main(["--conversation", "chat-2", "--out", "-"]) == 0

    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert [r["conversation"] for r in rows] == ["chat-2"]


@pytest.mark.usefixtures("database")
def test_it_must_be_told_which_conversations():
    with pytest.raises(SystemExit):
        export_cad_log.main(["--out", "-"])
