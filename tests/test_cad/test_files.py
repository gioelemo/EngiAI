"""Part files: a cache named by geometry, rebuilt only when missing, never half written."""

from __future__ import annotations

import uuid

import pytest

pytest.importorskip("build123d")

from src.cad import builder, files
from src.cad.spec import load_spec
from src.cad.templates import template_spec

pytestmark = pytest.mark.unit

PART = uuid.uuid4().hex


def _spec(**options):
    return load_spec(template_spec("plate", options)).model_dump(mode="json")


def _counting_builds(monkeypatch):
    calls: list[int] = []
    real = builder.build_part

    def build(spec, designs=None):
        calls.append(1)
        return real(spec, designs)

    monkeypatch.setattr(builder, "build_part", build)
    return calls


def test_a_file_is_built_once_and_then_reused(tmp_path, monkeypatch):
    calls = _counting_builds(monkeypatch)

    first = files.ensure_stl(PART, _spec(), tmp_path)
    again = files.ensure_stl(PART, _spec(), tmp_path)

    assert first == again
    assert first.parent == tmp_path / PART
    assert first.stat().st_size > 0
    assert len(calls) == 1


def test_specs_with_the_same_geometry_share_a_file(tmp_path):
    """An undo, or a rename, needs no rebuild."""
    plain = _spec()
    renamed = {**plain, "name": "Another name"}

    assert files.ensure_stl(PART, plain, tmp_path) == files.ensure_stl(
        PART, renamed, tmp_path
    )
    assert files.ensure_stl(PART, _spec(length=120), tmp_path) != files.ensure_stl(
        PART, plain, tmp_path
    )


def test_a_builder_that_would_build_differently_writes_new_files(tmp_path, monkeypatch):
    before = files.ensure_stl(PART, _spec(), tmp_path)

    monkeypatch.setattr(builder, "BUILDER_VERSION", builder.BUILDER_VERSION + 1)

    assert files.ensure_stl(PART, _spec(), tmp_path) != before


def test_the_step_is_written_beside_the_stl(tmp_path):
    step = files.ensure_step(PART, _spec(), tmp_path)

    assert step.suffix == ".step"
    assert step.read_text(errors="replace").startswith("ISO-10303-21")


def test_a_failed_write_leaves_nothing_behind(tmp_path, monkeypatch):
    def broken(_solid, path):
        path.write_text("half a mesh")
        raise ValueError("the STL writer failed")

    monkeypatch.setattr(builder, "write_stl", broken)

    with pytest.raises(ValueError, match="STL writer failed"):
        files.ensure_stl(PART, _spec(), tmp_path)

    assert list((tmp_path / PART).iterdir()) == []


@pytest.mark.parametrize("bad", ["../etc", "x", PART.upper(), PART + "/.."])
def test_only_a_part_id_names_a_folder(bad):
    with pytest.raises(ValueError, match="not a part id"):
        files.part_dir(bad)


def test_removing_files_skips_anything_that_is_not_a_part_id(tmp_path):
    files.ensure_stl(PART, _spec(), tmp_path)

    files.remove_part_files(["../outside", PART], tmp_path)

    assert not (tmp_path / PART).exists()
