"""The part card: a part the agent made or changed, shown under the answer that did it.

After a turn, the part events it logged (``src.cad.store``) say which parts
changed and to which version. That list is stored on the answer (the
``messages.cad`` column), so reopening the conversation shows each answer's
own version again. The events get the answer's id once it is saved, which
ties every logged change to the message that reported it.

A card shows the version as stored: its name, size and mass, a 3D preview,
its dimensions, and STEP and STL downloads built on first click. Its files
are a cache, rebuilt from the stored spec when missing (``src.cad.files``).
Read-only for now: the dimension editor comes with undo.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

import streamlit as st
from streamlit_stl import stl_from_file  # type: ignore[import-untyped]

from src.ui.chat_management import get_db
from src.ui.stl_view import render_view_controls

if TYPE_CHECKING:
    from src.cad.store import Event, Part, PartStore, Version

logger = logging.getLogger(__name__)

# Events that leave a part at a new version, which its card then shows.
_VERSION_EVENTS = ("create", "edit", "undo", "restore", "accept")


def _store() -> PartStore:
    from src.cad.store import PartStore  # noqa: PLC0415

    return PartStore(get_db())


def turn_mark(conversation_id: str | None) -> int | None:
    """The newest part event before a turn, so the turn's own can be told apart."""
    if not conversation_id:
        return None
    try:
        return _store().last_event_id(conversation_id)
    except Exception:  # a card is never worth failing a turn for
        logger.warning("Could not read the part log", exc_info=True)
        return None


def turn_parts(
    conversation_id: str | None, mark: int | None
) -> tuple[list[dict], list[int]]:
    """(the parts the turn left at a new version, the ids of the agent's events).

    Each part once, at the last version the turn left it, in the order the
    turn first touched them.
    """
    if not conversation_id or mark is None:
        return [], []
    try:
        events = _store().events_after(conversation_id, mark)
    except Exception:
        logger.warning("Could not read the part log", exc_info=True)
        return [], []
    return cad_refs(events), [e.id for e in events if e.actor == "agent"]


def cad_refs(events: list[Event]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.kind in _VERSION_EVENTS and event.part_id and event.version:
            latest[event.part_id] = {"part_id": event.part_id, "version": event.version}
    return list(latest.values())


def attach_turn_events(
    event_ids: list[int], message_id: int | None, client_session: str | None
) -> None:
    """Record which answer, and which browser session, the agent's changes belong to."""
    try:
        _store().attach_message(
            event_ids, message_id=message_id, client_session=client_session
        )
    except Exception:
        logger.warning(
            "Could not link part events to message %s", message_id, exc_info=True
        )


def render_cad_cards(refs: list[dict[str, Any]] | None, message_idx: int) -> None:
    """A card for each part an answer made or changed, at the version it left it."""
    if not refs:
        return
    store = _store()
    for index, ref in enumerate(refs):
        key = f"cad_{message_idx}_{index}"
        try:
            part = store.part(ref["part_id"])
            version = store.version(ref["part_id"], ref["version"])
            if part is None or version is None:
                st.caption("This part has been deleted.")
                continue
            with st.container(border=True):
                _card(part, version, key)
        except Exception as e:  # one broken part must not take the chat with it
            logger.warning("Could not show part %s", ref, exc_info=True)
            st.warning(f"Could not show this part: {e}")


def _card(part: Part, version: Version, key: str) -> None:
    from src.cad.files import ensure_stl  # noqa: PLC0415

    st.markdown(f"**{version.spec['name']}** · v{version.version}")
    st.caption(_summary(part, version))
    _preview(ensure_stl(part.id, version.spec), key)
    with st.expander("Dimensions", icon=":material/straighten:"):
        st.markdown(_dimensions(version.spec))
    _downloads(part, version, key)


def _summary(part: Part, version: Version) -> str:
    """Who made the version, its size, volume and mass, and whether it is still current."""
    from src.cad.materials import MATERIALS  # noqa: PLC0415

    metrics = version.metrics
    size = " × ".join(f"{x:g}" for x in metrics["size_mm"])  # noqa: RUF001 -- shown
    material = MATERIALS[metrics["material"]].label
    by = "the agent" if version.actor == "agent" else "you"
    if version.approved_by:
        by = "the agent, accepted by you"
    text = (
        f"By {by} · {size} mm · {metrics['volume_mm3'] / 1000:.1f} cm³ · "
        f"{metrics['mass_g']:.0f} g of {material}"
    )
    if part.current_version > version.version:
        text += f" · now at v{part.current_version}"
    return text


def _dimensions(spec: dict[str, Any]) -> str:
    """Every named dimension, the derived ones with what they are derived from."""
    from src.cad.spec import load_spec, resolve  # noqa: PLC0415

    values = resolve(load_spec(spec)).parameters
    rows = ["| Dimension | Value |", "|---|---|"]
    for name, parameter in spec["parameters"].items():
        label = parameter.get("label") or name.replace("_", " ").capitalize()
        value = f"{values[name]:g}" + (
            "" if parameter.get("kind") == "count" else " mm"
        )
        if parameter.get("kind") == "angle":
            value = f"{values[name]:g}°"
        if parameter.get("expr"):
            value += f" (= {parameter['expr']})"
        rows.append(f"| {label} | {value} |")
    return "\n".join(rows) if len(rows) > 2 else "No named dimensions."  # noqa: PLR2004


def _preview(stl_path: Any, key: str) -> None:
    """The STL in the chat's viewer, with the user's look and the View popover."""
    with st.popover("View", icon=":material/tune:"):
        render_view_controls(f"{key}_view")
    stl_from_file(
        file_path=str(stl_path),
        color=st.session_state.stl_color,
        material=st.session_state.stl_material,
        auto_rotate=st.session_state.stl_auto_rotate,
        height=st.session_state.stl_height,
        opacity=st.session_state.stl_opacity,
        shininess=st.session_state.stl_shininess,
        key=f"{key}_stl",
    )


def _downloads(part: Part, version: Version, key: str) -> None:
    """STEP and STL, each built on the click that asks for it."""
    from src.cad.files import ensure_step, ensure_stl  # noqa: PLC0415

    stem = _file_stem(f"{version.spec['name']} v{version.version}")
    with st.container(horizontal=True, gap="small"):
        st.download_button(
            "STEP",
            data=lambda: ensure_step(part.id, version.spec).read_bytes(),
            file_name=f"{stem}.step",
            mime="model/step",
            icon=":material/download:",
            on_click="ignore",
            key=f"{key}_step",
        )
        st.download_button(
            "STL",
            data=lambda: ensure_stl(part.id, version.spec).read_bytes(),
            file_name=f"{stem}.stl",
            mime="model/stl",
            icon=":material/download:",
            on_click="ignore",
            key=f"{key}_stl_file",
        )


def _file_stem(name: str) -> str:
    return re.sub(r"[^\w\- .]+", "", name).strip() or "part"
