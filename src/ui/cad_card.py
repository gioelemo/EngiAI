"""The part card: a part the agent made or changed, shown under the answer that did it.

After a turn, the part events it logged (``src.cad.store``) say which parts
changed and to which version. That list is stored on the answer (the
``messages.cad`` column), so reopening the conversation shows the cards again.
The events get the answer's id once it is saved, which ties every logged
change to the message that reported it.

Each part has one **live** card, under the latest answer that shows it. It
shows the part as it is now, and is where the user changes it: its dimensions
in a form, Undo, and its history with Restore. After an agent's edit it says
what the agent changed, next to the Undo. It runs as a fragment, so applying
a change reruns the card and not the chat. Older answers keep a small
**snapshot** of the version they made. Both are ``st.card``s with the part and
its version as the title; the live one is raised, so it stands out.

In "Ask me first" mode the agent's edits arrive as a proposal in the live
card, with what would change and Accept or Reject; nothing changes until the
user accepts. Every change made here is logged as the user's, from this
browser session, and ``user_changes_note`` tells the agent about them before
its next turn.
Files are a cache, rebuilt from the stored spec when missing (``src.cad.files``).
"""

from __future__ import annotations

import logging
import re
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st
from streamlit_stl import stl_from_file

from src.ui.chat_management import get_db
from src.ui.stl_view import render_view_controls

if TYPE_CHECKING:
    from streamlit.delta_generator import DeltaGenerator
    from streamlit.elements.lib.card_container import CardContainer

    from src.cad.service import Outcome
    from src.cad.store import By, Event, Part, PartStore, Proposal, Version

logger = logging.getLogger(__name__)

# Events that leave a part at a new version, which its card then shows.
_VERSION_EVENTS = ("create", "edit", "undo", "restore", "accept")
_CARD_EDIT = "Edited in the part card"


def _store() -> PartStore:
    from src.cad.store import PartStore  # noqa: PLC0415

    return PartStore(get_db())


def _user() -> By:
    """The person at this browser, as the log records them."""
    from src.cad import EDIT_MODE_SETTING, edit_mode  # noqa: PLC0415
    from src.cad.store import By  # noqa: PLC0415

    return By(
        "user",
        mode=edit_mode(st.session_state.get(EDIT_MODE_SETTING)),
        client_session=st.session_state.get("session_id"),
    )


# --- A turn's parts, and what the agent is told ---------------------------------------------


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


def cad_log_exists(conversation_id: str) -> bool:
    """Whether the conversation has a part log to export."""
    try:
        return _store().last_event_id(conversation_id) > 0
    except Exception:
        logger.warning("Could not read the part log", exc_info=True)
        return False


def cad_log_csv(conversation_id: str) -> str:
    """The conversation's part log as CSV (``src.cad.study_export``)."""
    from src.cad.study_export import events_csv  # noqa: PLC0415

    return events_csv(_store(), conversation_id)


def user_changes_note(conversation_id: str | None) -> str | None:
    """A note for the agent on what the user changed since it last looked, if anything.

    Added to the agent's history before the user's next message, never to the
    transcript. The parts are then marked as told, so each change is reported
    once; get_cad_part marks them too.
    """
    if not conversation_id:
        return None
    try:
        store = _store()
        lines = []
        for part in store.parts(conversation_id):
            news = store.unsynced_user_changes(part.id)
            if not news:
                continue
            changes = "; ".join(line for e in news for line in _told(e))
            since = news[0].base_version or news[0].version
            lines.append(f"'{part.name}' v{since} → v{part.current_version}: {changes}")
            store.mark_agent_synced(part.id, store.events(part_id=part.id)[-1].id)
    except Exception:
        logger.warning("Could not read the user's part changes", exc_info=True)
        return None
    if not lines:
        return None
    return (
        "[CAD update, not typed by the user] Since your last turn the user changed "
        + "; ".join(lines)
        + ". Call get_cad_part before editing."
    )


def _told(event: Event) -> list[str]:
    if event.kind == "accept":
        return [f"accepted your proposal ({'; '.join(event.diff or [])})"]
    if event.kind == "reject":
        return ["rejected your proposal"]
    return list(event.diff or [event.kind])


# --- Cards ----------------------------------------------------------------------------------


def render_cad_cards(refs: list[dict[str, Any]] | None, message_idx: int) -> None:
    """A card for each part an answer made or changed.

    The part's live card if this is the latest answer that shows it, else a
    snapshot of the version the answer left it at.
    """
    if not refs:
        return
    live = _live_messages()
    store = _store()
    for index, ref in enumerate(refs):
        try:
            if live.get(ref["part_id"]) == message_idx:
                _live_card(ref["part_id"])
            else:
                _snapshot(store, ref, f"cad_{message_idx}_{index}")
        except Exception as e:  # one broken part must not take the chat with it
            logger.warning("Could not show part %s", ref, exc_info=True)
            st.warning(f"Could not show this part: {e}")


def _live_messages() -> dict[str, int]:
    """For each part, the index of the last message in the chat that shows it."""
    latest: dict[str, int] = {}
    for index, message in enumerate(st.session_state.get("messages", [])):
        for ref in message.get("cad") or []:
            latest[ref["part_id"]] = index
    return latest


def _snapshot(store: PartStore, ref: dict[str, Any], key: str) -> None:
    """The version an older answer made: what it was, the preview on request, its files."""
    part = store.part(ref["part_id"])
    version = store.version(ref["part_id"], ref["version"])
    if part is None or version is None:
        st.caption("This part has been deleted.")
        return
    card = _card(part, version, key=f"{key}_card")
    with card:
        _source(store, version.spec)
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            preview = st.toggle("Preview", key=f"{key}_preview")
            _downloads(part, version, key)
        if preview:
            _preview(part.id, version.spec, key, controls=card.header_extras)
        with st.expander("Dimensions", icon=":material/straighten:"):
            st.markdown(_dimensions(version.spec))


@st.fragment
def _live_card(part_id: str) -> None:
    """The part as it is now, and where the user changes it."""
    store = _store()
    part = store.part(part_id)
    version = store.version(part_id)
    if part is None or version is None:
        st.caption("This part has been deleted.")
        return
    key = f"cad_part_{part_id}"
    events = store.events(part_id=part_id)
    card = _card(part, version, key=key, elevated=True)
    with card:
        _source(store, version.spec)
        _show_notice(key)
        agent_edit = _agent_edit(events, version)
        if agent_edit is not None:
            _banner(store, version, agent_edit, key)
        proposal = store.pending_proposal(part_id)
        if proposal is not None:
            _proposal(part, proposal, key)
        _preview(part.id, version.spec, key, controls=card.header_extras)
        _editor(version, key)
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            if agent_edit is None:
                _undo_button(store, version, key)
            history = st.toggle("History", key=f"{key}_history")
            _downloads(part, version, key)
        if history:
            _history(store, version, events, key)


def _card(
    part: Part, version: Version, *, key: str, elevated: bool = False
) -> CardContainer:
    """A part's card: its name and version as the title, the summary below it."""
    return st.card(
        f"{version.spec['name']} · v{version.version}",
        icon=":material/view_in_ar:",
        caption=_summary(part, version),
        key=key,
        elevated=elevated,
    )


def _agent_edit(events: list[Event], version: Version) -> Event | None:
    """The agent's change that made the current version, unless the user acted since."""
    made = [e for e in events if e.kind in _VERSION_EVENTS]
    last = made[-1] if made else None
    if (
        last is None
        or last.actor != "agent"
        or last.kind == "create"
        or last.version != version.version
    ):
        return None
    return last


def _banner(store: PartStore, version: Version, event: Event, key: str) -> None:
    """What the agent changed, with the Undo for it."""
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.markdown(
            ":material/smart_toy: The agent changed "
            + ("; ".join(event.diff) if event.diff else "the part")
        )
        _undo_button(store, version, key)


def _proposal(part: Part, proposal: Proposal, key: str) -> None:
    """A change the agent asks to make: what it would change, and Accept or Reject."""
    from src.cad.materials import MATERIALS  # noqa: PLC0415

    with st.container(border=True, key=f"{key}_proposal"):
        st.markdown(
            ":material/pending: **The agent proposes:** "
            + ("; ".join(proposal.diff) if proposal.diff else "a change")
        )
        metrics = proposal.metrics
        size = " × ".join(f"{x:g}" for x in metrics["size_mm"])  # noqa: RUF001 -- shown
        st.caption(
            f"It would be {size} mm · {metrics['volume_mm3'] / 1000:.1f} cm³ · "
            f"{metrics['mass_g']:.0f} g of {MATERIALS[metrics['material']].label}. "
            "Nothing changes until you accept it."
        )
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            st.button(
                "Accept",
                key=f"{key}_accept",
                icon=":material/check:",
                type="primary",
                on_click=_accept,
                args=(proposal.id, key),
            )
            st.button(
                "Reject",
                key=f"{key}_reject",
                icon=":material/close:",
                on_click=_reject,
                args=(proposal.id, key),
            )
            preview = st.toggle("Preview it", key=f"{key}_proposal_preview")
        if preview:
            _preview(part.id, proposal.spec, f"{key}_proposal")


def _undo_button(store: PartStore, version: Version, key: str) -> None:
    st.button(
        "Undo",
        key=f"{key}_undo",
        icon=":material/undo:",
        disabled=not store.can_undo(version.part_id),
        help="Go back to the version before the last change",
        on_click=_undo,
        args=(version.part_id, version.version, key),
    )


def _editor(version: Version, key: str) -> None:
    """The free dimensions as a form; Apply builds and stores them as a new version.

    The inputs are reset to the stored values only when the shown version
    changes, so a change that fails keeps what was typed for another try.
    """
    from src.cad.spec import load_spec, resolve  # noqa: PLC0415

    parameters = version.spec["parameters"]
    free = {name: p for name, p in parameters.items() if p.get("value") is not None}
    if not free:
        return
    shown = f"{key}_shown_version"
    if st.session_state.get(shown) != version.version:
        for name, parameter in free.items():
            st.session_state[f"{key}_{name}"] = _number(parameter, parameter["value"])
        st.session_state[shown] = version.version
    values = resolve(load_spec(version.spec)).parameters
    with st.form(f"{key}_dimensions", border=False):
        columns = st.columns(2)
        for index, (name, parameter) in enumerate(free.items()):
            with columns[index % 2]:
                _number_input(name, parameter, f"{key}_{name}")
        derived = [
            f"{_label(name, p)} = {p['expr']} = {values[name]:g}"
            for name, p in parameters.items()
            if p.get("expr")
        ]
        if derived:
            st.caption(" · ".join(derived))
        st.form_submit_button(
            "Apply",
            key=f"{key}_apply",
            icon=":material/check:",
            type="primary",
            on_click=_apply,
            args=(version.part_id, version.version, key),
        )


def _history(store: PartStore, version: Version, events: list[Event], key: str) -> None:
    """Every version, newest first, each with what changed and a Restore."""
    made = {e.version: e for e in events if e.kind in _VERSION_EVENTS and e.version}
    for earlier in reversed(store.versions(version.part_id)):
        event = made.get(earlier.version)
        what = (
            "; ".join(event.diff)
            if event and event.diff
            else ("created" if earlier.origin == "create" else earlier.origin)
        )
        who = "the agent" if earlier.actor == "agent" else "you"
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            st.caption(
                f"**v{earlier.version}** · {who} · {_when(earlier.created_at)} · {what}"
            )
            if earlier.version != version.version:
                st.button(
                    "Restore",
                    key=f"{key}_restore_{earlier.version}",
                    icon=":material/restore:",
                    on_click=_restore,
                    args=(version.part_id, version.version, earlier.version, key),
                )


# --- What the buttons do --------------------------------------------------------------------
# Callbacks, which run before the card is drawn again, so the next run simply
# shows the new version. What did not work is left as a notice for that run.


def _apply(part_id: str, base_version: int, key: str) -> None:
    from src.cad.service import edit_part  # noqa: PLC0415

    store = _store()
    version = store.version(part_id, base_version)
    assert version is not None
    changes = [
        {"op": "set", "parameter": name, "value": st.session_state[f"{key}_{name}"]}
        for name, parameter in version.spec["parameters"].items()
        if parameter.get("value") is not None
        and st.session_state[f"{key}_{name}"] != _number(parameter, parameter["value"])
    ]
    if not changes:
        _notice(key, "info", ["No dimension has changed."])
        return
    pending = store.pending_proposal(part_id)
    outcome = edit_part(
        store, part_id, base_version, changes, _user(), summary=_CARD_EDIT
    )
    _settle(outcome, key)
    if outcome.version is not None and pending is not None:
        _notice(
            key,
            "info",
            [
                "The agent's pending proposal was for the version you changed, so "
                "it was set aside."
            ],
        )


def _accept(proposal_id: int, key: str) -> None:
    from src.cad.service import accept_proposal  # noqa: PLC0415

    outcome = accept_proposal(_store(), proposal_id, _user())
    if outcome.closed:
        _notice(
            key,
            "warning",
            [
                "The part changed after the agent proposed this, so it no longer "
                "applies. Ask the agent again."
                if outcome.closed == "stale"
                else f"That proposal was already {outcome.closed}."
            ],
        )


def _reject(proposal_id: int, key: str) -> None:
    from src.cad.service import reject_proposal  # noqa: PLC0415

    outcome = reject_proposal(_store(), proposal_id, _user())
    if outcome.closed:
        _notice(key, "info", [f"That proposal was already {outcome.closed}."])


def _undo(part_id: str, base_version: int, key: str) -> None:
    from src.cad.service import undo_part  # noqa: PLC0415

    _settle(undo_part(_store(), part_id, base_version, _user()), key)


def _restore(part_id: str, base_version: int, version: int, key: str) -> None:
    from src.cad.service import restore_part  # noqa: PLC0415

    _settle(restore_part(_store(), part_id, base_version, version, _user()), key)


def _settle(outcome: Outcome, key: str) -> None:
    """Leave a notice for whatever did not become a new version, or came with warnings."""
    if outcome.version is not None:
        if outcome.warnings:
            _notice(key, "warning", outcome.warnings)
        return
    if outcome.conflict is not None:
        _notice(
            key,
            "warning",
            [
                f"The part changed to v{outcome.conflict.current_version} meanwhile. "
                "It shows that version now: make your change again."
            ],
        )
    elif outcome.unchanged:
        _notice(key, "info", ["That leaves the part exactly as it is."])
    elif outcome.nothing_to_undo:
        _notice(key, "info", ["This is the first version: there is nothing to undo."])
    else:
        _notice(key, "error", outcome.errors)


def _notice(key: str, kind: str, lines: list[str]) -> None:
    st.session_state[f"{key}_notice"] = (kind, lines)


def _show_notice(key: str) -> None:
    kind, lines = st.session_state.pop(f"{key}_notice", (None, []))
    show = {"info": st.info, "warning": st.warning, "error": st.error}.get(kind)
    for line in lines if show else []:
        show(line)  # type: ignore[misc]


# --- Pieces -------------------------------------------------------------------------------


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


def _source(store: PartStore, spec: dict[str, Any]) -> None:
    """Which optimized design the part is made from, when it is made from one."""
    for feature in spec["features"]:
        if feature["type"] != "design":
            continue
        design = store.design(feature["design"])
        if design is None:
            st.caption(f"From design {feature['design']}, which is no longer stored")
        else:
            # The file name says which problem; a design stored without one, its id.
            name = (
                Path(design.source_path).name
                if design.source_path
                else f"{design.problem} design {design.id}"
            )
            mirrored = ", mirrored" if feature.get("mirror") else ""
            st.caption(f"From {name}{mirrored}")


def _label(name: str, parameter: dict[str, Any]) -> str:
    return parameter.get("label") or name.replace("_", " ").capitalize()


def _number(parameter: dict[str, Any], value: Any) -> int | float:
    return int(value) if parameter.get("kind") == "count" else float(value)


def _number_input(name: str, parameter: dict[str, Any], key: str) -> None:
    kind = parameter.get("kind", "length")
    label = _label(name, parameter) + {"length": " (mm)", "angle": " (°)"}.get(kind, "")
    low, high = parameter.get("min"), parameter.get("max")
    if kind == "count":
        st.number_input(
            label,
            min_value=None if low is None else int(low),
            max_value=None if high is None else int(high),
            step=1,
            format="%d",
            key=key,
        )
        return
    st.number_input(
        label,
        min_value=None if low is None else float(low),
        max_value=None if high is None else float(high),
        step=0.05 if kind == "ratio" else 1.0,
        format="%g",
        key=key,
    )


def _dimensions(spec: dict[str, Any]) -> str:
    """Every named dimension, the derived ones with what they are derived from."""
    from src.cad.spec import load_spec, resolve  # noqa: PLC0415

    values = resolve(load_spec(spec)).parameters
    rows = ["| Dimension | Value |", "|---|---|"]
    for name, parameter in spec["parameters"].items():
        value = f"{values[name]:g}" + (
            "" if parameter.get("kind") == "count" else " mm"
        )
        if parameter.get("kind") == "angle":
            value = f"{values[name]:g}°"
        if parameter.get("expr"):
            value += f" (= {parameter['expr']})"
        rows.append(f"| {_label(name, parameter)} | {value} |")
    return "\n".join(rows) if len(rows) > 2 else "No named dimensions."  # noqa: PLR2004


def _when(created_at: datetime) -> str:
    """How long ago, roughly: the times are naive UTC."""
    seconds = (datetime.now(UTC).replace(tzinfo=None) - created_at).total_seconds()
    if seconds < 60:  # noqa: PLR2004
        return "just now"
    if seconds < 3600:  # noqa: PLR2004
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:  # noqa: PLR2004
        return f"{int(seconds // 3600)} h ago"
    return created_at.strftime("%d %b %Y")


def _preview(
    part_id: str,
    spec: dict[str, Any],
    key: str,
    *,
    controls: DeltaGenerator | None = None,
) -> None:
    """The STL in the chat's viewer, with the user's look and the View popover.

    The popover goes in ``controls`` (a card's header) when given, else above
    the viewer.
    """
    from src.cad.files import ensure_stl  # noqa: PLC0415

    place = controls if controls is not None else nullcontext()
    with place, st.popover("View", icon=":material/tune:"):
        render_view_controls(f"{key}_view")
    stl_from_file(
        file_path=str(ensure_stl(part_id, spec, designs=_store())),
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
    st.download_button(
        "STEP",
        data=lambda: ensure_step(part.id, version.spec, designs=_store()).read_bytes(),
        file_name=f"{stem}.step",
        mime="model/step",
        icon=":material/download:",
        on_click="ignore",
        key=f"{key}_step",
    )
    st.download_button(
        "STL",
        data=lambda: ensure_stl(part.id, version.spec, designs=_store()).read_bytes(),
        file_name=f"{stem}.stl",
        mime="model/stl",
        icon=":material/download:",
        on_click="ignore",
        key=f"{key}_stl_file",
    )


def _file_stem(name: str) -> str:
    return re.sub(r"[^\w\- .]+", "", name).strip() or "part"
