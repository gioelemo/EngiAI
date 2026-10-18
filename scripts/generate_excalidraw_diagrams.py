#!/usr/bin/env python3
"""Generate the documentation diagrams as Excalidraw scenes.

Each diagram is declared as data below and emitted as a ``.excalidraw`` file,
which is both the editable source (open it at excalidraw.com) and the input to
the SVG export described in ``assets/diagrams/README.md``.

Hand-writing Excalidraw JSON does not scale past one diagram: every element
needs a dozen bookkeeping fields, bound text is a second element pointing back
at its container, and a mistake surfaces as a blank SVG rather than an error.
So the spec here is boxes, arrows and labels, and this module adds the rest.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "diagrams"

# Okabe-Ito-adjacent fills, matching the palette the matplotlib diagrams use.
BLUE, GREEN, AMBER, GREY = "#a5d8ff", "#b2f2bb", "#ffec99", "#e9ecef"
STROKE = "#1e1e1e"

_seeds = itertools.count(1)


def _next_seed() -> int:
    return next(_seeds)


def _base(kind: str, **kw: Any) -> dict[str, Any]:
    """Every field Excalidraw expects, so the spec can stay minimal."""
    el = {
        "id": kw.pop("id"),
        "type": kind,
        "angle": 0,
        "strokeColor": STROKE,
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": 2,
        "strokeStyle": "solid",
        "roughness": 1,  # the hand-drawn look
        "opacity": 100,
        "groupIds": [],
        "frameId": None,
        "roundness": {"type": 3} if kind == "rectangle" else None,
        "seed": _next_seed(),
        "version": 1,
        "versionNonce": _next_seed(),
        "isDeleted": False,
        "boundElements": [],
        "updated": 1,
        "link": None,
        "locked": False,
    }
    el.update(kw)
    return el


FONT_SIZE = 16
LINE_H = 20  # FONT_SIZE * lineHeight 1.25


def box(
    bid: str, x: int, y: int, w: int, h: int, label: str, fill: str = BLUE
) -> list[dict[str, Any]]:
    """A filled rectangle with text bound inside it.

    The text geometry is computed here rather than left to the renderer. The SVG
    exporter lays bound text out from the stored x/y/width/height instead of
    re-measuring it, so a two-line label in a 20px-tall text element renders its
    lines on top of each other.
    """
    lines = label.split("\n")
    text_h = len(lines) * LINE_H
    rect = _base(
        "rectangle",
        id=bid,
        x=x,
        y=y,
        width=w,
        height=h,
        backgroundColor=fill,
        boundElements=[{"id": f"{bid}-t", "type": "text"}],
    )
    text = _base(
        "text",
        id=f"{bid}-t",
        x=x + 8,
        y=y + (h - text_h) // 2,
        width=w - 16,
        height=text_h,
        text=label,
        originalText=label,
        fontSize=FONT_SIZE,
        fontFamily=1,
        textAlign="center",
        verticalAlign="middle",
        containerId=bid,
        lineHeight=1.25,
        baseline=text_h - 4,
        autoResize=True,
    )
    return [rect, text]


def arrow(
    aid: str, x1: int, y1: int, x2: int, y2: int, label: str | None = None
) -> list[dict[str, Any]]:
    """A straight arrow, optionally labelled at its midpoint."""
    out = [
        _base(
            "arrow",
            id=aid,
            x=x1,
            y=y1,
            width=abs(x2 - x1),
            height=abs(y2 - y1),
            points=[[0, 0], [x2 - x1, y2 - y1]],
            startBinding=None,
            endBinding=None,
            startArrowhead=None,
            endArrowhead="arrow",
            elbowed=False,
        )
    ]
    if label:
        horizontal = abs(x2 - x1) > abs(y2 - y1)
        w = max(len(label) * 7, 60)
        if horizontal:  # centred well above the shaft
            lx, ly, align = (x1 + x2) // 2 - w // 2, min(y1, y2) - 30, "center"
        else:  # clear of the shaft and its arrowhead
            lx, ly, align = max(x1, x2) + 18, (y1 + y2) // 2 - 10, "left"
        out.append(
            _base(
                "text",
                id=f"{aid}-l",
                x=lx,
                y=ly,
                width=w,
                height=20,
                text=label,
                originalText=label,
                fontSize=13,
                fontFamily=1,
                textAlign=align,
                verticalAlign="top",
                containerId=None,
                lineHeight=1.25,
                baseline=14,
                autoResize=True,
            )
        )
    return out


def frame(
    fid: str, x: int, y: int, w: int, h: int, title: str, fill: str = "transparent"
) -> list[dict[str, Any]]:
    """An outer container with its title at the top-left, not centred.

    Separate from `box` because a container's label names the region rather than
    describing a node, and centring it would put it behind the children.
    """
    rect = _base(
        "rectangle",
        id=fid,
        x=x,
        y=y,
        width=w,
        height=h,
        backgroundColor=fill,
        strokeStyle="dashed",
    )
    text = _base(
        "text",
        id=f"{fid}-t",
        x=x + 14,
        y=y + 10,
        width=w - 28,
        height=LINE_H,
        text=title,
        originalText=title,
        fontSize=FONT_SIZE,
        fontFamily=1,
        textAlign="left",
        verticalAlign="top",
        containerId=None,
        lineHeight=1.25,
        baseline=14,
        autoResize=True,
    )
    return [rect, text]


def scene(elements: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "excalidraw",
        "version": 2,
        "source": "scripts/generate_excalidraw_diagrams.py",
        "elements": elements,
        "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"},
        "files": {},
    }


# ── the diagrams ───────────────────────────────────────────────────────────


def canvas_flow() -> dict[str, Any]:
    """usage/canvas.md — how a whiteboard scene moves between the four parts."""
    width, left, gap = 260, 20, 62
    cx = left + width // 2
    els: list[dict[str, Any]] = []
    y = 0
    els += box(
        "comp", left, y, width, 64, "Excalidraw component\n(in the browser)", BLUE
    )
    els += arrow("a1", cx, y + 64 + gap, cx, y + 64 + 6, "elements / scene_version")
    y += 64 + gap
    els += box("ui", left, y, width, 52, "Streamlit UI", BLUE)
    els += arrow("a2", cx, y + 52 + 6, cx, y + 52 + gap, "pull / push (MCP over SSE)")
    y += 52 + gap
    els += box(
        "srv", left, y, width, 64, "Canvas MCP server\none scene per canvas_id", AMBER
    )
    els += arrow("a3", cx, y + 64 + gap, cx, y + 64 + 6, "draw_elements, get_canvas")
    y += 64 + gap
    els += box("agent", left, y, width, 52, "ExcalidrawAgent", GREEN)
    return scene(els)


def local_dev() -> dict[str, Any]:
    """architecture.md — a developer machine running everything in one env."""
    return scene(
        box("dev", 20, 20, 240, 110, "Developer Machine\n\nConda Env\nStreamlit", GREY)
    )


def docker_deployment() -> dict[str, Any]:
    """architecture.md — the compose stack."""
    els = frame("host", 20, 20, 360, 390, "Docker Host", "#ffffff")
    cx = 200
    els += box(
        "chat",
        50,
        70,
        300,
        76,
        "Chatbot Container\nStreamlit UI · agents · tools",
        BLUE,
    )
    els += arrow("d1", cx, 152, cx, 190)
    els += box("pg", 50, 190, 300, 64, "PostgreSQL Container\nchat history", GREEN)
    els += arrow("d2", cx, 260, cx, 298)
    els += box(
        "prusa",
        50,
        298,
        300,
        76,
        "Prusa MCP Server (optional)\nHTTP/SSE wrapper · Prusa Connect",
        AMBER,
    )
    return scene(els)


def docker_host_service() -> dict[str, Any]:
    """architecture.md — the chatbot reaching a GUI helper on the host."""
    els = frame("host", 20, 20, 360, 290, "Docker Host", "#ffffff")
    cx = 200
    els += box("chat", 50, 70, 300, 52, "Chatbot Container", BLUE)
    els += arrow("h1", cx, 128, cx, 186, "HTTP requests")
    els += box(
        "svc",
        50,
        186,
        300,
        90,
        "Host Service (localhost:9999)\nopens GUI apps\nPrusaSlicer, VS Code, ...",
        AMBER,
    )
    return scene(els)


def paper_import() -> dict[str, Any]:
    """paper_import_guide.md — where a local PDF ends up."""
    els: list[dict[str, Any]] = []
    els += box("pdfs", 20, 20, 220, 64, "Local PDFs\non your computer or a share", GREY)
    els += arrow("p1", 130, 84, 130, 130)
    els += box(
        "script", 20, 130, 220, 64, "import_local_papers.py\nupload script", BLUE
    )
    els += arrow("p2", 240, 162, 330, 162, "upload")
    els += box("mmore", 330, 130, 220, 64, "MMORE Service\nlocalhost:8000", AMBER)
    els += arrow("p3", 440, 194, 440, 240)
    els += box("store", 330, 240, 220, 64, "Document Store\nsearchable", GREEN)
    els += arrow("p4", 130, 194, 130, 240)
    els += box(
        "state", 20, 240, 220, 64, "JSON state file\ntracks what was imported", GREY
    )
    return scene(els)


def prusa_bridge() -> dict[str, Any]:
    """usage/prusa.md — the MCP server bridging the agent and Prusa Connect."""
    width, left, gap = 260, 20, 58
    cx = left + width // 2
    els: list[dict[str, Any]] = []
    y = 0
    els += box("agent", left, y, width, 52, "Prusa Agent", BLUE)
    els += arrow("r1", cx, y + 52 + 6, cx, y + 52 + gap, "HTTP requests")
    y += 52 + gap
    els += box("mcp", left, y, width, 64, "Prusa MCP Server\nHTTP/SSE", AMBER)
    els += arrow("r2", cx, y + 64 + 6, cx, y + 64 + gap, "REST API")
    y += 64 + gap
    els += box("connect", left, y, width, 64, "Prusa Connect\ncloud or local", GREY)
    return scene(els)


DIAGRAMS = {
    "canvas_flow": canvas_flow,
    "prusa_bridge": prusa_bridge,
    "local_dev": local_dev,
    "docker_deployment": docker_deployment,
    "docker_host_service": docker_host_service,
    "paper_import": paper_import,
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in DIAGRAMS.items():
        path = OUT_DIR / f"{name}.excalidraw"
        path.write_text(json.dumps(fn(), indent=2) + "\n")
        print(f"Generated: {path.relative_to(Path.cwd())}")


if __name__ == "__main__":
    main()
