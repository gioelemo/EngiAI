"""docker-compose publishes each service on loopback unless explicitly widened.

The chatbot reaches every backing service over the compose network, so nothing
in the stack needs them on other interfaces, and most of them do not
authenticate:

- the printer server acts with the stored Prusa OAuth token, and EngiAI's
  print confirmation runs in the chatbot, so a client reaching port 8765
  directly can start a print unconfirmed;
- the canvas server and MMORE take unauthenticated writes and queries;
- Postgres holds every conversation, behind a password that defaults to
  ``change_me``.

The app itself stays on every interface by default, because lab members and the
Windows/WSL deployment reach it from other machines. Reads the YAML as written,
without Docker, so it runs in CI.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"


def _ports(service: str) -> list[str]:
    return yaml.safe_load(COMPOSE.read_text())["services"][service]["ports"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("service", "expected"),
    [
        ("prusa-mcp-server", "${PRUSA_MCP_BIND:-127.0.0.1}:8765:8765"),
        ("excalidraw-mcp-server", "127.0.0.1:8766:8766"),
        ("postgres", "${POSTGRES_BIND:-127.0.0.1}:${POSTGRES_HOST_PORT:-5433}:5432"),
        ("mmore-rag-service", "${MMORE_BIND:-127.0.0.1}:8000:8000"),
        ("mmore-rag-eval", "${MMORE_BIND:-127.0.0.1}:8001:8000"),
    ],
)
def test_backing_services_default_to_loopback(service, expected):
    assert _ports(service) == [expected]


@pytest.mark.unit
def test_app_binding_is_configurable():
    assert _ports("chatbot") == ["${CHATBOT_BIND:-0.0.0.0}:8501:8501"]
