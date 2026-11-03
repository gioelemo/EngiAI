"""The MCP servers' ports are published on loopback unless explicitly widened.

Neither server authenticates. The printer server acts with the stored Prusa
OAuth token and EngiAI's print confirmation runs in the chatbot, so a client
reaching port 8765 directly can start a print unconfirmed; the canvas server
takes unauthenticated writes. Their Host-header allowlists only stop DNS
rebinding. The chatbot reaches both over the compose network, so nothing in the
stack needs them on other interfaces. Reads the YAML as written, without
Docker, so it runs in CI.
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
    ],
)
def test_mcp_ports_default_to_loopback(service, expected):
    assert _ports(service) == [expected]
