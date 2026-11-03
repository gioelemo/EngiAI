"""Guards the env handoff between ``run.sh`` and ``server.py``.

``server.py``'s ``main()`` takes no arguments and reads ``PRUSA_MCP_HOST`` /
``PRUSA_MCP_PORT`` from the environment. ``run.sh`` used to compute the values
into plain shell variables and pass them positionally, so argv was discarded and
the server fell through to its own ``8000`` fallback whenever ``.env`` did not
define the port -- while the script's banner cheerfully printed ``8765``. That is
a silent misconfiguration: 8000 is MMORE's port, so the failure surfaces much
later as the chatbot being unable to reach the MCP server.

Nothing else covers ``run.sh``, so these parse it directly.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

RUN_SH = (
    Path(__file__).resolve().parents[2] / "services" / "prusa_mcp_server" / "run.sh"
)


@pytest.fixture(scope="module")
def run_sh() -> str:
    return RUN_SH.read_text(encoding="utf-8")


@pytest.mark.unit
@pytest.mark.parametrize("var", ["PRUSA_MCP_HOST", "PRUSA_MCP_PORT"])
def test_bind_vars_are_exported(run_sh, var):
    """A bare assignment would not reach server.py, which only reads the env."""
    assert re.search(rf"^\s*export\s+{var}=", run_sh, re.MULTILINE), (
        f"{var} must be exported in run.sh -- server.py reads it from the "
        "environment and ignores argv."
    )


@pytest.mark.unit
def test_server_is_invoked_without_positional_args(run_sh):
    """Positional args are silently discarded by main(); passing them misleads."""
    invocations = re.findall(
        r"^\s*python -m prusa_mcp_server\.server.*$", run_sh, re.MULTILINE
    )
    assert invocations, "run.sh no longer invokes prusa_mcp_server.server"
    for line in invocations:
        trailing = line.split("prusa_mcp_server.server", 1)[1].strip()
        assert not trailing, (
            f"run.sh passes {trailing!r} positionally, but main() takes no "
            "arguments -- set the environment instead."
        )


@pytest.mark.unit
def test_default_port_matches_the_rest_of_the_stack(run_sh):
    """8765 is what the Dockerfile, compose and PRUSA_MCP_URL all assume."""
    match = re.search(
        r"^\s*export\s+PRUSA_MCP_PORT=\"?\$\{PRUSA_MCP_PORT:-(\d+)\}",
        run_sh,
        re.MULTILINE,
    )
    assert match, "run.sh should default PRUSA_MCP_PORT with a :- fallback"
    assert match.group(1) == "8765"


@pytest.mark.unit
def test_default_host_is_loopback(run_sh):
    """run.sh runs on the host; every interface would expose the printer to the LAN.

    The server has no authentication and the print confirmation runs in the
    chatbot, so a client reaching the port directly prints unconfirmed.
    """
    match = re.search(
        r"^\s*export\s+PRUSA_MCP_HOST=\"?\$\{PRUSA_MCP_HOST:-([^}]+)\}",
        run_sh,
        re.MULTILINE,
    )
    assert match, "run.sh should default PRUSA_MCP_HOST with a :- fallback"
    assert match.group(1) == "127.0.0.1"
