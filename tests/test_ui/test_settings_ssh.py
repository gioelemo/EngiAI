"""Settings' HPC connection section: the managed broker, and SSH config or password login.

``st`` is a mock whose widgets return what each test types and clicks, and the
credential store, the connection factory and HPCConnection are replaced, so
nothing opens a socket. What they pin is what the person sees and what is
stored: a password is only kept on Save, never by a test, an error never echoes
it, and a broker deployment offers no credential fields at all.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.ui import settings
from tests.test_ui.conftest import make_st


class _StreamlitRerunError(BaseException):
    """Stands in for Streamlit's RerunException, which is not an Exception."""


_FIELDS = {
    "ssh_host_input": "euler.ethz.ch",
    "ssh_user_input": "lab",
    "ssh_password_input": "s3cret",
}


class _Page:
    def __init__(
        self,
        monkeypatch,
        *,
        mode="Password Authentication",
        fields=None,
        clicks=(),
        creds=None,
        broker="",
        **session,
    ):
        self.st = make_st(session_id="sess-1", **session)
        self.st.rerun.side_effect = _StreamlitRerunError
        self.st.columns.side_effect = lambda n, **_: [MagicMock() for _ in range(n)]
        self.st.radio.return_value = mode
        values = {**_FIELDS, **(fields or {})}
        self.st.text_input.side_effect = lambda *_a, key=None, **_k: values.get(key, "")
        self.st.number_input.return_value = 2222
        self.st.button.side_effect = lambda label, *_a, **_k: label in clicks
        self.set_creds = MagicMock(return_value=(True, "Credentials saved"))
        self.clear_creds = MagicMock()
        self.hpc = MagicMock()
        self.hpc.get_remote_directory.return_value = "/cluster/home/lab"
        self.hpc_cls = MagicMock(return_value=self.hpc)
        self.factory = MagicMock(return_value=self.hpc)
        self.flashed: list[str] = []
        monkeypatch.setenv("HPC_BROKER_URL", broker)
        for name, value in {
            "st": self.st,
            "flash": lambda message, **_: self.flashed.append(message),
            "set_current_session_id": MagicMock(),
            "get_ssh_credentials": lambda _sid: creds,
            "set_ssh_credentials": self.set_creds,
            "clear_ssh_credentials": self.clear_creds,
            "HPCConnection": self.hpc_cls,
            "create_hpc_connection": self.factory,
        }.items():
            monkeypatch.setattr(settings, name, value)

    def render(self) -> bool:
        """Render the section; True when it ended by asking Streamlit to rerun."""
        try:
            settings._render_ssh_credentials_section()
        except _StreamlitRerunError:
            return True
        return False

    def shown(self, level: str) -> list[str]:
        return [c.args[0] for c in getattr(self.st, level).call_args_list]


@pytest.fixture
def page(monkeypatch):
    return lambda **kwargs: _Page(monkeypatch, **kwargs)


# --- The managed broker --------------------------------------------------------------


@pytest.mark.unit
def test_a_broker_deployment_offers_no_credential_fields(page):
    p = page(broker="http://host.docker.internal:8780")
    p.render()

    p.st.text_input.assert_not_called()
    assert "managed HPC broker" in p.shown("success")[0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fails", "level", "phrase"),
    [
        (False, "success", "Remote directory: `/cluster/home/lab`"),
        (True, "error", "Managed Euler connection failed: broker down"),
    ],
)
def test_testing_the_broker_connection(page, fails, level, phrase):
    p = page(broker="http://broker:8780", clicks=("Test managed Euler connection",))
    if fails:
        p.factory.side_effect = RuntimeError("broker down")
    p.render()

    assert any(phrase in m for m in p.shown(level))


# --- Password login ---------------------------------------------------------------------


@pytest.mark.unit
def test_saving_stores_the_credentials_and_drops_cached_connections(page):
    old = MagicMock()
    p = page(clicks=("💾 Save Credentials",), hpc_connections={"euler": old})

    assert p.render() is True
    p.set_creds.assert_called_once_with(
        host="euler.ethz.ch",
        user="lab",
        password="s3cret",
        port=2222,
        session_id="sess-1",
    )
    # A connection opened with the old login must not be reused with the new one.
    old.close.assert_called_once()
    assert "hpc_connections" not in p.st.session_state
    assert p.flashed == ["Credentials saved"]


@pytest.mark.unit
def test_rejected_credentials_are_reported_not_stored(page):
    p = page(clicks=("💾 Save Credentials",))
    p.set_creds.return_value = (False, "Invalid hostname")

    assert p.render() is False
    assert p.shown("error") == ["❌ Invalid hostname"]


@pytest.mark.unit
@pytest.mark.parametrize("button", ["💾 Save Credentials", "🔌 Test Connection"])
def test_every_field_is_required(page, button):
    p = page(clicks=(button,), fields={"ssh_password_input": ""})
    p.render()

    p.set_creds.assert_not_called()
    assert p.shown("error")[0].startswith("Please fill in all fields")


@pytest.mark.unit
@pytest.mark.parametrize("fails", [False, True])
def test_testing_never_stores_the_credentials(page, fails):
    """A test must not replace a saved login, least of all with one that fails."""
    p = page(clicks=("🔌 Test Connection",))
    if fails:
        p.hpc.get_remote_directory.side_effect = RuntimeError("Authentication failed")
    p.render()

    p.set_creds.assert_not_called()


@pytest.mark.unit
def test_a_test_with_a_bad_hostname_is_refused_before_connecting(page):
    p = page(clicks=("🔌 Test Connection",), fields={"ssh_host_input": "bad host!"})
    p.render()

    p.hpc_cls.assert_not_called()
    assert p.shown("error") == ["❌ Invalid hostname format: bad host!"]


@pytest.mark.unit
def test_a_successful_test_shows_the_remote_directory(page):
    p = page(clicks=("🔌 Test Connection",))
    p.render()

    p.hpc_cls.assert_called_once_with(
        host="euler.ethz.ch", user="lab", password="s3cret", port=2222
    )
    assert "Remote directory: `/cluster/home/lab`" in p.shown("success")[-1]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("Authentication failed for lab with s3cret", "Authentication failed"),
        ("Operation timed out", "timed out"),
        ("Connection refused", "refused"),
        ("paramiko: weird internal state s3cret", "Connection failed"),
    ],
)
def test_a_failed_test_explains_without_echoing_the_error(page, raw, shown):
    """The raw error can carry the password; the message never does."""
    p = page(clicks=("🔌 Test Connection",))
    p.hpc.get_remote_directory.side_effect = RuntimeError(raw)
    p.render()

    (message,) = p.shown("error")
    assert shown in message
    assert "s3cret" not in message


@pytest.mark.unit
def test_stored_credentials_are_shown_and_can_be_cleared(page):
    creds = {"host": "euler.ethz.ch", "user": "lab", "port": 22}
    old = MagicMock()
    p = page(
        clicks=("🗑️ Clear Credentials",), creds=creds, hpc_connections={"euler": old}
    )

    assert p.render() is True
    assert "lab@euler.ethz.ch" in p.shown("success")[0]
    p.clear_creds.assert_called_once_with("sess-1")
    # The job monitor's connection still holds the cleared password.
    old.close.assert_called_once()
    assert "hpc_connections" not in p.st.session_state
    assert p.flashed == ["Credentials cleared. Will use SSH config for authentication."]


# --- SSH config login -------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("fails", [False, True])
def test_testing_ssh_config_uses_the_alias(page, monkeypatch, fails):
    monkeypatch.setattr(settings.config, "hpc_host_alias", "euler")
    p = page(mode="SSH Config (default)", clicks=("🔌 Test SSH Config Connection",))
    if fails:
        p.hpc.get_remote_directory.side_effect = RuntimeError(
            "Permission denied (publickey)"
        )
    p.render()

    p.hpc_cls.assert_called_once_with(host_alias="euler")
    p.clear_creds.assert_not_called()  # testing the key must not drop a saved password
    if fails:
        assert p.shown("error") == [
            "❌ Connection failed: Permission denied (publickey)"
        ]
        assert "`euler` is configured in `~/.ssh/config`" in p.shown("info")[-1]
    else:
        assert "Remote directory" in p.shown("success")[-1]
