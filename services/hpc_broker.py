#!/usr/bin/env python3
"""Least-privilege HTTP broker for EngiAI's Euler integration.

The broker runs natively on the Docker host under a dedicated macOS service
account.  Only that account can read the Euler SSH private key.  The chatbot
receives a bearer capability for this deliberately small API, never the key or
the Euler account password.

This module intentionally uses only the Python standard library so the broker
can run as a LaunchDaemon without installing the EngiAI application stack on
the host.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import shlex
import socket
import stat
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger("engiai.hpc_broker")

_JOB_ID_RE = re.compile(r"^\d+(?:_\d+)?$")
_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_DIRECTIVE_RE = re.compile(r"^#SBATCH\s+--([A-Za-z0-9-]+)(?:[=\s]+(.+?))?\s*$")
_MEMORY_RE = re.compile(r"^(\d+(?:\.\d+)?)([KMGT]?)B?$", re.IGNORECASE)
_INTEGER_RE = re.compile(r"^\d+$")
_MINUTE_SECONDS = 60
_TWO_FIELD_TIME = 2
_ENDPOINT_CACHE_SECONDS = 30
_MIN_TOKEN_CHARACTERS = 32
_MAX_TCP_PORT = 65535


class BrokerError(RuntimeError):
    """Expected request failure with an HTTP status code."""

    def __init__(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class SSHEndpoint:
    """One network route to the same Euler SSH service."""

    host: str
    port: int = 22
    host_key_alias: str = ""


@dataclass(frozen=True)
class SlurmLimits:
    """Broker-side resource ceilings applied to every submitted script."""

    max_cpus: int = 16
    max_gpus: int = 2
    max_memory_gb: float = 256.0
    max_time_seconds: int = 24 * 60 * 60
    max_array_tasks: int = 16
    max_active_jobs: int = 4


@dataclass(frozen=True)
class BrokerConfig:
    """Validated broker configuration loaded from a root-managed JSON file."""

    username: str
    identity_file: Path
    known_hosts_file: Path
    token_file: Path
    audit_log: Path
    endpoints: tuple[SSHEndpoint, ...]
    allowed_remote_roots: tuple[str, ...]
    limits: SlurmLimits
    listen_host: str = "127.0.0.1"
    listen_port: int = 8780
    connect_timeout_seconds: int = 8
    command_timeout_seconds: int = 120
    max_file_bytes: int = 10 * 1024 * 1024

    @classmethod
    def load(cls, path: Path) -> BrokerConfig:  # noqa: PLR0912
        """Load configuration and reject insecure or incomplete values."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot load broker config {path}: {exc}") from exc

        ssh_data = data.get("ssh", {})
        endpoint_data = ssh_data.get("endpoints", [])
        endpoints = tuple(
            SSHEndpoint(
                host=str(item["host"]),
                port=int(item.get("port", 22)),
                host_key_alias=str(item.get("host_key_alias", "")),
            )
            for item in endpoint_data
        )
        if not endpoints:
            raise RuntimeError("Broker config requires at least one SSH endpoint")
        for endpoint in endpoints:
            if not re.fullmatch(r"[A-Za-z0-9.-]+", endpoint.host):
                raise RuntimeError(
                    f"Broker config has an invalid SSH host: {endpoint.host}"
                )
            if not 1 <= endpoint.port <= _MAX_TCP_PORT:
                raise RuntimeError(
                    f"Broker config has an invalid SSH port: {endpoint.port}"
                )
            if endpoint.host_key_alias and not re.fullmatch(
                r"[A-Za-z0-9.-]+", endpoint.host_key_alias
            ):
                raise RuntimeError("Broker config has an invalid SSH host-key alias")

        roots = tuple(data.get("allowed_remote_roots", ()))
        if not roots:
            raise RuntimeError("Broker config requires allowed_remote_roots")
        for root in roots:
            _validate_remote_path_syntax(root)

        limit_data = data.get("limits", {})
        limits = SlurmLimits(
            max_cpus=int(limit_data.get("max_cpus", 16)),
            max_gpus=int(limit_data.get("max_gpus", 2)),
            max_memory_gb=float(limit_data.get("max_memory_gb", 256)),
            max_time_seconds=int(limit_data.get("max_time_seconds", 86400)),
            max_array_tasks=int(limit_data.get("max_array_tasks", 16)),
            max_active_jobs=int(limit_data.get("max_active_jobs", 4)),
        )

        config = cls(
            username=str(ssh_data.get("username", "")),
            identity_file=Path(str(ssh_data.get("identity_file", ""))),
            known_hosts_file=Path(str(ssh_data.get("known_hosts_file", ""))),
            token_file=Path(str(data.get("token_file", ""))),
            audit_log=Path(str(data.get("audit_log", ""))),
            endpoints=endpoints,
            allowed_remote_roots=roots,
            limits=limits,
            listen_host=str(data.get("listen_host", "127.0.0.1")),
            listen_port=int(data.get("listen_port", 8780)),
            connect_timeout_seconds=int(data.get("connect_timeout_seconds", 8)),
            command_timeout_seconds=int(data.get("command_timeout_seconds", 120)),
            max_file_bytes=int(data.get("max_file_bytes", 10 * 1024 * 1024)),
        )
        if not config.username or not re.fullmatch(r"[A-Za-z0-9_-]+", config.username):
            raise RuntimeError("Broker config has an invalid SSH username")
        if config.listen_host not in {"127.0.0.1", "::1"}:
            raise RuntimeError("The HPC broker may only listen on loopback")
        for required_file in (
            config.identity_file,
            config.known_hosts_file,
            config.token_file,
        ):
            if not required_file.is_file():
                raise RuntimeError(
                    f"Required broker file does not exist: {required_file}"
                )
        for private_file in (config.identity_file, config.token_file):
            if stat.S_IMODE(private_file.stat().st_mode) & 0o077:
                raise RuntimeError(
                    f"Sensitive broker file must not be group/world accessible: {private_file}"
                )
        if (
            config.limits.max_cpus < 1
            or config.limits.max_gpus < 0
            or config.limits.max_memory_gb <= 0
            or config.limits.max_time_seconds < 1
            or config.limits.max_array_tasks < 1
            or config.limits.max_active_jobs < 1
        ):
            raise RuntimeError("Broker resource limits must be positive")
        return config


def _validate_remote_path_syntax(remote_path: str) -> None:
    """Reject shell syntax and traversal in an Euler-side path."""
    if not remote_path.startswith("~/"):
        raise BrokerError("Remote paths must be relative to the Euler home directory")
    if any(
        char
        not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._~/-"
        for char in remote_path
    ):
        raise BrokerError("Remote path contains unsupported characters")
    parts = PurePosixPath(remote_path[2:]).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise BrokerError("Remote path contains an invalid component")


def _normalise_remote_path(remote_path: str, roots: tuple[str, ...]) -> str:
    """Validate a path and ensure it remains under an allowed remote root."""
    _validate_remote_path_syntax(remote_path)
    normalised = "~/" + PurePosixPath(remote_path[2:]).as_posix()
    if not any(
        normalised == root or normalised.startswith(f"{root}/") for root in roots
    ):
        raise BrokerError("Remote path is outside the broker's allowed directories")
    return normalised


def _shell_path(remote_path: str) -> str:
    """Convert a validated ~/ path into a shell-safe $HOME expression."""
    relative = remote_path[2:]
    return f'"$HOME"/{shlex.quote(relative)}'


def _parse_memory_gb(value: str) -> float:
    match = _MEMORY_RE.fullmatch(value.strip())
    if not match:
        raise BrokerError(f"Unsupported SLURM memory value: {value}")
    amount = float(match.group(1))
    if amount <= 0:
        raise BrokerError("SLURM memory requests must be greater than zero")
    unit = match.group(2).upper()
    factors = {"": 1 / 1024, "K": 1 / (1024 * 1024), "M": 1 / 1024, "G": 1, "T": 1024}
    return amount * factors[unit]


def _parse_time_seconds(value: str) -> int:
    """Parse SLURM's common minutes, HH:MM:SS, or D-HH:MM:SS formats."""
    value = value.strip()
    if _INTEGER_RE.fullmatch(value):
        total = int(value) * _MINUTE_SECONDS
        if total < 1:
            raise BrokerError("SLURM time requests must be greater than zero")
        return total
    days = 0
    if "-" in value:
        day_text, value = value.split("-", 1)
        if not _INTEGER_RE.fullmatch(day_text):
            raise BrokerError(f"Unsupported SLURM time value: {value}")
        days = int(day_text)
    fields = value.split(":")
    if len(fields) not in {2, 3} or not all(
        _INTEGER_RE.fullmatch(field) for field in fields
    ):
        raise BrokerError(f"Unsupported SLURM time value: {value}")
    if len(fields) == _TWO_FIELD_TIME:
        hours, minutes, seconds = 0, int(fields[0]), int(fields[1])
    else:
        hours, minutes, seconds = map(int, fields)
    if minutes >= _MINUTE_SECONDS or seconds >= _MINUTE_SECONDS:
        raise BrokerError(f"Unsupported SLURM time value: {value}")
    total = days * 86400 + hours * 3600 + minutes * 60 + seconds
    if total < 1:
        raise BrokerError("SLURM time requests must be greater than zero")
    return total


def _parse_gpu_count(value: str) -> int:
    """Parse --gpus=N, --gpus=type:N, or --gres=gpu:type:N."""
    fields = value.strip().split(":")
    count = fields[-1]
    if not _INTEGER_RE.fullmatch(count):
        raise BrokerError(f"Unsupported SLURM GPU value: {value}")
    return int(count)


def _parse_positive_int(value: str, directive: str) -> int:
    value = value.strip()
    if not _INTEGER_RE.fullmatch(value) or int(value) < 1:
        raise BrokerError(f"Unsupported SLURM --{directive} value: {value}")
    return int(value)


def _parse_array_count(value: str) -> int:
    """Conservatively count tasks in simple SLURM array expressions."""
    expression = value.split("%", 1)[0]
    total = 0
    for item in expression.split(","):
        if "-" in item:
            range_text, *step_text = item.split(":", 1)
            start_text, end_text = range_text.split("-", 1)
            if not (
                _INTEGER_RE.fullmatch(start_text) and _INTEGER_RE.fullmatch(end_text)
            ):
                raise BrokerError(f"Unsupported SLURM array value: {value}")
            step = int(step_text[0]) if step_text else 1
            start, end = int(start_text), int(end_text)
            if step < 1 or end < start:
                raise BrokerError(f"Unsupported SLURM array value: {value}")
            total += ((end - start) // step) + 1
        elif _INTEGER_RE.fullmatch(item):
            total += 1
        else:
            raise BrokerError(f"Unsupported SLURM array value: {value}")
    return total


class SlurmPolicy:
    """Validate SLURM directives before the script can reach Euler."""

    _FORBIDDEN = frozenset({"account", "qos", "reservation"})
    _ALLOWED = frozenset(
        {
            "array",
            "constraint",
            "cpus-per-task",
            "error",
            "gpus",
            "gres",
            "job-name",
            "mail-type",
            "mail-user",
            "mem-per-cpu",
            "ntasks",
            "output",
            "partition",
            "time",
        }
    )

    def __init__(self, limits: SlurmLimits) -> None:
        self.limits = limits

    def validate(self, script: bytes) -> dict[str, float | int]:  # noqa: PLR0912
        try:
            text = script.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BrokerError("SLURM scripts must be UTF-8 text") from exc
        if not text.startswith("#!") or "#SBATCH" not in text:
            raise BrokerError("SLURM script requires a shebang and #SBATCH directives")

        directives: dict[str, str] = {}
        for line in text.splitlines():
            if not line.strip().startswith("#SBATCH"):
                continue
            match = _DIRECTIVE_RE.match(line.strip())
            if not match:
                raise BrokerError(
                    "Every #SBATCH directive must use the explicit --name=value form"
                )
            name = match.group(1).lower()
            if name not in self._ALLOWED and name not in self._FORBIDDEN:
                raise BrokerError(f"Unsupported SLURM directive: --{name}")
            directives[name] = (match.group(2) or "").strip()

        forbidden = sorted(self._FORBIDDEN.intersection(directives))
        if forbidden:
            raise BrokerError(
                "SLURM script may not override broker-managed directives: "
                + ", ".join(f"--{name}" for name in forbidden)
            )

        ntasks = _parse_positive_int(directives.get("ntasks", "1"), "ntasks")
        cpus_per_task = _parse_positive_int(
            directives.get("cpus-per-task", "1"), "cpus-per-task"
        )
        total_cpus = ntasks * cpus_per_task
        if total_cpus > self.limits.max_cpus:
            raise BrokerError(
                f"SLURM request uses {total_cpus} CPUs; broker limit is {self.limits.max_cpus}"
            )

        gpu_value = directives.get("gpus", directives.get("gres", "0"))
        if "gres" in directives and not directives["gres"].startswith("gpu:"):
            raise BrokerError("The broker only supports GPU --gres requests")
        gpus = _parse_gpu_count(gpu_value) if gpu_value != "0" else 0
        if gpus > self.limits.max_gpus:
            raise BrokerError(
                f"SLURM request uses {gpus} GPUs; broker limit is {self.limits.max_gpus}"
            )

        memory_gb = (
            _parse_memory_gb(directives["mem-per-cpu"]) * total_cpus
            if "mem-per-cpu" in directives
            else 0.0
        )
        if memory_gb > self.limits.max_memory_gb:
            raise BrokerError(
                f"SLURM request uses {memory_gb:g} GB; broker limit is {self.limits.max_memory_gb:g} GB"
            )

        walltime = _parse_time_seconds(directives.get("time", "1-00:00:00"))
        if walltime > self.limits.max_time_seconds:
            raise BrokerError(
                f"SLURM request uses {walltime} seconds; broker limit is {self.limits.max_time_seconds}"
            )

        array_tasks = (
            _parse_array_count(directives["array"]) if "array" in directives else 1
        )
        if array_tasks > self.limits.max_array_tasks:
            raise BrokerError(
                f"SLURM array has {array_tasks} tasks; broker limit is {self.limits.max_array_tasks}"
            )
        return {
            "cpus": total_cpus,
            "gpus": gpus,
            "memory_gb": memory_gb,
            "time_seconds": walltime,
            "array_tasks": array_tasks,
        }


class SSHRunner:
    """Execute controlled commands against Euler using a protected SSH key."""

    def __init__(self, config: BrokerConfig) -> None:
        self.config = config
        self._cached_endpoint: SSHEndpoint | None = None
        self._endpoint_cached_at = 0.0
        self._endpoint_lock = threading.Lock()

    def _select_endpoint(self) -> SSHEndpoint:
        with self._endpoint_lock:
            if (
                self._cached_endpoint
                and time.monotonic() - self._endpoint_cached_at
                < _ENDPOINT_CACHE_SECONDS
            ):
                return self._cached_endpoint
            for endpoint in self.config.endpoints:
                try:
                    with socket.create_connection(
                        (endpoint.host, endpoint.port), timeout=1.5
                    ):
                        self._cached_endpoint = endpoint
                        self._endpoint_cached_at = time.monotonic()
                        return endpoint
                except OSError:
                    continue
        raise BrokerError(
            "No configured route to Euler is reachable", HTTPStatus.BAD_GATEWAY
        )

    def _options(self, endpoint: SSHEndpoint) -> list[str]:
        options = [
            "-o",
            "BatchMode=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            f"UserKnownHostsFile={self.config.known_hosts_file}",
            "-o",
            f"ConnectTimeout={self.config.connect_timeout_seconds}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=2",
            "-i",
            str(self.config.identity_file),
        ]
        if endpoint.host_key_alias:
            options.extend(("-o", f"HostKeyAlias={endpoint.host_key_alias}"))
        return options

    def _destination(self, endpoint: SSHEndpoint) -> str:
        return f"{self.config.username}@{endpoint.host}"

    def run(self, command: str, *, timeout: int | None = None) -> str:
        endpoint = self._select_endpoint()
        args = [
            "/usr/bin/ssh",
            *self._options(endpoint),
            "-p",
            str(endpoint.port),
            self._destination(endpoint),
            command,
        ]
        try:
            result = subprocess.run(
                args,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout or self.config.command_timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._cached_endpoint = None
            raise BrokerError(
                f"Euler SSH command failed: {type(exc).__name__}",
                HTTPStatus.BAD_GATEWAY,
            ) from exc
        if result.returncode != 0:
            self._cached_endpoint = None
            detail = result.stderr.strip()[-1000:] or f"exit code {result.returncode}"
            raise BrokerError(
                f"Euler SSH command failed: {detail}", HTTPStatus.BAD_GATEWAY
            )
        return result.stdout.strip()

    def _scp(self, endpoint: SSHEndpoint, source: str, destination: str) -> None:
        args = [
            "/usr/bin/scp",
            *self._options(endpoint),
            "-P",
            str(endpoint.port),
            source,
            destination,
        ]
        try:
            result = subprocess.run(
                args,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.config.command_timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            self._cached_endpoint = None
            raise BrokerError(
                f"Euler file transfer failed: {type(exc).__name__}",
                HTTPStatus.BAD_GATEWAY,
            ) from exc
        if result.returncode != 0:
            self._cached_endpoint = None
            detail = result.stderr.strip()[-1000:] or f"exit code {result.returncode}"
            raise BrokerError(
                f"Euler file transfer failed: {detail}", HTTPStatus.BAD_GATEWAY
            )

    def upload(self, content: bytes, remote_path: str) -> None:
        endpoint = self._select_endpoint()
        with tempfile.NamedTemporaryFile() as local_file:
            local_file.write(content)
            local_file.flush()
            destination = f"{self._destination(endpoint)}:{remote_path}"
            self._scp(endpoint, local_file.name, destination)

    def download(self, remote_path: str) -> bytes:
        endpoint = self._select_endpoint()
        with tempfile.NamedTemporaryFile() as local_file:
            source = f"{self._destination(endpoint)}:{remote_path}"
            self._scp(endpoint, source, local_file.name)
            local_file.seek(0)
            return local_file.read()


class HPCBroker:
    """Structured Euler operations exposed by the local HTTP service."""

    def __init__(self, config: BrokerConfig, runner: SSHRunner | None = None) -> None:
        self.config = config
        self.runner = runner or SSHRunner(config)
        self.policy = SlurmPolicy(config.limits)
        self.token = config.token_file.read_text(encoding="utf-8").strip()
        if len(self.token) < _MIN_TOKEN_CHARACTERS:
            raise RuntimeError("Broker token must contain at least 32 characters")
        self._audit_lock = threading.Lock()
        self._submit_lock = threading.Lock()
        config.audit_log.parent.mkdir(parents=True, exist_ok=True)
        with config.audit_log.open("a", encoding="utf-8"):
            pass

    def audit(self, operation: str, **details: Any) -> None:
        event = {"timestamp": time.time(), "operation": operation, **details}
        line = json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n"
        try:
            with (
                self._audit_lock,
                self.config.audit_log.open("a", encoding="utf-8") as handle,
            ):
                handle.write(line)
        except OSError:
            # An irreversible Euler operation may already have succeeded. Do not
            # turn an audit-write failure into a client retry and duplicate job.
            logger.critical("Could not append to the HPC audit log", exc_info=True)

    def path(self, remote_path: str) -> str:
        return _normalise_remote_path(remote_path, self.config.allowed_remote_roots)

    def ensure_directory(self, remote_dir: str) -> None:
        remote_dir = self.path(remote_dir)
        self.runner.run(f"mkdir -p -- {_shell_path(remote_dir)}")
        self.audit("ensure_directory", remote_dir=remote_dir)

    def remove_file(self, remote_path: str) -> None:
        remote_path = self.path(remote_path)
        self.runner.run(f"rm -f -- {_shell_path(remote_path)}")
        self.audit("remove_file", remote_path=remote_path)

    def upload(self, remote_path: str, content: bytes) -> None:
        remote_path = self.path(remote_path)
        if len(content) > self.config.max_file_bytes:
            raise BrokerError(
                "Uploaded file exceeds the broker size limit",
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        parent = "~/" + PurePosixPath(remote_path[2:]).parent.as_posix()
        self.ensure_directory(parent)
        self.runner.upload(content, remote_path)
        self.audit(
            "upload",
            remote_path=remote_path,
            size=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
        )

    def download(self, remote_path: str) -> bytes:
        remote_path = self.path(remote_path)
        content = self.runner.download(remote_path)
        if len(content) > self.config.max_file_bytes:
            raise BrokerError(
                "Downloaded file exceeds the broker size limit",
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
        self.audit("download", remote_path=remote_path, size=len(content))
        return content

    def remote_directory(self) -> str:
        result = self.runner.run("pwd")
        self.audit("test_connection")
        return result

    def validate_remote_slurm(self, remote_path: str) -> str:
        remote_path = self.path(remote_path)
        result = self.runner.run(f"sbatch --test-only {_shell_path(remote_path)}")
        self.audit("validate_slurm", remote_path=remote_path)
        return result

    def active_jobs(self) -> str:
        result = self.runner.run('squeue -u "$USER"')
        self.audit("active_jobs")
        return result

    def _active_job_count(self) -> int:
        output = self.runner.run('squeue -h -u "$USER" -o "%A"')
        return len({line.strip() for line in output.splitlines() if line.strip()})

    def _remove_rejected_submission(self, remote_path: str) -> None:
        """Best-effort cleanup without hiding the original submission failure."""
        try:
            self.remove_file(remote_path)
        except Exception as cleanup_error:
            logger.exception("Could not remove a rejected SLURM script")
            self.audit(
                "submit_cleanup_failed",
                remote_path=remote_path,
                error=type(cleanup_error).__name__,
            )

    def submit(
        self, filename: str, remote_dir: str, content: bytes
    ) -> tuple[str, dict[str, float | int]]:
        if not _FILENAME_RE.fullmatch(filename) or not filename.endswith(
            (".slurm", ".sh")
        ):
            raise BrokerError("Invalid SLURM filename")
        resources = self.policy.validate(content)
        remote_dir = self.path(remote_dir)
        remote_path = self.path(f"{remote_dir}/{filename}")
        self.audit(
            "submit_attempt",
            remote_path=remote_path,
            resources=resources,
            sha256=hashlib.sha256(content).hexdigest(),
        )
        # Keep the active-job check and sbatch atomic inside this broker process.
        with self._submit_lock:
            active_count = self._active_job_count()
            if active_count >= self.config.limits.max_active_jobs:
                raise BrokerError(
                    f"The technical account already has {active_count} active jobs; broker limit is {self.config.limits.max_active_jobs}",
                    HTTPStatus.TOO_MANY_REQUESTS,
                )
            self.upload(remote_path, content)
            try:
                output = self.runner.run(
                    f"cd {_shell_path(remote_dir)} && sbatch -- {shlex.quote(filename)}"
                )
            except Exception:
                self._remove_rejected_submission(remote_path)
                raise
            match = re.search(r"Submitted batch job (\d+)", output)
            if not match:
                self._remove_rejected_submission(remote_path)
                raise BrokerError(
                    f"Could not parse job id from sbatch output: {output}",
                    HTTPStatus.BAD_GATEWAY,
                )
        job_id = match.group(1)
        self.audit(
            "submit_job", job_id=job_id, remote_path=remote_path, resources=resources
        )
        return job_id, resources

    def status(self, job_id: str) -> str:
        job_id = self._job_id(job_id)
        result = self.runner.run(f"squeue -j {job_id}")
        self.audit("job_status", job_id=job_id)
        return result or f"Job {job_id} not found or completed"

    def final_state(self, job_id: str) -> tuple[str, str]:
        job_id = self._job_id(job_id)
        output = self.runner.run(f"sacct -j {job_id} -n -P -X --format=State,ExitCode")
        line = next((line for line in output.splitlines() if line.strip()), "")
        parts = line.split("|") if line else []
        state = parts[0].strip().split()[0] if parts and parts[0].strip() else ""
        exit_code = parts[1].strip() if len(parts) > 1 else ""
        self.audit("job_final_state", job_id=job_id, state=state, exit_code=exit_code)
        return state, exit_code

    def cancel(self, job_ids: list[str]) -> None:
        validated = [self._job_id(job_id) for job_id in job_ids]
        if not validated:
            raise BrokerError("At least one job id is required")
        self.runner.run("scancel " + " ".join(validated))
        self.audit("cancel_jobs", job_ids=validated)

    def outputs(self, job_id: str, remote_dir: str) -> list[dict[str, str]]:
        job_id = self._job_id(job_id)
        remote_dir = self.path(remote_dir)
        directory = _shell_path(remote_dir)
        command = (
            f"find {directory} -maxdepth 1 -type f "
            f"\\( -name 'engiopt_*_{job_id}.out' -o -name 'engiopt_*_{job_id}.err' \\) -print"
        )
        paths = [line for line in self.runner.run(command).splitlines() if line.strip()]
        home = self.runner.run('printf "%s" "$HOME"')
        files: list[dict[str, str]] = []
        for path in paths:
            if not path.startswith(f"{home}/"):
                continue
            remote_path = "~/" + path[len(home) + 1 :]
            content = self.download(remote_path)
            files.append(
                {
                    "name": PurePosixPath(remote_path).name,
                    "content_base64": base64.b64encode(content).decode("ascii"),
                }
            )
        self.audit("job_outputs", job_id=job_id, file_count=len(files))
        return files

    def diagnostics(self, job_id: str, remote_dir: str) -> tuple[str, str]:
        job_id = self._job_id(job_id)
        remote_dir = self.path(remote_dir)
        directory = _shell_path(remote_dir)
        sacct = self.runner.run(
            f"sacct -j {job_id} --format=State,ExitCode --noheader --parsable2 | head -1"
        )
        logs = self.runner.run(
            f"{{ tail -n 400 {directory}/engiopt_*_{job_id}.err 2>/dev/null; "
            f"printf '%s\\n' '----- STDOUT -----'; "
            f"tail -n 100 {directory}/engiopt_*_{job_id}.out 2>/dev/null; }} || true"
        )
        self.audit("job_diagnostics", job_id=job_id)
        return sacct, logs

    @staticmethod
    def _job_id(job_id: str) -> str:
        if not _JOB_ID_RE.fullmatch(job_id):
            raise BrokerError("Invalid SLURM job id")
        return job_id


def _decode_content(data: dict[str, Any], max_bytes: int) -> bytes:
    encoded = data.get("content_base64")
    if not isinstance(encoded, str):
        raise BrokerError("content_base64 is required")
    try:
        content = base64.b64decode(encoded, validate=True)
    except ValueError as exc:
        raise BrokerError("content_base64 is invalid") from exc
    if len(content) > max_bytes:
        raise BrokerError(
            "File exceeds the broker size limit", HTTPStatus.REQUEST_ENTITY_TOO_LARGE
        )
    return content


class BrokerHTTPServer(ThreadingHTTPServer):
    """HTTP server carrying the broker implementation."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], broker: HPCBroker) -> None:
        super().__init__(address, BrokerRequestHandler)
        self.broker = broker


class BrokerRequestHandler(BaseHTTPRequestHandler):
    """Minimal authenticated JSON API for the broker."""

    server: BrokerHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        logger.info("%s - %s", self.client_address[0], format % args)

    def _authorised(self) -> bool:
        supplied = self.headers.get("Authorization", "")
        expected = f"Bearer {self.server.broker.token}"
        return hmac.compare_digest(supplied, expected)

    def _json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        max_body = int(self.server.broker.config.max_file_bytes * 1.5) + 4096
        if length < 1 or length > max_body:
            raise BrokerError(
                "Invalid request body size", HTTPStatus.REQUEST_ENTITY_TOO_LARGE
            )
        try:
            value = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BrokerError("Request body must be JSON") from exc
        if not isinstance(value, dict):
            raise BrokerError("Request body must be a JSON object")
        return value

    def _send(self, status: int, data: dict[str, Any]) -> None:
        payload = json.dumps(data, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _dispatch(self) -> tuple[int, dict[str, Any]]:  # noqa: PLR0911, PLR0912
        broker = self.server.broker
        path = urlparse(self.path).path
        if self.command == "GET" and path == "/health":
            return HTTPStatus.OK, {"status": "healthy"}
        if not self._authorised():
            raise BrokerError("Unauthorised", HTTPStatus.UNAUTHORIZED)

        if self.command == "POST" and path == "/v1/test":
            return HTTPStatus.OK, {"remote_directory": broker.remote_directory()}
        if self.command == "POST" and path == "/v1/directories":
            data = self._json_body()
            broker.ensure_directory(str(data.get("remote_dir", "")))
            return HTTPStatus.OK, {"success": True}
        if self.command == "POST" and path == "/v1/files/upload":
            data = self._json_body()
            broker.upload(
                str(data.get("remote_path", "")),
                _decode_content(data, broker.config.max_file_bytes),
            )
            return HTTPStatus.OK, {"success": True}
        if self.command == "POST" and path == "/v1/files/download":
            data = self._json_body()
            content = broker.download(str(data.get("remote_path", "")))
            return HTTPStatus.OK, {
                "content_base64": base64.b64encode(content).decode("ascii")
            }
        if self.command == "POST" and path == "/v1/files/remove":
            data = self._json_body()
            broker.remove_file(str(data.get("remote_path", "")))
            return HTTPStatus.OK, {"success": True}
        if self.command == "POST" and path == "/v1/slurm/validate":
            data = self._json_body()
            output = broker.validate_remote_slurm(str(data.get("remote_path", "")))
            return HTTPStatus.OK, {"output": output}
        if self.command == "POST" and path == "/v1/jobs/submit":
            data = self._json_body()
            job_id, resources = broker.submit(
                str(data.get("filename", "")),
                str(data.get("remote_dir", "")),
                _decode_content(data, broker.config.max_file_bytes),
            )
            return HTTPStatus.OK, {"job_id": job_id, "resources": resources}
        if self.command == "POST" and path == "/v1/jobs/cancel":
            data = self._json_body()
            job_ids = data.get("job_ids", [])
            if not isinstance(job_ids, list):
                raise BrokerError("job_ids must be a list")
            broker.cancel([str(job_id) for job_id in job_ids])
            return HTTPStatus.OK, {"success": True}
        if self.command == "POST" and path == "/v1/jobs/active":
            return HTTPStatus.OK, {"output": broker.active_jobs()}

        job_match = re.fullmatch(
            r"/v1/jobs/(\d+(?:_\d+)?)/(status|final|outputs|diagnostics)", path
        )
        if self.command == "POST" and job_match:
            job_id, operation = job_match.groups()
            if operation == "status":
                return HTTPStatus.OK, {"output": broker.status(job_id)}
            if operation == "final":
                state, exit_code = broker.final_state(job_id)
                return HTTPStatus.OK, {"state": state, "exit_code": exit_code}
            data = self._json_body()
            remote_dir = str(data.get("remote_dir", ""))
            if operation == "outputs":
                return HTTPStatus.OK, {"files": broker.outputs(job_id, remote_dir)}
            sacct, logs = broker.diagnostics(job_id, remote_dir)
            return HTTPStatus.OK, {"sacct": sacct, "logs": logs}

        raise BrokerError("Unknown endpoint", HTTPStatus.NOT_FOUND)

    def _handle(self) -> None:
        try:
            status, data = self._dispatch()
        except BrokerError as exc:
            self.server.broker.audit(
                "request_rejected",
                client=self.client_address[0],
                method=self.command,
                path=urlparse(self.path).path[:512],
                status=int(exc.status),
                reason=str(exc)[:1000],
            )
            self._send(int(exc.status), {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - last-resort service guard
            logger.exception("Unhandled broker request failure")
            self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": type(exc).__name__})
        else:
            self._send(int(status), data)

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EngiAI HPC broker")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    logging.basicConfig(
        level=os.getenv("ENGIAI_HPC_BROKER_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    config = BrokerConfig.load(args.config)
    broker = HPCBroker(config)
    server = BrokerHTTPServer((config.listen_host, config.listen_port), broker)
    logger.info("HPC broker listening on %s:%d", config.listen_host, config.listen_port)
    server.serve_forever()


if __name__ == "__main__":
    main()
