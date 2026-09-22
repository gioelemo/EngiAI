#!/bin/bash
set -euo pipefail

SERVICE_USER="_engiai_hpc"
SERVICE_LABEL="ch.ethz.ideal.engiai-hpc-broker"
SERVICE_HOME="/var/db/engiai-hpc"
INSTALL_DIR="/Library/Application Support/EngiAI/HPC Broker"
PLIST_PATH="/Library/LaunchDaemons/${SERVICE_LABEL}.plist"
CLIENT_USER="ideal-lab"
EULER_USER=""
PYTHON_BIN=""
KNOWN_HOSTS_SOURCE=""

usage() {
    printf '%s\n' \
        "Usage: sudo $0 --euler-user USER [--client-user USER] [--python PATH] [--known-hosts PATH]" \
        "" \
        "Installs the EngiAI Euler broker as a least-privilege macOS LaunchDaemon."
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --euler-user)
            EULER_USER="${2:-}"
            shift 2
            ;;
        --client-user)
            CLIENT_USER="${2:-}"
            shift 2
            ;;
        --python)
            PYTHON_BIN="${2:-}"
            shift 2
            ;;
        --known-hosts)
            KNOWN_HOSTS_SOURCE="${2:-}"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ "$(id -u)" -ne 0 ]; then
    printf 'Run this installer with sudo.\n' >&2
    exit 1
fi
if ! [[ "$EULER_USER" =~ ^[A-Za-z0-9_-]+$ ]]; then
    printf 'A valid --euler-user is required.\n' >&2
    exit 2
fi
if ! id "$CLIENT_USER" >/dev/null 2>&1; then
    printf 'Client user does not exist: %s\n' "$CLIENT_USER" >&2
    exit 2
fi
if [ -n "$KNOWN_HOSTS_SOURCE" ] && [ ! -f "$KNOWN_HOSTS_SOURCE" ]; then
    printf 'Known-hosts source does not exist: %s\n' "$KNOWN_HOSTS_SOURCE" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BROKER_SOURCE="$PROJECT_ROOT/services/hpc_broker.py"
if [ ! -f "$BROKER_SOURCE" ]; then
    printf 'Broker source not found: %s\n' "$BROKER_SOURCE" >&2
    exit 1
fi

if [ -z "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || true)"
fi
if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
    printf 'A working Python 3 executable is required; pass --python PATH.\n' >&2
    exit 1
fi

if ! id "$SERVICE_USER" >/dev/null 2>&1; then
    SERVICE_UID=""
    candidate=450
    while [ "$candidate" -le 499 ]; do
        if ! /usr/bin/dscl . -search /Users UniqueID "$candidate" 2>/dev/null | /usr/bin/grep -q .; then
            SERVICE_UID="$candidate"
            break
        fi
        candidate=$((candidate + 1))
    done
    if [ -z "$SERVICE_UID" ]; then
        printf 'Could not allocate a hidden service UID.\n' >&2
        exit 1
    fi
    /usr/bin/dscl . -create "/Users/$SERVICE_USER"
    /usr/bin/dscl . -create "/Users/$SERVICE_USER" UserShell /usr/bin/false
    /usr/bin/dscl . -create "/Users/$SERVICE_USER" RealName "EngiAI HPC Broker"
    /usr/bin/dscl . -create "/Users/$SERVICE_USER" UniqueID "$SERVICE_UID"
    /usr/bin/dscl . -create "/Users/$SERVICE_USER" PrimaryGroupID 20
    /usr/bin/dscl . -create "/Users/$SERVICE_USER" NFSHomeDirectory "$SERVICE_HOME"
    /usr/bin/dscl . -create "/Users/$SERVICE_USER" IsHidden 1
fi

/usr/bin/install -d -m 0755 -o root -g wheel "$INSTALL_DIR"
/usr/bin/install -d -m 0700 -o "$SERVICE_USER" -g staff "$SERVICE_HOME"
/usr/bin/install -d -m 0700 -o "$SERVICE_USER" -g staff "$SERVICE_HOME/.ssh"
/usr/bin/install -m 0755 -o root -g wheel "$BROKER_SOURCE" "$INSTALL_DIR/hpc_broker.py"

IDENTITY_FILE="$SERVICE_HOME/.ssh/id_ed25519_euler"
KNOWN_HOSTS_FILE="$SERVICE_HOME/.ssh/known_hosts"
TOKEN_FILE="$SERVICE_HOME/broker.token"
CONFIG_FILE="$INSTALL_DIR/config.json"
AUDIT_LOG="/var/log/engiai-hpc-audit.jsonl"
SERVICE_LOG="/var/log/engiai-hpc-broker.log"
SERVICE_ERROR_LOG="/var/log/engiai-hpc-broker.error.log"

if [ ! -f "$IDENTITY_FILE" ]; then
    /usr/bin/sudo -u "$SERVICE_USER" /usr/bin/ssh-keygen \
        -q -t ed25519 -N "" -C "engiai-hpc-broker" -f "$IDENTITY_FILE"
fi
if [ -n "$KNOWN_HOSTS_SOURCE" ]; then
    /usr/bin/install -m 0600 -o "$SERVICE_USER" -g staff \
        "$KNOWN_HOSTS_SOURCE" "$KNOWN_HOSTS_FILE"
else
    /usr/bin/touch "$KNOWN_HOSTS_FILE"
fi
/usr/sbin/chown "$SERVICE_USER":staff "$KNOWN_HOSTS_FILE"
/bin/chmod 0600 "$KNOWN_HOSTS_FILE" "$IDENTITY_FILE"
/bin/chmod 0644 "$IDENTITY_FILE.pub"

if [ ! -f "$TOKEN_FILE" ]; then
    /usr/bin/openssl rand -hex 32 > "$TOKEN_FILE"
fi
/usr/sbin/chown "$SERVICE_USER":staff "$TOKEN_FILE"
/bin/chmod 0600 "$TOKEN_FILE"

for log_path in "$AUDIT_LOG" "$SERVICE_LOG" "$SERVICE_ERROR_LOG"; do
    /usr/bin/touch "$log_path"
    /usr/sbin/chown "$SERVICE_USER":staff "$log_path"
    /bin/chmod 0600 "$log_path"
done

/bin/cat > "$CONFIG_FILE" <<EOF
{
  "listen_host": "127.0.0.1",
  "listen_port": 8780,
  "token_file": "$TOKEN_FILE",
  "audit_log": "$AUDIT_LOG",
  "max_file_bytes": 10485760,
  "connect_timeout_seconds": 8,
  "command_timeout_seconds": 120,
  "ssh": {
    "username": "$EULER_USER",
    "identity_file": "$IDENTITY_FILE",
    "known_hosts_file": "$KNOWN_HOSTS_FILE",
    "endpoints": [
      {"host": "euler.ethz.ch", "port": 22, "host_key_alias": "euler.ethz.ch"},
      {"host": "127.0.0.1", "port": 2222, "host_key_alias": "euler.ethz.ch"}
    ]
  },
  "allowed_remote_roots": [
    "~/slurm_jobs",
    "~/training_scripts",
    "~/.engiai_slurm_validate"
  ],
  "limits": {
    "max_cpus": 16,
    "max_gpus": 2,
    "max_memory_gb": 256,
    "max_time_seconds": 86400,
    "max_array_tasks": 16,
    "max_active_jobs": 4
  }
}
EOF
/usr/sbin/chown root:wheel "$CONFIG_FILE"
/bin/chmod 0644 "$CONFIG_FILE"

/bin/cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$SERVICE_LABEL</string>
    <key>ProgramArguments</key>
    <array>
        <string>$PYTHON_BIN</string>
        <string>$INSTALL_DIR/hpc_broker.py</string>
        <string>--config</string>
        <string>$CONFIG_FILE</string>
    </array>
    <key>UserName</key>
    <string>$SERVICE_USER</string>
    <key>GroupName</key>
    <string>staff</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ProcessType</key>
    <string>Background</string>
    <key>StandardOutPath</key>
    <string>$SERVICE_LOG</string>
    <key>StandardErrorPath</key>
    <string>$SERVICE_ERROR_LOG</string>
</dict>
</plist>
EOF
/usr/sbin/chown root:wheel "$PLIST_PATH"
/bin/chmod 0644 "$PLIST_PATH"
/usr/bin/plutil -lint "$PLIST_PATH"

CLIENT_CONFIG_DIR="$(/usr/bin/dscl . -read "/Users/$CLIENT_USER" NFSHomeDirectory | /usr/bin/awk '{print $2}')/.config/engiai"
/usr/bin/install -d -m 0700 -o "$CLIENT_USER" -g staff "$CLIENT_CONFIG_DIR"
/usr/bin/install -m 0600 -o "$CLIENT_USER" -g staff "$TOKEN_FILE" "$CLIENT_CONFIG_DIR/hpc-broker.token"
/usr/bin/install -m 0644 -o "$CLIENT_USER" -g staff "$IDENTITY_FILE.pub" "$CLIENT_CONFIG_DIR/euler-broker.pub"

/bin/launchctl bootout system/$SERVICE_LABEL >/dev/null 2>&1 || true
/bin/launchctl bootstrap system "$PLIST_PATH"
/bin/launchctl kickstart -k system/$SERVICE_LABEL

printf '\nHPC broker installed.\n'
printf 'Public key to authorise on Euler:\n'
/bin/cat "$IDENTITY_FILE.pub"
printf '\nAdd these values to the EngiAI deployment environment:\n'
printf 'HPC_HOST_ALIAS=euler\n'
printf 'HPC_BROKER_URL=http://host.docker.internal:8780\n'
printf 'HPC_BROKER_TOKEN_HOST_FILE=%s/hpc-broker.token\n' "$CLIENT_CONFIG_DIR"
printf 'HPC_BROKER_TOKEN_FILE=/run/secrets/hpc_broker_token\n'
printf 'Public key copy: %s/euler-broker.pub\n' "$CLIENT_CONFIG_DIR"
