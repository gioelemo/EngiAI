# EngiAI — macOS launcher

A menu bar app that drives the EngiAI Docker Compose stack in this repository: start
and stop the services, see per-service health, open the dashboard, tail logs, and run
the HPC broker setup.

It is an AppKit app with an explicit `main.swift` and no window — `LSUIElement` is set,
so there is no Dock icon and no main menu, only the status item.

## Requirements

- macOS 15.6 or later
- Xcode 16 or later (the project builds against the macOS 15.6 deployment target)
- Docker Desktop, for anything that actually touches the stack

## Layout

```
macos-app/
├── EngineerAssistant.xcodeproj    # scheme: EngineerAssistant, product: EngiAI.app
├── EngineerAssistant/
│   ├── main.swift                 # NSApplication bootstrap, .accessory activation policy
│   ├── AppDelegate.swift          # status item, menu, notifications, HPC actions
│   ├── DockerManager.swift        # compose operations, status parsing, project folder
│   ├── HPCManager.swift           # Euler broker installer, SSH reachability probe
│   ├── TerminalLauncher.swift     # runs a .command file in Terminal
│   └── Assets.xcassets            # app icon, menu bar icon, logo
└── EngiAITests/                   # Swift Testing suites
```

There is no `Info.plist`: the target uses `GENERATE_INFOPLIST_FILE = YES`, and the keys
that matter are build settings (`INFOPLIST_KEY_LSUIElement`, `INFOPLIST_KEY_CFBundleDisplayName`).
Nothing from the repo is copied into the bundle — the app reads the checkout in place.

## Build, run, test

```bash
cd macos-app

# build
xcodebuild -project EngineerAssistant.xcodeproj -scheme EngineerAssistant build

# test
xcodebuild -project EngineerAssistant.xcodeproj -scheme EngineerAssistant \
  -destination 'platform=macOS' test
```

Or open `EngineerAssistant.xcodeproj` and use ⌘R / ⌘U. On launch, look for the EngiAI
mark in the menu bar — dimmed when nothing is running, a warning triangle when the stack
is partial, unhealthy, or unreachable.

The app is ad-hoc signed and runs **outside the App Sandbox** (`ENABLE_APP_SANDBOX = NO`),
which it has to be in order to exec `docker`. One consequence worth knowing: notification
authorization fails for an unsigned app running from DerivedData, so banners are silently
suppressed there and the menu's status line is the only feedback channel.

## How the project folder is resolved

`DockerManager` looks for the checkout in this order, and the first hit wins. Note the
split: only step 1 lives in `init()`, and steps 2–4 are `defaultProjectDirectory`, which
`init()` consults only when no path is stored.

1. The path stored by **Choose Project Folder…** in `UserDefaults`, if set — read in
   `DockerManager.init()`, which short-circuits the rest
2. The nearest enclosing checkout of `#filePath` — i.e. the checkout this binary was
   built from, since these sources live inside it
3. The nearest enclosing checkout of the app bundle — covers copying `EngiAI.app` into
   a different clone; the bundle normally sits in DerivedData rather than in the repo,
   which is why this ranks below the source path
4. `~/Desktop/engineer-assistant`, as a last resort for a bundle installed elsewhere

"Enclosing checkout" means the nearest ancestor directory holding **both**
`docker-compose.yml` and `docker-compose-wrapper.sh`. Requiring both matters: matching on
the compose file alone would let the app adopt any unrelated Compose project it happened
to sit under. Use **Choose Project Folder…** to override any of it; the choice persists.

Before every operation the folder is validated for `docker-compose.yml`,
`docker-compose-wrapper.sh`, and `.env`. A missing `.env` is offered as a one-click copy
from `.env.example`.

## What it runs

| Menu action | Command |
|---|---|
| Start Services | `bash docker-compose-wrapper.sh up -d` |
| Stop Services | `bash docker-compose-wrapper.sh down` |
| Status / Services submenu | `docker compose ps --all --format json` and `config --services` |
| View Logs | `docker compose logs -f`, in Terminal |

Everything runs with the project folder as the working directory and without `-f`, so
Compose resolves its own files — including a `COMPOSE_FILE` set in the project `.env`,
which is how the GPU and demo overlays are selected. Start, stop, status, and logs
therefore all describe the same stack.

Because a GUI app inherits launchd's minimal `PATH`, `DockerManager` splices Docker's own
bin directory plus the usual prefixes into the environment it hands to every subprocess.

## HPC submenu

- **Check Cluster Connection** — a non-interactive `ssh` probe with `BatchMode=yes` and
  `StrictHostKeyChecking=yes`, so it reports an untrusted host key instead of accepting
  one on your behalf. This tests *your* SSH access, not the broker's.
- **Set Up HPC Access…** — runs `scripts/install_hpc_broker_macos.sh` as root behind the
  system authorization prompt. The exact command is shown before anything is authorized,
  and the username is validated first because it is interpolated into that command.
- **Set Up Cluster Environment…** — copies `scripts/setup_engiopt_remote.sh` to the login
  node and runs it there, in Terminal, using your own SSH session.

## Troubleshooting

| Menu says | Meaning |
|---|---|
| Docker Desktop not installed | No `docker` in `/usr/local/bin`, `/opt/homebrew/bin`, or inside `Docker.app`. An **Install Docker Desktop…** item appears. |
| Project folder not set up | The folder is missing, or lacks the compose file, wrapper script, or `.env`. The alert names the specific file. |
| Partially running (n/m) | Fewer containers up than services declared in the compose file. |

Compose failures show the first lines of stderr with **Copy Details** for the full text,
since an `NSAlert` cannot scroll.
