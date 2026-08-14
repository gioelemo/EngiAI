# EngiAI — Minimal Demo (Windows / macOS / Linux)

A stripped-down build of the EngiAI chatbot for live demos. Runs **two containers** (Streamlit UI + Postgres), no RAG, no 3D-printer integration, and no bundled HPC services. The chatbot can still submit jobs to an external HPC cluster (e.g. Euler) if SSH credentials are provided at runtime via the Settings page — see the optional Euler / WandB section under step 4.

There are **two variants**, selected by `COMPOSE_PROFILES` in `.env` — the launch command is the same for both:

- **`cpu`** — default, works across Windows/WSL2, macOS, and Linux
- **`gpu`** — NVIDIA only, for local model inference from downloaded WandB models (GAN / diffusion)

## Prerequisites

**Windows**

- Windows 10 (build 19041+) or Windows 11
- [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) enabled
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) with the WSL2 backend enabled (Settings → General → *Use the WSL 2 based engine*)
- Git (inside WSL: `sudo apt install git`)

**macOS / Linux**

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (macOS) or Docker Engine + Docker Compose plugin (Linux)
- Git

## 1. Install WSL (one time — Windows only)

> **macOS / Linux users:** skip this step and go straight to [step 2](#2-clone-the-repo).

From PowerShell **as Administrator**:

```powershell
wsl --install
```

Reboot, then open the new Ubuntu terminal and finish the first-run setup.

## 2. Clone the repo

```bash
cd ~
git clone git@github.com:gioelemo/EngiAI.git
cd EngiAI
```

> **Windows / WSL only:** clone into the WSL filesystem (e.g. `~`), **not** under `/mnt/c/...`. Docker builds are dramatically slower across the Windows/WSL mount boundary and line endings can cause build issues.

## 3. Configure environment

```bash
cp .env.demo.example .env
nano .env    # fill in GOOGLE_API_KEY or OPENAI_API_KEY; TAVILY_API_KEY is optional
```

At minimum set the API key for the LLM provider you want to use, and leave `POSTGRES_PASSWORD` as-is or pick your own.

- **Google (default)** — set `GOOGLE_API_KEY`. `LLM_MODEL` is already pointed at `google_genai:...` in the example file, no further change needed.
- **OpenAI** — set `OPENAI_API_KEY`, then also switch `LLM_MODEL` to an OpenAI model: comment out the `google_genai:` line and uncomment the `openai:` line in `.env`.

**Optional** — to train models on the Euler cluster and track runs on WandB, also set the following in `.env` (create a WandB entity first if you don't have one):

- `WANDB_API_KEY`
- `HF_TOKEN`
- `USE_WANDB=True` — required (exact casing) to download trained models back from WandB; without it the chatbot will reply *"WandB is not enabled. Set USE_WANDB=True in your environment variables."*

## 4. Launch

Both variants use the **same command**. `COMPOSE_PROFILES` in `.env` decides which one starts:

```bash
docker compose -f docker-compose.demo.yml up -d --build
```

Then open <http://localhost:8501> in your browser.

### CPU (default)

`.env.demo.example` ships `COMPOSE_PROFILES=cpu`, so a fresh copy needs no change. First build takes 10-15 min (Python deps); subsequent starts are instant.

### Optional — NVIDIA GPU demo

Needs an NVIDIA GPU plus a working container runtime for it: on Windows, Docker Desktop GPU support enabled for WSL2; on Linux, `nvidia-container-toolkit`.

Set the profile in `.env`:

```bash
COMPOSE_PROFILES=gpu
```

**If the other variant is already running, stop it first.** The two variants are separate services that deliberately share one container name, so Compose cannot swap them in place — it tries to create the GPU container while the CPU one still holds the name and fails with `Conflict. The container name "/engiai-demo-chatbot" is already in use`.

Tearing it down needs **both** profiles named, which is the unintuitive part:

```bash
COMPOSE_PROFILES=cpu,gpu docker compose -f docker-compose.demo.yml down
docker compose -f docker-compose.demo.yml up -d --build
```

`down` only acts on services in the *active* profile set, so with `COMPOSE_PROFILES=gpu` it walks straight past the running CPU container and leaves it holding the name. Neither `--remove-orphans` nor leaving `COMPOSE_PROFILES` unset helps — both were tested. Naming both profiles is what works; `docker rm -f engiai-demo-chatbot` is the blunt equivalent.

Your conversation history survives either way — only `down -v` wipes it.

That swaps the chatbot to a CUDA-enabled PyTorch build and requests one NVIDIA GPU. Budget ~15 minutes for the first GPU build — it downloads 3-4 GB of CUDA wheels.

> **`COMPOSE_PROFILES` must be set to exactly one of the two.** Leave it empty and *neither* chatbot starts: postgres comes up alone and the UI is simply missing, with nothing in the logs saying why. Setting both (`cpu,gpu`) is a startup error, for the same shared-name reason as above.

Before trusting a GPU run, confirm the CUDA image is the one actually running:

```bash
docker exec engiai-demo-chatbot python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`2.8.0+cu128 True` is correct. A bare `2.8.0` means the CPU image is running; `+cu128 False` means the image is right but the GPU is not reaching the container.

For local generative-model inference (for example, sampling from downloaded WandB GAN / diffusion models), EngiAI auto-detects the best available device in this order:

1. `cuda`
2. `mps`
3. `cpu`

So in the GPU demo variant, your PI does **not** need to manually choose a device inside the app for local inference.

### Optional — Euler / WandB setup

If you want to train models on the Euler cluster and track runs on WandB, configure the following in the **Settings** page of the UI:

- **HPC Connection** — select *Password Authentication* and fill in the hostname, username, and password. Click **Test Connection**; once it succeeds, click **Save Credentials**.
- **Email for Job Notifications**, **WandB Entity**, and **WandB Project** — set these too. You can leave the other paths at their defaults if you're using the `mavt-ide-euler` user.

You can now ask the chatbot to generate a SLURM script, submit it to the cluster, and get back an example design produced by the freshly trained model.


## 5. Stop / reset

```bash
# Stop containers (keeps conversation history)
docker compose -f docker-compose.demo.yml down

# Stop AND wipe the demo database
docker compose -f docker-compose.demo.yml down -v
```

## What's different from the full stack?

| Feature | Full stack | Demo |
| --- | --- | --- |
| Streamlit chatbot | yes | **yes** |
| Postgres | yes | **yes** (separate volume) |
| MMORE RAG service | yes | no (`SKIP_MMORE=true`) |
| Prusa MCP server | yes | no (`SKIP_MCP=true`) |
| ArXiv agent | yes | no (`SKIP_ARXIV=true`) |
| SSH / HPC mounts | yes | no |
| Papers directory | yes | no |
| Image tags | `engiai-chatbot` | `engiai-demo-chatbot` |
| Volume | `engiai_postgres_data` | `engiai_demo_data` |

The demo compose project is named `engiai-demo`, so it can run **side-by-side** with the full stack (the only collision is host port `8501` — stop one before starting the other, or edit the port mapping).

## Troubleshooting

- **`docker: command not found`** — Docker Desktop not running (Windows/macOS), or (Windows only) WSL integration not enabled for your distro (Docker Desktop → Settings → Resources → WSL Integration). On Linux, ensure `docker` and the Compose plugin are installed and your user is in the `docker` group.
- **Build is extremely slow** *(Windows/WSL)* — you likely cloned under `/mnt/c/...`. Move the repo into the WSL home (`~`).
- **`port is already allocated`** — another service is using 8501. Either stop it, or change `"8501:8501"` in `docker-compose.demo.yml` to e.g. `"8502:8501"`.
- **Chatbot container restarts in a loop** — check logs with `docker logs engiai-demo-chatbot`. Most common cause: missing or malformed `GOOGLE_API_KEY` in `.env`.
- **Line-ending errors on shell scripts** *(Windows only)* — ensure `git config --global core.autocrlf input` inside WSL before cloning.
- **Nothing but postgres starts, no UI on 8501** — `COMPOSE_PROFILES` is unset in `.env`. Both chatbot variants sit behind a profile, so an empty value starts neither. Set it to `cpu` or `gpu`.
- **`Conflict. The container name "/engiai-demo-chatbot" is already in use`** — almost always a leftover container from the *other* profile: the variants share a container name, so Compose cannot swap them in place. Tear it down naming **both** profiles, then bring it back up:
  `COMPOSE_PROFILES=cpu,gpu docker compose -f docker-compose.demo.yml down`
  A `down` with only the new profile active does nothing here — `down` acts only on services in the active profile set — and `--remove-orphans` does not help either. (Less commonly, `COMPOSE_PROFILES` has both values set permanently in `.env`, in which case pick one.)
- **GPU demo still uses CPU** — check which image is actually running first:
  `docker exec engiai-demo-chatbot python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
  A bare `2.8.0` means the CPU image is running: set `COMPOSE_PROFILES=gpu` in `.env` and re-run with `--build`. `2.8.0+cu128` with `False` means the image is right but the GPU is not reaching the container — confirm Docker Desktop GPU support is enabled for WSL2 and the Windows host has working NVIDIA drivers, then verify passthrough independently with
  `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi`
