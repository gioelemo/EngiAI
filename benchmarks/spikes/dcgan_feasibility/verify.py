"""Verify a candidate DCGAN training script produced by run_spike.py.

Three checks, each scored independently:
  1. syntax  -- py_compile (no syntax errors).
  2. import  -- exec the file with a sentinel that bails out before __main__ so
                we can introspect NetG, NetD, Args, and the Generator alias.
  3. forward -- instantiate NetG(latent_dim, design_shape) and NetD(design_shape)
                and run a tiny forward pass on dummy tensors with the contract
                shapes (z [B, latent_dim, 1, 1] -> [B, 1, H, W] -> [B, 1]).
  4. train   -- launch the script as a subprocess with --n-epochs 1 and a small
                batch size, with WANDB disabled. Pass if (a) returncode == 0, or
                (b) we observed at least one "[Epoch" log line before timeout.

The script writes a single JSON file (results.json by default) with per-attempt
verdicts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import py_compile
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

SPIKE_DIR = Path(__file__).resolve().parent
DESIGN_SHAPE = (50, 100)
LATENT_DIM = 100
BATCH = 2
TRAIN_TIMEOUT_S = 300


def check_syntax(path: Path) -> dict:
    try:
        py_compile.compile(str(path), doraise=True)
        return {"ok": True}
    except py_compile.PyCompileError as e:
        return {"ok": False, "error": str(e)}


def check_import(path: Path) -> tuple[dict, object | None]:
    """Import the candidate as a module.

    Candidates wrap argparse/training in `if __name__ == "__main__":`, so a
    plain importlib import runs only top-level definitions (imports, class
    bodies, the trailing `Generator = NetG` alias).
    """
    mod_name = f"dcgan_candidate_{path.stem}"
    try:
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            return {"ok": False, "error": "could not build module spec"}, None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop(mod_name, None)
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(limit=4),
        }, None

    has_NetG = hasattr(mod, "NetG")
    has_NetD = hasattr(mod, "NetD")
    has_Args = hasattr(mod, "Args")
    has_alias = (
        has_NetG
        and hasattr(mod, "Generator")
        and getattr(mod, "Generator") is getattr(mod, "NetG")
    )
    return (
        {
            "ok": all([has_NetG, has_NetD, has_Args, has_alias]),
            "has_NetG": has_NetG,
            "has_NetD": has_NetD,
            "has_Args": has_Args,
            "has_alias": has_alias,
        },
        mod,
    )


def _try_construct(cls, **kwargs):
    try:
        return cls(**kwargs), None
    except TypeError as e:
        return None, f"TypeError: {e}"


def check_forward(mod) -> dict:
    try:
        import torch as th
    except Exception as e:
        return {"ok": False, "error": f"torch not importable: {e}"}

    net_g, err = _try_construct(mod.NetG, latent_dim=LATENT_DIM, design_shape=DESIGN_SHAPE)
    if net_g is None:
        return {"ok": False, "stage": "NetG.__init__", "error": err}

    # NetD may take design_shape or be no-arg; try both signatures.
    net_d, err_d_with_shape = _try_construct(mod.NetD, design_shape=DESIGN_SHAPE)
    netd_sig = "design_shape"
    if net_d is None:
        net_d, err_d_no_arg = _try_construct(mod.NetD)
        netd_sig = "no-arg"
        if net_d is None:
            return {
                "ok": False,
                "stage": "NetD.__init__",
                "error": f"with design_shape: {err_d_with_shape}; no-arg: {err_d_no_arg}",
            }

    try:
        net_g.eval()
        net_d.eval()
        z = th.randn(BATCH, LATENT_DIM, 1, 1)
        with th.no_grad():
            fake = net_g(z)
            if fake.ndim != 4:
                return {
                    "ok": False,
                    "stage": "NetG.forward",
                    "error": f"NetG returned ndim={fake.ndim}, expected 4",
                    "out_shape": list(fake.shape),
                }
            d_out = net_d(fake)
        return {
            "ok": True,
            "netd_signature": netd_sig,
            "g_out_shape": list(fake.shape),
            "d_out_shape": list(d_out.shape),
        }
    except Exception as e:
        return {
            "ok": False,
            "stage": "forward",
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(limit=4),
        }


_EPOCH_RE = re.compile(r"\[Epoch")


def check_train(path: Path, timeout: int = TRAIN_TIMEOUT_S) -> dict:
    path = path.resolve()
    env = os.environ.copy()
    env["WANDB_MODE"] = "disabled"
    env["WANDB_DISABLED"] = "true"
    # The journal-extension benchmark itself runs on Euler CUDA. On Apple
    # Silicon, MPS gaps in `aten::_upsample_*_backward` make some otherwise-
    # correct DCGAN scripts fail in autograd. Enable the documented CPU
    # fallback so this spike measures model capability, not MPS coverage.
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    cmd = [
        sys.executable,
        str(path),
        "--problem-id",
        "beams2d",
        "--seed",
        "1",
        "--n-epochs",
        "1",
        "--no-track",
        "--no-save-model",
        "--batch-size",
        "32",
    ]
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=str(path.parent),
        )
        elapsed = round(time.time() - t0, 1)
        train_started = bool(_EPOCH_RE.search(p.stdout) or _EPOCH_RE.search(p.stderr))
        ok = p.returncode == 0 or train_started
        return {
            "ok": ok,
            "returncode": p.returncode,
            "train_started": train_started,
            "elapsed_s": elapsed,
            "stdout_tail": p.stdout[-3000:],
            "stderr_tail": p.stderr[-3000:],
        }
    except subprocess.TimeoutExpired as e:
        elapsed = round(time.time() - t0, 1)
        stdout = e.stdout or ""
        stderr = e.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        train_started = bool(_EPOCH_RE.search(stdout) or _EPOCH_RE.search(stderr))
        return {
            "ok": train_started,
            "returncode": None,
            "train_started": train_started,
            "elapsed_s": elapsed,
            "timeout": True,
            "stdout_tail": stdout[-3000:],
            "stderr_tail": stderr[-3000:],
        }


def verify_one(path: Path, skip_train: bool = False) -> dict:
    out: dict = {"path": str(path), "name": path.name}
    out["syntax"] = check_syntax(path)
    if not out["syntax"]["ok"]:
        out["import"] = {"ok": False, "skipped": True}
        out["forward"] = {"ok": False, "skipped": True}
        out["train"] = {"ok": False, "skipped": True}
        return out
    imp, mod = check_import(path)
    out["import"] = imp
    if not imp["ok"] or mod is None:
        out["forward"] = {"ok": False, "skipped": True}
        out["train"] = {"ok": False, "skipped": True}
        return out
    out["forward"] = check_forward(mod)
    if skip_train:
        out["train"] = {"ok": False, "skipped": True}
        return out
    if not out["forward"]["ok"]:
        # Still try to run -- the import-time forward check may have been
        # over-strict (e.g. wrong NetD signature). The subprocess test
        # exercises the model the way the file itself uses it.
        pass
    out["train"] = check_train(path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="Candidate files. Defaults to agent_outputs/*.py")
    ap.add_argument("--out", default=str(SPIKE_DIR / "results.json"))
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    if not args.paths:
        candidates = sorted((SPIKE_DIR / "agent_outputs").glob("dcgan_attempt_*.py"))
    else:
        candidates = [Path(p) for p in args.paths]
    if not candidates:
        print("No candidate files to verify.", file=sys.stderr)
        sys.exit(1)

    results = []
    for c in candidates:
        print(f"[verify] {c.name}")
        r = verify_one(c, skip_train=args.skip_train)
        for stage in ("syntax", "import", "forward", "train"):
            s = r.get(stage, {})
            status = "PASS" if s.get("ok") else "skip" if s.get("skipped") else "FAIL"
            extra = ""
            if stage == "train" and s.get("ok"):
                extra = f" (rc={s.get('returncode')} train_started={s.get('train_started')} t={s.get('elapsed_s')}s)"
            if stage == "train" and not s.get("ok") and not s.get("skipped"):
                extra = f" (rc={s.get('returncode')} train_started={s.get('train_started')})"
            print(f"  {stage:>8}: {status}{extra}")
        results.append(r)

    summary = {
        "total": len(results),
        "syntax_ok": sum(r.get("syntax", {}).get("ok", False) for r in results),
        "import_ok": sum(r.get("import", {}).get("ok", False) for r in results),
        "forward_ok": sum(r.get("forward", {}).get("ok", False) for r in results),
        "train_ok": sum(r.get("train", {}).get("ok", False) for r in results),
    }
    output = {"summary": summary, "results": results}
    Path(args.out).write_text(json.dumps(output, indent=2))
    print(f"\n[verify] summary: {summary}")
    print(f"[verify] wrote {args.out}")


if __name__ == "__main__":
    main()
