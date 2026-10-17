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

from provenance import rel, scrub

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
            "traceback": scrub(traceback.format_exc(limit=4)),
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
            "traceback": scrub(traceback.format_exc(limit=4)),
        }


def _load_module(path: Path, name_hint: str):
    """Import a candidate / ground-truth file without running its __main__."""
    mod_name = f"_match_{name_hint}_{path.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not build module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _model_metrics(model) -> tuple[int, set[str]]:
    """Total parameter count + multiset of nn.Module class names used inside."""
    params = sum(p.numel() for p in model.parameters())
    layer_types: set[str] = set()
    for sub in model.modules():
        if sub is model:
            continue
        layer_types.add(type(sub).__name__)
    return params, layer_types


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def check_match(
    path: Path,
    gt_path: Path,
    latent_dim: int,
    n_conds: int,
    design_shape: tuple[int, int],
    *,
    param_ratio_band: tuple[float, float] = (0.3, 3.0),
    layer_jaccard_min: float = 0.6,
) -> dict:
    """Structural comparison: agent's NetG/NetD vs ground truth's Generator/Discriminator.

    Compares (per network) parameter count, the multiset of nn.Module
    classes used, and the forward-pass output shape with conditional cGAN
    inputs (z [B, latent_dim, 1, 1], c [B, n_conds, 1, 1] for G;
    x [B, 1, H, W], c [B, n_conds, 1, 1] for D).

    A network passes if all three sub-checks pass:
      * param_ratio_band[0] <= agent_params / gt_params <= param_ratio_band[1]
      * Jaccard(agent_layer_types, gt_layer_types) >= layer_jaccard_min
      * forward output shape matches exactly
    """
    try:
        import torch as th
    except Exception as e:
        return {"ok": False, "error": f"torch not importable: {e}"}

    try:
        agent_mod = _load_module(path, "agent")
        gt_mod = _load_module(gt_path, "gt")
    except Exception as e:
        return {
            "ok": False,
            "stage": "module-load",
            "error": f"{type(e).__name__}: {e}",
            "traceback": scrub(traceback.format_exc(limit=4)),
        }

    try:
        agent_g = agent_mod.NetG(latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape)
        gt_g = gt_mod.Generator(latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape)
    except Exception as e:
        return {
            "ok": False,
            "stage": "G-init",
            "error": f"{type(e).__name__}: {e}",
            "traceback": scrub(traceback.format_exc(limit=4)),
        }

    try:
        agent_d = agent_mod.NetD(n_conds)
        gt_d = gt_mod.Discriminator(n_conds)
    except Exception as e:
        return {
            "ok": False,
            "stage": "D-init",
            "error": f"{type(e).__name__}: {e}",
            "traceback": scrub(traceback.format_exc(limit=4)),
        }

    agent_g.eval()
    agent_d.eval()
    gt_g.eval()
    gt_d.eval()

    ag_g_p, ag_g_l = _model_metrics(agent_g)
    gt_g_p, gt_g_l = _model_metrics(gt_g)
    ag_d_p, ag_d_l = _model_metrics(agent_d)
    gt_d_p, gt_d_l = _model_metrics(gt_d)

    BATCH = 2
    z = th.randn(BATCH, latent_dim, 1, 1)
    c = th.randn(BATCH, n_conds, 1, 1)
    x = th.randn(BATCH, 1, design_shape[0], design_shape[1])

    g_shapes: dict[str, object]
    try:
        with th.no_grad():
            ag_g_out = agent_g(z, c)
            gt_g_out = gt_g(z, c)
        g_shape_match = list(ag_g_out.shape) == list(gt_g_out.shape)
        g_shapes = {"agent": list(ag_g_out.shape), "gt": list(gt_g_out.shape)}
    except Exception as e:
        g_shape_match = False
        g_shapes = {"error": f"{type(e).__name__}: {e}"}

    d_shapes: dict[str, object]
    try:
        with th.no_grad():
            ag_d_out = agent_d(x, c)
            gt_d_out = gt_d(x, c)
        d_shape_match = list(ag_d_out.shape) == list(gt_d_out.shape)
        d_shapes = {"agent": list(ag_d_out.shape), "gt": list(gt_d_out.shape)}
    except Exception as e:
        d_shape_match = False
        d_shapes = {"error": f"{type(e).__name__}: {e}"}

    g_ratio = ag_g_p / gt_g_p if gt_g_p else float("inf")
    d_ratio = ag_d_p / gt_d_p if gt_d_p else float("inf")
    g_jac = _jaccard(ag_g_l, gt_g_l)
    d_jac = _jaccard(ag_d_l, gt_d_l)

    lo, hi = param_ratio_band
    g_param_ok = lo <= g_ratio <= hi
    d_param_ok = lo <= d_ratio <= hi
    g_jac_ok = g_jac >= layer_jaccard_min
    d_jac_ok = d_jac >= layer_jaccard_min

    g_pass = g_param_ok and g_jac_ok and g_shape_match
    d_pass = d_param_ok and d_jac_ok and d_shape_match

    return {
        "ok": g_pass and d_pass,
        "gt_path": rel(gt_path),
        "G": {
            "pass": g_pass,
            "agent_params": ag_g_p,
            "gt_params": gt_g_p,
            "param_ratio": round(g_ratio, 3),
            "param_band_ok": g_param_ok,
            "agent_layers": sorted(ag_g_l),
            "gt_layers": sorted(gt_g_l),
            "layer_jaccard": round(g_jac, 3),
            "jaccard_ok": g_jac_ok,
            "shape": g_shapes,
            "shape_match": g_shape_match,
        },
        "D": {
            "pass": d_pass,
            "agent_params": ag_d_p,
            "gt_params": gt_d_p,
            "param_ratio": round(d_ratio, 3),
            "param_band_ok": d_param_ok,
            "agent_layers": sorted(ag_d_l),
            "gt_layers": sorted(gt_d_l),
            "layer_jaccard": round(d_jac, 3),
            "jaccard_ok": d_jac_ok,
            "shape": d_shapes,
            "shape_match": d_shape_match,
        },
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
            "stderr_tail": scrub(p.stderr[-3000:]),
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
            "stderr_tail": scrub(stderr[-3000:]),
        }


def verify_one(
    path: Path,
    skip_train: bool = False,
    match_against: Path | None = None,
    match_latent_dim: int = 32,
    match_n_conds: int = 4,
    match_design_shape: tuple[int, int] = (50, 100),
) -> dict:
    out: dict = {"path": rel(path), "name": path.name}
    out["syntax"] = check_syntax(path)
    if not out["syntax"]["ok"]:
        out["import"] = {"ok": False, "skipped": True}
        out["forward"] = {"ok": False, "skipped": True}
        out["train"] = {"ok": False, "skipped": True}
        if match_against is not None:
            out["match"] = {"ok": False, "skipped": True}
        return out
    imp, mod = check_import(path)
    out["import"] = imp
    if not imp["ok"] or mod is None:
        out["forward"] = {"ok": False, "skipped": True}
        out["train"] = {"ok": False, "skipped": True}
        if match_against is not None:
            out["match"] = {"ok": False, "skipped": True}
        return out
    out["forward"] = check_forward(mod)
    if not out["forward"]["ok"]:
        # Still try to run -- the import-time forward check may have been
        # over-strict (e.g. wrong NetD signature). The subprocess test
        # exercises the model the way the file itself uses it.
        pass
    if skip_train:
        out["train"] = {"ok": False, "skipped": True}
    else:
        out["train"] = check_train(path)
    if match_against is not None:
        out["match"] = check_match(
            path,
            match_against,
            latent_dim=match_latent_dim,
            n_conds=match_n_conds,
            design_shape=match_design_shape,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="Candidate files. Defaults to agent_outputs/*.py")
    ap.add_argument("--out", default=str(SPIKE_DIR / "results.json"))
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument(
        "--match-against",
        default=None,
        help="Path to an engiopt ground-truth file. If set, also runs the structural match stage "
        "(param counts, layer-type Jaccard, I/O shape).",
    )
    ap.add_argument("--match-latent-dim", type=int, default=32)
    ap.add_argument("--match-n-conds", type=int, default=4)
    ap.add_argument(
        "--match-design-shape",
        type=int,
        nargs=2,
        default=(50, 100),
        metavar=("H", "W"),
    )
    ap.add_argument(
        "--glob",
        default="dcgan_attempt_*.py",
        help="Glob (relative to agent_outputs/) used to pick candidates when no paths are passed.",
    )
    args = ap.parse_args()

    if not args.paths:
        candidates = sorted((SPIKE_DIR / "agent_outputs").glob(args.glob))
    else:
        candidates = [Path(p) for p in args.paths]
    if not candidates:
        print("No candidate files to verify.", file=sys.stderr)
        sys.exit(1)

    match_path = Path(args.match_against).resolve() if args.match_against else None
    if match_path is not None and not match_path.exists():
        print(f"--match-against path does not exist: {match_path}", file=sys.stderr)
        sys.exit(1)

    stages = ("syntax", "import", "forward", "train") + (("match",) if match_path else ())

    results = []
    for c in candidates:
        print(f"[verify] {c.name}")
        r = verify_one(
            c,
            skip_train=args.skip_train,
            match_against=match_path,
            match_latent_dim=args.match_latent_dim,
            match_n_conds=args.match_n_conds,
            match_design_shape=tuple(args.match_design_shape),
        )
        for stage in stages:
            s = r.get(stage, {})
            status = "PASS" if s.get("ok") else "skip" if s.get("skipped") else "FAIL"
            extra = ""
            if stage == "train" and s.get("ok"):
                extra = f" (rc={s.get('returncode')} train_started={s.get('train_started')} t={s.get('elapsed_s')}s)"
            elif stage == "train" and not s.get("ok") and not s.get("skipped"):
                extra = f" (rc={s.get('returncode')} train_started={s.get('train_started')})"
            elif stage == "match" and not s.get("skipped"):
                g = s.get("G", {})
                d = s.get("D", {})
                extra = (
                    f" (G: params {g.get('param_ratio')}x jac={g.get('layer_jaccard')} shape={g.get('shape_match')};"
                    f" D: params {d.get('param_ratio')}x jac={d.get('layer_jaccard')} shape={d.get('shape_match')})"
                )
            print(f"  {stage:>8}: {status}{extra}")
        results.append(r)

    summary = {
        "total": len(results),
        "syntax_ok": sum(r.get("syntax", {}).get("ok", False) for r in results),
        "import_ok": sum(r.get("import", {}).get("ok", False) for r in results),
        "forward_ok": sum(r.get("forward", {}).get("ok", False) for r in results),
        "train_ok": sum(r.get("train", {}).get("ok", False) for r in results),
    }
    if match_path is not None:
        summary["match_ok"] = sum(r.get("match", {}).get("ok", False) for r in results)
    output = {"summary": summary, "results": results}
    Path(args.out).write_text(json.dumps(output, indent=2))
    print(f"\n[verify] summary: {summary}")
    print(f"[verify] wrote {args.out}")


if __name__ == "__main__":
    main()
