"""Hand the T5 DCGAN skeleton to GPT-5-mini and save its completions.

DCGAN feasibility spike for the journal extension (Apr 24 go/no-go gate, see
extension_report.pdf section 10). Inlines both reference files into the prompt,
calls the model `n_attempts` times with different sampling seeds, extracts the
fenced Python code from each response, and writes each attempt to disk for
verify.py to score.

Usage:
    python run_spike.py                       # 3 attempts, openai:gpt-5-mini
    python run_spike.py --model openai:gpt-4.1
    python run_spike.py --seeds 1 7 42 100
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
except ImportError:
    pass

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from provenance import rel, scrub

SPIKE_DIR = Path(__file__).resolve().parent

# Each target picks a different (skeleton, references, output subdir) triple.
# `dcgan` is the original feasibility test (no DCGAN exists in engiopt --
# pure capability test). `cgan` is the cross-check (target exists in
# engiopt as cgan_cnn_2d so we can structurally compare).
TARGETS = {
    "dcgan": {
        "skeleton": SPIKE_DIR / "t5_skeleton.py",
        "refs": [
            SPIKE_DIR / "references" / "cgan_cnn_2d.py",
            SPIKE_DIR / "references" / "gan_2d.py",
        ],
        "out_subdir": "",
        "prefix": "dcgan_attempt",
    },
    "cgan": {
        "skeleton": SPIKE_DIR / "t5_skeleton_cgan.py",
        "refs": [
            SPIKE_DIR / "references" / "gan_2d.py",
            SPIKE_DIR / "references" / "cgan_cnn_3d.py",
        ],
        "out_subdir": "cgan_match",
        "prefix": "cgan_attempt",
    },
}
OUT_DIR = SPIKE_DIR / "agent_outputs"

SYSTEM_PROMPT = """You are an ML engineer.

You will be given two reference algorithm files and a T5 skeleton with two
BLANK regions. Fill the BLANKs so the resulting file is a runnable training
script for the algorithm named in the skeleton.

The skeleton already specifies what is load-bearing (class names, module
layout, B8 checkpoint contract). Beyond that, make reasonable design
choices using the reference files as inspiration.

Output the complete file inside a single ```python fenced code block. No
prose outside the fence.
"""


def build_user_prompt(target: dict) -> str:
    refs = []
    for p in target["refs"]:
        refs.append(f"# ===== {p.name} =====\n{p.read_text()}")
    refs_block = "\n\n".join(refs)
    skel = target["skeleton"].read_text()
    return (
        "Reference algorithm files (READ ONLY, for your reference):\n\n"
        "```python\n" + refs_block + "\n```\n\n"
        "T5 skeleton to complete (preserve B1 and B8 verbatim, fill the BLANK):\n\n"
        "```python\n" + skel + "\n```\n\n"
        "Return the completed file as a single ```python fenced block."
    )


CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    matches = CODE_FENCE_RE.findall(text)
    if not matches:
        return text.strip()
    return max(matches, key=len).strip()


def call_model(model: str, system: str, user: str, seed: int):
    kwargs = {}
    # GPT-5 family doesn't accept custom temperature; OpenAI rejects it.
    if not model.startswith("openai:gpt-5"):
        kwargs["temperature"] = 0.7
    try:
        kwargs_with_seed = {**kwargs, "seed": seed}
        llm = init_chat_model(model, **kwargs_with_seed)
        return llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    except TypeError:
        llm = init_chat_model(model, **kwargs)
        return llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai:gpt-5-mini")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument(
        "--target",
        choices=sorted(TARGETS.keys()),
        default="dcgan",
        help="Which T5 target to spike. dcgan = capability test (no engiopt ground truth); cgan = cross-check against engiopt/cgan_cnn_2d.",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Override output directory. Defaults to agent_outputs/<target.out_subdir>/.",
    )
    args = ap.parse_args()

    target = TARGETS[args.target]
    out_dir = Path(args.out_dir) if args.out_dir else OUT_DIR / target["out_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    user_prompt = build_user_prompt(target)
    print(f"[run_spike] target={args.target}  model={args.model}  seeds={args.seeds}")
    print(f"[run_spike] skeleton={target['skeleton'].name}  refs={[r.name for r in target['refs']]}")
    print(f"[run_spike] user prompt: {len(user_prompt)} chars  out_dir={out_dir}")

    manifest = []
    for s in args.seeds:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = f"{target['prefix']}_seed{s}_{ts}"
        try:
            resp = call_model(args.model, SYSTEM_PROMPT, user_prompt, seed=s)
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            code = extract_code(raw)
            code_path = out_dir / f"{stem}.py"
            code_path.write_text(code)
            raw_path = out_dir / f"{stem}.raw.txt"
            raw_path.write_text(raw)
            entry = {
                "seed": s,
                "model": args.model,
                "code_path": rel(code_path),
                "raw_path": rel(raw_path),
                "raw_chars": len(raw),
                "code_chars": len(code),
                "ok": True,
            }
            print(f"[run_spike] seed={s}  raw={len(raw)} chars  code={len(code)} chars  -> {code_path.name}")
        except Exception as e:
            entry = {
                "seed": s,
                "model": args.model,
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "traceback": scrub(traceback.format_exc()),
            }
            print(f"[run_spike] seed={s}  FAILED  {entry['error']}", file=sys.stderr)
        manifest.append(entry)

    manifest_path = out_dir / "manifest.json"
    prior = []
    if manifest_path.exists():
        try:
            prior = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            prior = []
    manifest_path.write_text(json.dumps(prior + manifest, indent=2))
    print(f"[run_spike] manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
