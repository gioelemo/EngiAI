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

SPIKE_DIR = Path(__file__).resolve().parent
SKEL_PATH = SPIKE_DIR / "t5_skeleton.py"
REF_PATHS = [
    SPIKE_DIR / "references" / "cgan_cnn_2d.py",
    SPIKE_DIR / "references" / "gan_2d.py",
]
OUT_DIR = SPIKE_DIR / "agent_outputs"

SYSTEM_PROMPT = """You are a senior PyTorch / GAN engineer.

You will be given:
  (1) Two reference algorithm files from the EngiOpt library.
  (2) A T5-style skeleton for a new training script. The skeleton has two
      BLANK regions:
        BLANK A (module top level): the NetG and NetD class definitions.
        BLANK B (inside `if __name__ == "__main__":`): training body.
      Imports + the `Args` dataclass at the top, the B8 checkpoint block
      inside __main__, and the trailing `Generator = NetG` alias are all
      PRESERVED -- do not edit them, just emit them verbatim.

Your task: produce a complete, runnable Python training script for an
**unconditional DCGAN** on EngiBench Beams2D. The reference files include a
conditional CNN-GAN (cgan_cnn_2d.py) and an unconditional MLP-GAN (gan_2d.py).
You must synthesise: take the CNN architectural blocks from cgan_cnn_2d.py,
drop the condition path entirely, and use the unconditional dataset wiring
pattern from gan_2d.py.

Honour the constructor + checkpoint contract spelled out in the skeleton's
top docstring exactly:
  - Class names: NetG, NetD (with trailing `Generator = NetG` alias).
  - `Args`, `NetG`, `NetD`, and the `Generator = NetG` alias MUST live at
    module top level. The training body MUST live inside
    `if __name__ == "__main__":`. The skeleton already has these placements;
    just fill the two BLANK regions.
  - NetG(latent_dim, design_shape) takes z of shape [B, latent_dim, 1, 1] and
    returns [B, 1, H, W].
  - NetD(design_shape) takes [B, 1, H, W] and returns [B, 1].
  - Loss `crit_adv`, optimizers `opt_g` / `opt_d`, dataloader `loader`,
    sampler `draw_batch`.
  - On every training batch, print exactly one line containing the literal
    substring "[Epoch" so a verifier can detect that training started.
  - The preserved B8 block references `net_g`, `opt_g`, `g_loss`, `net_d`,
    `opt_d`, `d_loss`, `epoch`, `batches_done`, `args` -- these names must
    exist in the __main__ scope when control reaches B8.

Output rules:
  - Reply with the complete Python file, including the preserved B1 imports
    + Args block and the preserved B8 checkpoint block, inside a single
    ```python fenced code block.
  - Do NOT include any prose, commentary, or markdown headings outside the
    fence.
  - The file must run end-to-end with:
        python <file>.py --problem-id beams2d --seed 1 --n-epochs 1 \\
                         --no-track --no-save-model --batch-size 32
"""


def build_user_prompt() -> str:
    refs = []
    for p in REF_PATHS:
        refs.append(f"# ===== {p.name} =====\n{p.read_text()}")
    refs_block = "\n\n".join(refs)
    skel = SKEL_PATH.read_text()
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
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    user_prompt = build_user_prompt()
    print(f"[run_spike] model={args.model}  seeds={args.seeds}")
    print(f"[run_spike] user prompt: {len(user_prompt)} chars")

    manifest = []
    for s in args.seeds:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stem = f"dcgan_attempt_seed{s}_{ts}"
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
                "code_path": str(code_path),
                "raw_path": str(raw_path),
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
                "traceback": traceback.format_exc(),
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
