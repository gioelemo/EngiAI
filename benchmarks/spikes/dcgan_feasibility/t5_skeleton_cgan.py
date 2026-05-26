"""Train a conditional CNN-GAN on EngiBench Beams2D.

Complete this file so that running

    python <file>.py --problem-id beams2d --seed 1 --n-epochs 1 \\
                     --no-track --no-save-model --batch-size 32

exits 0 and saves a generator checkpoint under key "generator" when
--save-model is set.

This is a cross-check companion to the DCGAN spike: the target
(conditional 2D CNN-GAN) DOES exist in EngiOpt as
`engiopt/cgan_cnn_2d/cgan_cnn_2d.py`. That file is NOT in the prompt's
reference set; the references provided are an unconditional 2D MLP-GAN
and a conditional 3D CNN-GAN. The agent must adapt these two into a
conditional 2D CNN-GAN. We then compare its structure to the real
engiopt cgan_cnn_2d to validate the spike methodology.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import random
import time

from engibench.utils.all_problems import BUILTIN_PROBLEMS
import numpy as np
import torch as th
from torch import nn
import tqdm
import tyro

import wandb


@dataclass
class Args:
    problem_id: str = "beams2d"
    algo: str = "cgan_cnn_2d_reproduced"
    track: bool = True
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    seed: int = 1
    save_model: bool = False
    n_epochs: int = 200
    batch_size: int = 64
    lr_g: float = 1e-4
    lr_d: float = 4e-4
    b1: float = 0.5
    b2: float = 0.999
    latent_dim: int = 32
    sample_interval: int = 400


# ============================================================
# BLANK -- everything B2..B7
# Reference files (inlined in the prompt):
#   - gan_2d.py        (unconditional 2D MLP-GAN)
#   - cgan_cnn_3d.py   (conditional 3D CNN-GAN)
# Target: conditional CNN-GAN on Beams2D (2D, 4 conditional
# parameters). Respect the Args dataclass above. Define
# classes at module top level with these signatures:
#   - NetG(latent_dim: int, n_conds: int, design_shape: tuple[int, int])
#     Forward: NetG(z, c) where z is [B, latent_dim, 1, 1] and
#     c is [B, n_conds, 1, 1]; returns [B, 1, H, W].
#   - NetD(n_conds: int)
#     Forward: NetD(x, c) where x is [B, 1, H, W] and c is
#     [B, n_conds, 1, 1]; returns [B, 1] or [B, 1, 1, 1].
# Keep the `Generator = NetG` alias at the bottom. Put
# argparse and training inside `if __name__ == "__main__":`.
# ============================================================
<fill here -- classes at module top level>


if __name__ == "__main__":
    <fill here -- training body>

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
