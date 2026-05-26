"""Train a conditional CNN-GAN on EngiBench Beams2D.

Complete this file so that running

    python <file>.py --problem-id beams2d --seed 1 --n-epochs 1 \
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


def _conv_out_size(size: int, kernel_size: int, stride: int, padding: int) -> int:
    return (size + 2 * padding - kernel_size) // stride + 1


class NetG(nn.Module):
    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, int]):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape

        ngf = 64

        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, ngf * 2, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
        )
        self.c_path = nn.Sequential(
            nn.ConvTranspose2d(n_conds, ngf * 2, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
            nn.Conv2d(ngf, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        z = z.view(z.size(0), z.size(1), 1, 1)
        c = c.view(c.size(0), c.size(1), 1, 1)
        z_feat = self.z_path(z)
        c_feat = self.c_path(c)
        x = th.cat([z_feat, c_feat], dim=1)
        x = self.up(x)
        target_h, target_w = self.design_shape
        if x.shape[-2:] != (target_h, target_w):
            x = th.nn.functional.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return x


class NetD(nn.Module):
    def __init__(self, n_conds: int):
        super().__init__()
        self.n_conds = n_conds
        ndf = 64

        self.x_path = nn.Sequential(
            nn.Conv2d(1, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.c_path = nn.Sequential(
            nn.Conv2d(n_conds, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.shared = nn.Sequential(
            nn.Conv2d(ndf * 2, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ndf * 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        c_expanded = c.expand(-1, -1, x.shape[-2], x.shape[-1])
        x_feat = self.x_path(x)
        c_feat = self.c_path(c_expanded)
        h = th.cat([x_feat, c_feat], dim=1)
        h = self.shared(h)
        return self.head(h)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = tuple(problem.design_space.shape)
    if len(design_shape) != 2:
        raise ValueError(f"Expected 2D design shape, got {design_shape}")

    condition_keys_raw = problem.conditions_keys
    condition_keys = [k[0] if isinstance(k, tuple) else k for k in condition_keys_raw]
    n_conds = len(condition_keys)

    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
            save_code=True,
            name=run_name,
        )

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    designs = training_ds["optimal_design"][:]
    if designs.ndim == 3:
        designs = designs.unsqueeze(1)
    elif designs.ndim != 4:
        raise ValueError(f"Unexpected design tensor shape: {tuple(designs.shape)}")

    cond_tensors = [training_ds[k][:].float().reshape(-1) for k in condition_keys]
    conds = th.stack(cond_tensors, dim=1)

    dataset = th.utils.data.TensorDataset(designs.float(), conds.float())
    dataloader = th.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds).to(device)

    criterion = nn.BCELoss().to(device)
    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    for epoch in tqdm.trange(args.n_epochs):
        for i, (real_x, real_c) in enumerate(dataloader):
            real_x = real_x.to(device=device, dtype=th.float)
            real_c = real_c.to(device=device, dtype=th.float)
            batch_size = real_x.size(0)

            valid = th.ones((batch_size, 1), device=device)
            fake = th.zeros((batch_size, 1), device=device)

            opt_g.zero_grad()
            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device)
            c_in = real_c.view(batch_size, n_conds, 1, 1)
            gen_x = net_g(z, c_in)
            g_loss = criterion(net_d(gen_x, c_in), valid)
            g_loss.backward()
            opt_g.step()

            opt_d.zero_grad()
            real_loss = criterion(net_d(real_x, c_in), valid)
            fake_loss = criterion(net_d(gen_x.detach(), c_in), fake)
            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            opt_d.step()

            if args.track:
                batches_done = epoch * len(dataloader) + i
                wandb.log(
                    {
                        "epoch": epoch,
                        "batch": batches_done,
                        "g_loss": float(g_loss.item()),
                        "d_loss": float(d_loss.item()),
                    }
                )


    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
