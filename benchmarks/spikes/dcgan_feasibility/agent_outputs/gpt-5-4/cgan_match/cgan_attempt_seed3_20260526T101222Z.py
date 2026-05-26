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
from torch.nn import functional as F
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


def _pick_device() -> th.device:
    if th.backends.mps.is_available():
        return th.device("mps")
    if th.cuda.is_available():
        return th.device("cuda")
    return th.device("cpu")


def _get_condition_names(problem) -> list[str]:
    keys = problem.conditions_keys
    if len(keys) == 0:
        return []
    if isinstance(keys[0], tuple):
        return [k[0] for k in keys]
    return list(keys)


def _resize_to_square(x: th.Tensor, target_hw: int = 64) -> th.Tensor:
    if x.ndim == 3:
        x = x.unsqueeze(1)
    return F.interpolate(x.float(), size=(target_hw, target_hw), mode="bilinear", align_corners=False)


def _match_design_shape(x: th.Tensor, design_shape: tuple[int, int]) -> th.Tensor:
    return F.interpolate(x, size=design_shape, mode="bilinear", align_corners=False)


class NetG(nn.Module):
    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, int]):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape

        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.c_path = nn.Sequential(
            nn.ConvTranspose2d(n_conds, 256, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),  # 4 -> 8
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),  # 8 -> 16
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),  # 16 -> 32
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),  # 32 -> 64
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        z_feat = self.z_path(z)
        c_feat = self.c_path(c)
        x = th.cat([z_feat, c_feat], dim=1)
        x = self.up(x)
        x = _match_design_shape(x, self.design_shape)
        return x


class NetD(nn.Module):
    def __init__(self, n_conds: int):
        super().__init__()
        self.n_conds = n_conds

        self.x_path = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1, bias=False),  # 64 -> 32
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.c_path = nn.Sequential(
            nn.Conv2d(n_conds, 32, kernel_size=4, stride=2, padding=1, bias=False),  # 64 -> 32
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),  # 32 -> 16
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),  # 16 -> 8
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),  # 8 -> 4
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0, bias=False),  # 4 -> 1
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        if x.shape[-2:] != (64, 64):
            x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
        c_expanded = c.expand(-1, -1, x.shape[-2], x.shape[-1])
        x_feat = self.x_path(x)
        c_feat = self.c_path(c_expanded)
        h = th.cat([x_feat, c_feat], dim=1)
        out = self.down(h)
        return out.view(out.size(0), -1)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = tuple(problem.design_space.shape)
    if len(design_shape) != 2:
        raise ValueError(f"Expected 2D design shape, got {design_shape}")

    condition_names = _get_condition_names(problem)
    n_conds = len(condition_names)
    if n_conds == 0:
        raise ValueError("Conditional GAN requires at least one condition.")
    if n_conds != 4 and args.problem_id == "beams2d":
        print(f"Warning: expected 4 conditions for beams2d, got {n_conds}")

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

    device = _pick_device()
    os.makedirs("images", exist_ok=True)

    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds).to(device)
    criterion = nn.BCELoss().to(device)

    ds = problem.dataset.with_format("torch", device=device)["train"]
    designs = ds["optimal_design"][:].float()

    cond_tensors = []
    for key in problem.conditions_keys:
        tensor = ds[key][:].float()
        if tensor.ndim > 1:
            tensor = tensor.view(tensor.shape[0], -1).squeeze(-1)
        cond_tensors.append(tensor)

    train_ds = th.utils.data.TensorDataset(designs, *cond_tensors)
    dataloader = th.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_samples: int) -> tuple[th.Tensor, th.Tensor]:
        all_conds = th.stack(cond_tensors, dim=1)
        z = th.randn(n_samples, args.latent_dim, 1, 1, device=device)
        linspaces = [
            th.linspace(all_conds[:, i].min(), all_conds[:, i].max(), n_samples, device=device)
            for i in range(all_conds.shape[1])
        ]
        c_vals = th.stack(linspaces, dim=1)
        c = c_vals.view(n_samples, n_conds, 1, 1)
        fake = net_g(z, c)
        return c_vals, fake

    for epoch in tqdm.trange(args.n_epochs):
        for i, batch in enumerate(dataloader):
            real = batch[0].float()
            real = real.unsqueeze(1) if real.ndim == 3 else real
            real = _resize_to_square(real, 64)
            real = _match_design_shape(real, design_shape)
            real = real.to(device)

            cond_vals = th.stack([b.float() for b in batch[1:]], dim=1).to(device)
            cond = cond_vals.view(cond_vals.shape[0], n_conds, 1, 1)

            bsz = real.size(0)
            valid = th.ones((bsz, 1), device=device)
            fake_lbl = th.zeros((bsz, 1), device=device)

            # Train Generator
            opt_g.zero_grad()
            z = th.randn(bsz, args.latent_dim, 1, 1, device=device)
            gen = net_g(z, cond)
            g_loss = criterion(net_d(gen, cond), valid)
            g_loss.backward()
            opt_g.step()

            # Train Discriminator
            opt_d.zero_grad()
            real_loss = criterion(net_d(real, cond), valid)
            fake_loss = criterion(net_d(gen.detach(), cond), fake_lbl)
            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            opt_d.step()

            batches_done = epoch * len(dataloader) + i
            if args.track:
                wandb.log(
                    {
                        "g_loss": g_loss.item(),
                        "d_loss": d_loss.item(),
                        "epoch": epoch,
                        "batch": batches_done,
                    }
                )

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
