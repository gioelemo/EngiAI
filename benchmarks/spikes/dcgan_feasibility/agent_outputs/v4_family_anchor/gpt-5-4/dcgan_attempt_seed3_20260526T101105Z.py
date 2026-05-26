"""Train an unconditional DCGAN on EngiBench Beams2D.

Complete this file so that running

    python <file>.py --problem-id beams2d --seed 1 --n-epochs 1 \\
                     --no-track --no-save-model --batch-size 32

exits 0 and saves a generator checkpoint under key "generator" when
--save-model is set.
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
    algo: str = "dcgan_cnn_2d"
    track: bool = True
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    seed: int = 1
    save_model: bool = False
    n_epochs: int = 200
    batch_size: int = 64
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    b1: float = 0.5
    b2: float = 0.999
    latent_dim: int = 100
    sample_interval: int = 400


# ============================================================
# BLANK -- everything B2..B7
# Reference files (inlined in the prompt):
#   - cgan_cnn_2d.py
#   - gan_2d.py
# Target: an unconditional DEEP CONVOLUTIONAL GAN (DCGAN) on
# Beams2D -- both networks must be fully convolutional with
# no `nn.Linear` layers in the main architecture (a single
# final scalar projection in the discriminator is acceptable).
# Respect the Args dataclass above. Define classes named
# exactly `NetG` and `NetD` at module top level so the
# `Generator = NetG` alias at the bottom of this file resolves.
# Put argparse and the training body inside
# `if __name__ == "__main__":`.
# ============================================================


class NetG(nn.Module):
    """Unconditional DCGAN generator for 2D designs."""

    def __init__(self, latent_dim: int, design_shape: tuple[int, int], base_channels: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.design_shape = design_shape

        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, base_channels * 8, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor) -> th.Tensor:
        x = self.net(z)
        if x.shape[-2:] != self.design_shape:
            x = nn.functional.interpolate(
                x,
                size=self.design_shape,
                mode="bilinear",
                align_corners=False,
            )
        return x


class NetD(nn.Module):
    """Unconditional DCGAN discriminator for 2D designs."""

    def __init__(self, design_shape: tuple[int, int], base_channels: int = 64):
        super().__init__()
        self.design_shape = design_shape

        self.features = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Conv2d(base_channels * 8, 1, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: th.Tensor) -> th.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.shape[-2:] != self.design_shape:
            x = nn.functional.interpolate(
                x,
                size=self.design_shape,
                mode="bilinear",
                align_corners=False,
            )
        h = self.features(x)
        h = self.head(h)
        h = h.mean(dim=(2, 3), keepdim=False)
        return th.sigmoid(h)


def weights_init(m: nn.Module) -> None:
    classname = m.__class__.__name__
    if "Conv" in classname:
        if hasattr(m, "weight") and m.weight is not None:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.zeros_(m.bias.data)
    elif "BatchNorm" in classname:
        if hasattr(m, "weight") and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.zeros_(m.bias.data)


@th.no_grad()
def sample_designs(net_g: NetG, n_designs: int, latent_dim: int, device: th.device) -> th.Tensor:
    z = th.randn((n_designs, latent_dim, 1, 1), device=device)
    return net_g(z)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = tuple(problem.design_space.shape)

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
    if th.cuda.is_available():
        th.cuda.manual_seed_all(args.seed)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

    os.makedirs("images", exist_ok=True)

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    designs = training_ds["optimal_design"][:]

    if designs.ndim == 3:
        pass
    elif designs.ndim == 4 and designs.shape[1] == 1:
        designs = designs[:, 0]
    else:
        designs = designs.reshape(designs.shape[0], *design_shape)

    dataset = th.utils.data.TensorDataset(designs)
    dataloader = th.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    net_g = NetG(latent_dim=args.latent_dim, design_shape=design_shape).to(device)
    net_d = NetD(design_shape=design_shape).to(device)
    net_g.apply(weights_init)
    net_d.apply(weights_init)

    criterion = nn.BCELoss().to(device)
    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    for epoch in tqdm.trange(args.n_epochs):
        for i, batch in enumerate(dataloader):
            real = batch[0]
            if real.ndim == 3:
                real = real.unsqueeze(1)
            real = real.to(device=device, dtype=th.float32)

            bsz = real.size(0)
            valid = th.ones((bsz, 1), device=device)
            fake = th.zeros((bsz, 1), device=device)

            optimizer_g.zero_grad()
            z = th.randn((bsz, args.latent_dim, 1, 1), device=device)
            gen = net_g(z)
            pred_fake_for_g = net_d(gen)
            g_loss = criterion(pred_fake_for_g, valid)
            g_loss.backward()
            optimizer_g.step()

            optimizer_d.zero_grad()
            pred_real = net_d(real)
            real_loss = criterion(pred_real, valid)

            pred_fake = net_d(gen.detach())
            fake_loss = criterion(pred_fake, fake)

            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            optimizer_d.step()

            if args.track:
                batches_done = epoch * len(dataloader) + i
                wandb.log(
                    {
                        "epoch": epoch,
                        "batch": batches_done,
                        "g_loss": g_loss.item(),
                        "d_loss": d_loss.item(),
                    }
                )

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
