"""Train an unconditional DCGAN on EngiBench Beams2D.

Complete this file so that running

    python <file>.py --problem-id beams2d --seed 1 --n-epochs 1 \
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


def weights_init(m: nn.Module) -> None:
    """DCGAN-style parameter initialization."""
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


class NetG(nn.Module):
    """Unconditional convolutional generator for 2D designs."""

    def __init__(self, latent_dim: int, design_shape: tuple[int, int]):
        super().__init__()
        self.latent_dim = latent_dim
        self.design_shape = design_shape

        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 512, kernel_size=4, stride=1, padding=0, bias=False),  # 1 -> 4
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),  # 4 -> 8
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),  # 8 -> 16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),  # 16 -> 32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1, bias=False),  # 32 -> 64
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor) -> th.Tensor:
        if z.ndim == 2:
            z = z[:, :, None, None]
        x = self.net(z)
        x = th.nn.functional.interpolate(
            x,
            size=self.design_shape,
            mode="bilinear",
            align_corners=False,
        )
        return x


class NetD(nn.Module):
    """Unconditional convolutional discriminator for 2D designs."""

    def __init__(self, design_shape: tuple[int, int]):
        super().__init__()
        self.design_shape = design_shape

        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),  # -> 32
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),  # -> 16
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),  # -> 8
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),  # -> 4
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0, bias=False),  # 4 -> 1
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = th.nn.functional.interpolate(
            x,
            size=(64, 64),
            mode="bilinear",
            align_corners=False,
        )
        out = self.features(x)
        return out.view(x.size(0), 1)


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
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    os.makedirs("images", exist_ok=True)

    net_g = NetG(latent_dim=args.latent_dim, design_shape=design_shape).to(device)
    net_d = NetD(design_shape=design_shape).to(device)
    net_g.apply(weights_init)
    net_d.apply(weights_init)

    criterion = nn.BCELoss().to(device)

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    train_designs = training_ds["optimal_design"][:]
    tensor_ds = th.utils.data.TensorDataset(train_designs)
    dataloader = th.utils.data.DataLoader(
        tensor_ds,
        batch_size=args.batch_size,
        shuffle=True,
    )

    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n: int) -> th.Tensor:
        z = th.randn(n, args.latent_dim, 1, 1, device=device)
        return net_g(z)

    for epoch in tqdm.trange(args.n_epochs):
        for i, (designs,) in enumerate(dataloader):
            if designs.ndim == 3:
                real_designs = designs.unsqueeze(1)
            else:
                real_designs = designs

            real_designs = real_designs.float()
            bsz = real_designs.size(0)

            valid = th.ones((bsz, 1), device=device)
            fake = th.zeros((bsz, 1), device=device)

            optimizer_d.zero_grad()

            real_preds = net_d(real_designs)
            d_real_loss = criterion(real_preds, valid)

            z = th.randn(bsz, args.latent_dim, 1, 1, device=device)
            fake_designs = net_g(z)
            fake_preds = net_d(fake_designs.detach())
            d_fake_loss = criterion(fake_preds, fake)

            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_loss.backward()
            optimizer_d.step()

            optimizer_g.zero_grad()

            z = th.randn(bsz, args.latent_dim, 1, 1, device=device)
            gen_designs = net_g(z)
            g_preds = net_d(gen_designs)
            g_loss = criterion(g_preds, valid)

            g_loss.backward()
            optimizer_g.step()

            batches_done = epoch * len(dataloader) + i

            if args.track:
                wandb.log(
                    {
                        "epoch": epoch,
                        "batch": batches_done,
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                    }
                )

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
