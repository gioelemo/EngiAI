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
import matplotlib.pyplot as plt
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
    """Unconditional DCGAN Generator.

    Expects input z shaped (B, latent_dim, 1, 1). Produces images
    with 1 channel and spatial shape close to 100x100, then resizes
    to the requested design_shape to be compatible with EngiBench.
    """

    def __init__(self, latent_dim: int, design_shape: tuple[int, int], ngf: int = 128, out_channels: int = 1):
        super().__init__()
        self.design_shape = design_shape
        # Stem: map latent vector to a small spatial feature map (7x7)
        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, ngf * 2, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(inplace=True),
        )

        # Upsampling blocks: 7x7 -> ~14 -> ~28 -> ~56 -> ~112 (we'll resize to target shape at the end)
        self.up_blocks = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1, bias=False),  # 7 -> 14
            nn.BatchNorm2d(ngf),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf, ngf // 2, kernel_size=4, stride=2, padding=1, bias=False),  # 14 -> 28
            nn.BatchNorm2d(ngf // 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf // 2, ngf // 4, kernel_size=4, stride=2, padding=1, bias=False),  # 28 -> 56
            nn.BatchNorm2d(ngf // 4),
            nn.ReLU(inplace=True),
            # 56 -> 112 (overshoot, will be resized)
            nn.ConvTranspose2d(ngf // 4, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor) -> th.Tensor:
        """z: (B, latent_dim, 1, 1) -> out: (B, out_channels, H, W) where (H,W)=design_shape"""
        h = self.z_path(z)
        h = self.up_blocks(h)
        # Resize to requested design shape (use bilinear for smoothness)
        out = nn.functional.interpolate(h, size=self.design_shape, mode="bilinear", align_corners=False)
        return out


class NetD(nn.Module):
    """Unconditional DCGAN Discriminator.

    Accepts images (B, in_channels, H, W). Fully convolutional model that
    downsamples spatially and produces a scalar real/fake score per sample.
    """

    def __init__(self, in_channels: int = 1):
        super().__init__()

        # Initial conv downsampling
        self.img_path = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1, bias=False),  # 100 -> 50
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Further downsampling
        self.down_blocks = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),  # 50 -> 25
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 25 -> 13
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),  # 13 -> 7
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Final projection: 7x7 -> 1x1 then sigmoid
        self.final_conv = nn.Sequential(nn.Conv2d(256, 1, kernel_size=7, stride=1, padding=0, bias=False), nn.Sigmoid())

    def forward(self, x: th.Tensor) -> th.Tensor:
        # Normalize spatial size for stability
        x = nn.functional.interpolate(x, size=(100, 100), mode="bilinear", align_corners=False)
        h = self.img_path(x)
        h = self.down_blocks(h)
        out = self.final_conv(h)  # (B, 1, 1, 1)
        return out.view(out.size(0), 1)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape

    # Logging / run naming
    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    # Seeding
    th.manual_seed(args.seed)
    np.random.default_rng(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True

    os.makedirs("images", exist_ok=True)

    # Device
    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # Loss
    adversarial_loss = nn.BCELoss().to(device)

    # Models
    net_g = NetG(args.latent_dim, design_shape).to(device)
    net_d = NetD(in_channels=1).to(device)

    # Configure data loader
    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    # training_ds["optimal_design"] is expected (N, H, W)
    imgs = training_ds["optimal_design"][:]  # already on device because of with_format(..., device=device)
    if imgs.dim() == 3:
        imgs = imgs.unsqueeze(1)  # (N, 1, H, W)

    training_dataset = th.utils.data.TensorDataset(imgs)
    dataloader = th.utils.data.DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True)

    # Optimizers
    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_designs: int) -> th.Tensor:
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)
        imgs = net_g(z)
        return imgs

    # ----------
    #  Training
    # ----------
    for epoch in tqdm.trange(args.n_epochs):
        for i, batch in enumerate(dataloader):
            real_imgs = batch[0]
            batch_size = real_imgs.size(0)

            # Adversarial ground truths
            valid = th.ones((batch_size, 1), device=device)
            fake = th.zeros((batch_size, 1), device=device)

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()

            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_imgs = net_g(z)

            # Loss for generator: wants the discriminator to predict valid
            g_loss = adversarial_loss(net_d(gen_imgs), valid)

            g_loss.backward()
            optimizer_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            real_loss = adversarial_loss(net_d(real_imgs), valid)
            fake_loss = adversarial_loss(net_d(gen_imgs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2

            d_loss.backward()
            optimizer_d.step()

            # ----------
            #  Logging
            # ----------
            if args.track:
                batches_done = epoch * len(dataloader) + i
                wandb.log(
                    {
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                        "epoch": epoch,
                        "batch": batches_done,
                    }
                )

                # Save a quick grid every sample_interval
                if batches_done % args.sample_interval == 0:
                    designs = sample_designs(min(25, len(dataloader.dataset)))
                    # make grid 5x5 if possible
                    n = designs.size(0)
                    n_display = min(n, 25)
                    cols = 5
                    rows = (n_display + cols - 1) // cols
                    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
                    axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]
                    for idx in range(n_display):
                        img = designs[idx].cpu().numpy().squeeze()
                        axes[idx].imshow(img, cmap="gray")
                        axes[idx].set_xticks([])
                        axes[idx].set_yticks([])
                    # clear remaining axes
                    for idx in range(n_display, len(axes)):
                        axes[idx].axis("off")
                    plt.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    plt.savefig(img_fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

        # optionally print progress each epoch
        if not args.track:
            print(f"Epoch {epoch+1}/{args.n_epochs} completed.")

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
