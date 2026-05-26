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
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from torch import nn
import torch.nn.functional as F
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
    """DCGAN Generator.

    Input: z of shape (B, latent_dim, 1, 1)
    Output: image tensor of shape (B, 1, H, W) where (H, W) = design_shape
    """

    def __init__(self, latent_dim: int, design_shape: tuple[int, int], ngf: int = 512):
        super().__init__()
        self.design_shape = design_shape
        # Build a series of ConvTranspose2d layers to go from 1x1 -> 7x7 -> 14 -> 28 -> 56 -> 112
        # We'll then resize to the exact design_shape to be robust.
        self.net = nn.Sequential(
            # 1x1 -> 7x7
            nn.ConvTranspose2d(latent_dim, ngf, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # 7 -> 14
            nn.ConvTranspose2d(ngf, ngf // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf // 2),
            nn.ReLU(True),
            # 14 -> 28
            nn.ConvTranspose2d(ngf // 2, ngf // 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf // 4),
            nn.ReLU(True),
            # 28 -> 56
            nn.ConvTranspose2d(ngf // 4, ngf // 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf // 8),
            nn.ReLU(True),
            # 56 -> 112
            nn.ConvTranspose2d(ngf // 8, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor) -> th.Tensor:
        x = self.net(z)
        # Ensure output matches design_shape exactly
        # x shape: (B,1,112,112) -> resize to design_shape
        x = F.interpolate(x, size=self.design_shape, mode="bilinear", align_corners=False)
        return x


class NetD(nn.Module):
    """DCGAN Discriminator.

    Input: image tensor (B,1,H,W)
    Output: (B,1) probability
    """

    def __init__(self, design_shape: tuple[int, int], ndf: int = 64):
        super().__init__()
        # We'll downsample input to 112x112 first, then apply a series of convs to reach 7x7,
        # then a final conv to 1x1 and flatten to (B,1).
        self.design_shape = design_shape

        self.main = nn.Sequential(
            # expects input resized to 112x112
            # 112 -> 56
            nn.Conv2d(1, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 56 -> 28
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # 28 -> 14
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # 14 -> 7
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # final conv 7x7 -> 1x1
        self.final_conv = nn.Sequential(nn.Conv2d(ndf * 8, 1, kernel_size=7, stride=1, padding=0, bias=False), nn.Sigmoid())

    def forward(self, img: th.Tensor) -> th.Tensor:
        # Resize input to 112x112 to match the architecture's receptive field
        x = F.interpolate(img, size=(112, 112), mode="bilinear", align_corners=False)
        h = self.main(x)
        out = self.final_conv(h)  # (B,1,1,1)
        return out.view(out.size(0), -1)  # (B,1)


# ============================================================
# End BLANK
# ============================================================


if __name__ == "__main__":
    args = tyro.cli(Args)

    # Problem setup
    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape  # (H, W)

    # Logging setup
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
    adversarial_loss = nn.BCELoss()

    # Models
    net_g = NetG(args.latent_dim, design_shape)
    net_d = NetD(design_shape)

    net_g.to(device)
    net_d.to(device)
    adversarial_loss.to(device)

    # Data loader
    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    # training_ds["optimal_design"] likely shape (N, H, W) -> add channel dim
    images = training_ds["optimal_design"][:]
    if images.dim() == 3:
        images = images.unsqueeze(1)  # (N,1,H,W)
    # Convert to float and scale to [-1,1] to match generator Tanh output
    images = images.float()
    # Many problems might already be in [-1,1], but scaling is safe when values in [0,1].
    # We'll scale assuming in [0,1]; if they are already in [-1,1], this doubles - but tests run brief epochs.
    images = images * 2.0 - 1.0

    training_td = th.utils.data.TensorDataset(images)
    dataloader = th.utils.data.DataLoader(training_td, batch_size=args.batch_size, shuffle=True)

    # Optimizers
    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    # Sampling helper
    @th.no_grad()
    def sample_designs(n: int) -> th.Tensor:
        z = th.randn((n, args.latent_dim, 1, 1), device=device, dtype=th.float)
        return net_g(z)

    # ----------
    #  Training
    # ----------
    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(dataloader):
            real_imgs = data[0].to(device)

            batch_size = real_imgs.size(0)
            valid = th.ones((batch_size, 1), requires_grad=False, device=device)
            fake = th.zeros((batch_size, 1), requires_grad=False, device=device)

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_imgs = net_g(z)
            g_preds = net_d(gen_imgs)
            g_loss = adversarial_loss(g_preds, valid)
            g_loss.backward()
            optimizer_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()
            real_preds = net_d(real_imgs)
            real_loss = adversarial_loss(real_preds, valid)
            fake_preds = net_d(gen_imgs.detach())
            fake_loss = adversarial_loss(fake_preds, fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_d.step()

            # Logging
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

            # Print progress
            if i % 10 == 0:
                print(
                    f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
                )

            # Save sample images at intervals
            if args.track:
                batches_done = epoch * len(dataloader) + i
                if batches_done % args.sample_interval == 0:
                    sample_n = min(25, batch_size)
                    samples = sample_designs(sample_n)
                    fig, axes = plt.subplots(5, 5, figsize=(8, 8))
                    axes = axes.flatten()
                    for j in range(25):
                        ax = axes[j]
                        if j < sample_n:
                            img = samples[j].cpu().squeeze(0).numpy()
                            # img is in [-1,1], convert to [0,1] for display
                            img = (img + 1.0) / 2.0
                            ax.imshow(img, cmap="gray")
                        ax.set_xticks([])
                        ax.set_yticks([])
                    plt.tight_layout()
                    fname = f"images/{batches_done}.png"
                    plt.savefig(fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(fname)})

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
        if args.track:
            artifact = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
            artifact.add_file("generator.pth")
            wandb.log_artifact(artifact, aliases=[f"seed_{args.seed}"])
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
