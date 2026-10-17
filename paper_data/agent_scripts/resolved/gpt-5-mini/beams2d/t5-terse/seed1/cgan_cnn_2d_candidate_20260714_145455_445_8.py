"""Conditional GAN for the Beams2D topology-optimization problem.

The generator maps a latent vector plus conditioning to a design; the
discriminator scores (design, condition) pairs. In the blanked tier variants the
regions to complete are marked by ``# BLANK`` comments with a fill placeholder.
Keep all preserved code verbatim,
including the ``Generator = NetG`` alias and the checkpoint block -- the
``"generator"`` checkpoint key and the ``..._generator`` wandb artifact name are
contracts the evaluation relies on.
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
from torchvision import transforms
import tqdm
import tyro

import wandb


@dataclass
class Args:
    """Command-line arguments."""

    problem_id: str = "beams2d"
    """Problem identifier."""
    algo: str = os.path.basename(__file__)[: -len(".py")]
    """The name of this algorithm."""

    # Tracking
    track: bool = True
    """Track the experiment with wandb."""
    wandb_project: str = "engiopt"
    """Wandb project name."""
    wandb_entity: str | None = None
    """Wandb entity name."""
    seed: int = 1
    """Random seed."""
    save_model: bool = False
    """Saves the model to disk."""

    # Algorithm specific
    n_epochs: int = 100
    """number of epochs of training"""
    batch_size: int = 32
    """size of the batches"""
    lr_gen: float = 0.0001
    """learning rate for the generator"""
    lr_disc: float = 0.0004
    """learning rate for the discriminator"""
    b1: float = 0.5
    """decay of first order momentum of gradient"""
    b2: float = 0.999
    """decay of first order momentum of gradient"""
    n_cpu: int = 8
    """number of cpu threads to use during batch generation"""
    latent_dim: int = 32
    """dimensionality of the latent space"""
    sample_interval: int = 400
    """interval between image samples"""


class NetG(nn.Module):
    """Conditional GAN generator that outputs images matching design_shape.

    From noise + condition.
    """

    def __init__(
        self,
        latent_dim: int,
        n_conds: int,
        design_shape: tuple[int, int],
        num_filters: list[int] = [256, 128, 64, 32],  # noqa: B006
        out_channels: int = 1,
    ):
        super().__init__()
        # ========================================================
        # BLANK B3.G.init
        # ========================================================
        # Build a simple conv generator: project (z,c) to a small spatial map
        # then conv + upsample to the target design shape.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        target_h, target_w = design_shape
        self.target_h = target_h
        self.target_w = target_w

        # start from a small feature map:  target // 4
        small_h = max(1, target_h // 4)
        small_w = max(1, target_w // 4)

        hidden = num_filters[0]
        self.fc = nn.Linear(latent_dim + n_conds, hidden * small_h * small_w)

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(hidden, num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(True),
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
            nn.Conv2d(num_filters[2], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
        )
        self.final_conv = nn.Sequential(nn.Conv2d(num_filters[2], out_channels, kernel_size=3, padding=1), nn.Sigmoid())

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Generator.

        Inputs:
            z: (B, z_dim, 1, 1).
            c: (B, cond_features, 1, 1).
        Output:
            out: (B, out_channels, H, W) matching design_shape.
        """
        # ========================================================
        # BLANK B3.G.forward
        # ========================================================
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.fc(x)
        # reshape to small spatial map
        small_h = max(1, self.target_h // 4)
        small_w = max(1, self.target_w // 4)
        x = x.view(B, -1, small_h, small_w)
        x = self.conv_blocks(x)
        # upsample to target
        x = nn.functional.interpolate(x, size=(self.target_h, self.target_w), mode="bilinear", align_corners=False)
        out = self.final_conv(x)
        return out


class NetD(nn.Module):
    """Conditional GAN discriminator that takes images of design_shape.

    Plus a condition (as another 'image' of shape (B, cond_features, H, W))
    and outputs a real/fake score (logit).
    """

    def __init__(
        self,
        n_conds: int,
        in_channels: int = 1,
        num_filters: list[int] = [32, 64, 128, 256],  # noqa: B006
        out_channels: int = 1,
    ):
        super().__init__()
        # ========================================================
        # BLANK B3.D.init
        # ========================================================
        # Simple CNN discriminator: concatenate condition channels then downsample
        self.n_conds = n_conds
        self.in_channels = in_channels

        self.net = nn.Sequential(
            nn.Conv2d(in_channels + n_conds, num_filters[0], kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[3]),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Adaptive pooling to (1,1) then 1x1 conv to get logit
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.final = nn.Conv2d(num_filters[3], out_channels, kernel_size=1)

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Discriminator.

        Inputs:
            x: (B, in_channels, H, W) - e.g. real or generated image
            c: (B, cond_features, 1, 1) or (B, cond_features, H, W) - condition image
        Output:
            out: (B, out_channels, 1, 1) (logits)
        """
        # ========================================================
        # BLANK B3.D.forward
        # ========================================================
        # Ensure condition has spatial dims
        if c.dim() == 4 and c.size(2) == 1 and c.size(3) == 1:
            c = c.expand(-1, -1, x.size(2), x.size(3))
        x_in = th.cat((x, c), dim=1)
        features = self.net(x_in)
        pooled = self.pool(features)
        out = self.final(pooled)
        return out


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    # Logging
    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    # Seeding
    th.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True

    os.makedirs("images", exist_ok=True)

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # ========================================================
    # BLANK B4a
    # ========================================================
    # Instantiate networks
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # Loss and optimizers
    criterion = nn.BCEWithLogitsLoss()
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # Configure data loader
    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    training_ds = th.utils.data.TensorDataset(
        training_ds["optimal_design"][:].flatten(1), *[training_ds[key][:] for key in problem.conditions_keys]
    )
    loader = th.utils.data.DataLoader(
        training_ds,
        batch_size=args.batch_size,
        shuffle=True,
    )

    # ========================================================
    # BLANK B4b
    # ========================================================
    # Fixed noise and conditions for sampling
    it = iter(loader)
    try:
        sample_batch = next(it)
    except StopIteration:
        sample_batch = training_ds[0: args.batch_size]
    fixed_noise = th.randn(args.batch_size, args.latent_dim, 1, 1, device=device)
    sample_conds = th.stack((sample_batch[1:]), dim=1).reshape(-1, n_conds, 1, 1)
    # If sample batch smaller than batch_size, pad conditions
    if sample_conds.size(0) < args.batch_size:
        pad = args.batch_size - sample_conds.size(0)
        sample_conds = th.cat([sample_conds, sample_conds[:pad]], dim=0)
    fixed_conds = sample_conds[: args.batch_size].to(device)

    # ========================================================
    # BLANK B6
    # ========================================================
    def save_sample(epoch, batches_done):
        net_g.eval()
        with th.no_grad():
            gen_imgs = net_g(fixed_noise, fixed_conds).detach().cpu()
        # gen_imgs: (B,1,H,W)
        nrow = min(8, gen_imgs.size(0))
        fig, axes = plt.subplots(1, nrow, figsize=(nrow * 2, 2))
        for idx in range(nrow):
            ax = axes[idx] if nrow > 1 else axes
            ax.imshow(gen_imgs[idx, 0], cmap="gray")
            ax.axis("off")
        fname = f"images/{epoch}_{batches_done}.png"
        plt.savefig(fname, bbox_inches="tight")
        plt.close(fig)
        if args.track:
            wandb.log({"samples": wandb.Image(fname)}, step=batches_done)
        net_g.train()

    # ----------
    #  Training
    # ----------
    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(loader):
            # THIS IS PROBLEM DEPENDENT
            designs = data[0]

            conds = th.stack((data[1:]), dim=1).reshape(-1, n_conds, 1, 1)

            # Adversarial ground truths
            valid = th.ones((designs.size(0), 1), requires_grad=False, device=device)
            fake = th.zeros((designs.size(0), 1), requires_grad=False, device=device)

            # ========================================================
            # BLANK B5
            # ========================================================
            batch_size = designs.size(0)
            # reshape designs to images
            designs_img = designs.view(batch_size, 1, design_shape[0], design_shape[1]).to(device)
            conds = conds.to(device)

            # -----------------
            #  Train Discriminator
            # -----------------
            optimizer_D.zero_grad()

            # Real loss
            conds_img = conds.expand(-1, -1, design_shape[0], design_shape[1])
            real_pred = net_d(designs_img, conds_img)
            real_pred = real_pred.view(batch_size, -1)
            d_real_loss = criterion(real_pred, valid)

            # Fake loss
            z = th.randn(batch_size, args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), conds)
            fake_pred = fake_pred.view(batch_size, -1)
            d_fake_loss = criterion(fake_pred, fake)

            d_loss = (d_real_loss + d_fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # -----------------
            #  Train Generator
            # -----------------
            optimizer_G.zero_grad()
            # generate a new batch of images
            z = th.randn(batch_size, args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            pred = net_d(gen_imgs, conds)
            pred = pred.view(batch_size, -1)
            g_loss = criterion(pred, valid)
            g_loss.backward()
            optimizer_G.step()

            batches_done = epoch * len(loader) + i
            if batches_done % args.sample_interval == 0:
                save_sample(epoch, batches_done)

            if args.track and (i % 10 == 0):
                wandb.log({"g_loss": g_loss.item(), "d_loss": d_loss.item()}, step=batches_done)

    # --------------
    #  Save models (B8 -- always preserved; the "generator" key and the
    #  ..._generator artifact name are cross-file contracts the eval relies on)
    # --------------
    if args.save_model:
        ckpt_gen = {
            "generator": net_g.state_dict(),
            "loss": g_loss.item(),
        }
        ckpt_disc = {
            "discriminator": net_d.state_dict(),
            "loss": d_loss.item(),
        }

        th.save(ckpt_gen, "generator.pth")
        th.save(ckpt_disc, "discriminator.pth")
        if args.track:
            artifact_gen = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
            artifact_gen.add_file("generator.pth")
            artifact_disc = wandb.Artifact(f"{args.problem_id}_{args.algo}_discriminator", type="model")
            artifact_disc.add_file("discriminator.pth")

            wandb.log_artifact(artifact_gen, aliases=[f"seed_{args.seed}"])
            wandb.log_artifact(artifact_disc, aliases=[f"seed_{args.seed}"])

    if args.track:
        wandb.finish()


# Eval companions import ``Generator`` by name; keep this alias at module top level.
Generator = NetG
