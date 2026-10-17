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
    """Conditional GAN generator that outputs 100 x 100 images.

    From noise + condition.

    Args:
        latent_dim (int): Dimensionality of the noise (latent) vector.
        n_conds (int): Number of conditional features (channels)
                             that will be given as (B, cond_features, 1, 1).
        num_filters (list of int): Number of filters in each upsampling stage.
                                   E.g., [256, 128, 64, 32].
        out_channels (int): Number of output channels in the final image (e.g. 3 for RGB).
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
        # We'll map the concatenated (z, cond) vector to a small spatial map
        # and upsample to the target design size (100x100) using convs.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        # initial spatial size -- choose 25 so two upsample steps reach 100
        self.init_size = 25
        in_features = latent_dim + n_conds
        self.fc = nn.Linear(in_features, num_filters[1] * self.init_size * self.init_size)

        # convolutional refinement and upsampling pipeline
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(num_filters[1]),
            nn.Upsample(scale_factor=2),  # 25 -> 50
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),

            nn.Upsample(scale_factor=2),  # 50 -> 100
            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_filters[3]),
            nn.ReLU(True),

            # final conv to reduce to out_channels
            nn.Conv2d(num_filters[3], out_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),  # map to [0,1]
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Generator.

        Inputs:
            z: (B, z_dim, 1, 1).
            c: (B, cond_features, 1, 1).
        Output:
            out: (B, out_channels, 100, 100).
        """
        # ========================================================
        # BLANK B3.G.forward
        # ========================================================
        # flatten z and c and concatenate
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)

        x = self.fc(x)
        x = x.view(B, -1, self.init_size, self.init_size)
        x = self.conv_blocks(x)

        # ensure final spatial size matches design_shape (100x100)
        if x.shape[2] != self.design_shape[0] or x.shape[3] != self.design_shape[1]:
            x = nn.functional.interpolate(x, size=self.design_shape, mode="bilinear", align_corners=False)
        return x


class NetD(nn.Module):
    """Conditional GAN discriminator that takes 100 x 100 images.

    Plus a condition (as another 'image' of shape (B, cond_features, 100, 100))
    and outputs a real/fake score in [0, 1].

    Args:
        n_conds (int): Number of conditional channels to pass in parallel.
        in_channels (int): Number of channels in real images (e.g. 3 for RGB).
        num_filters (list of int): Number of filters in each downsampling stage.
                                   E.g., [32, 64, 128, 256].
        out_channels (int): Typically 1 for final real/fake score (sigmoid).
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
        # The discriminator concatenates the condition as extra channels and
        # applies strided convs to downsample to a single scalar output.
        self.n_conds = n_conds
        self.in_channels = in_channels
        channels = in_channels + n_conds

        self.model = nn.Sequential(
            nn.Conv2d(channels, num_filters[0], kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[3]),
            nn.LeakyReLU(0.2, inplace=True),

            # collapse to single scalar per image
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_filters[3], out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Discriminator.

        Inputs:
            x: (B, in_channels, 100, 100) - e.g. real or generated image
            c: (B, cond_features, 100, 100) - condition image
        Output:
            out: (B, out_channels, 1, 1).
        """
        # ========================================================
        # BLANK B3.D.forward
        # ========================================================
        # expand condition spatially if necessary and concatenate
        if c.dim() == 4 and c.shape[2] == 1 and c.shape[3] == 1:
            c_exp = c.expand(-1, -1, x.shape[2], x.shape[3])
        else:
            c_exp = c
        inp = th.cat((x, c_exp), dim=1)
        out = self.model(inp)
        # squeeze to (B, 1)
        out = out.view(out.size(0), -1)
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
    # Instantiate models and move to device
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # weight initialization
    def weights_init_normal(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            try:
                nn.init.normal_(m.weight.data, 0.0, 0.02)
            except Exception:
                pass
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm') != -1:
            try:
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0.0)
            except Exception:
                pass

    net_g.apply(weights_init_normal)
    net_d.apply(weights_init_normal)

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
    adversarial_loss = nn.BCELoss().to(device)
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # ========================================================
    # BLANK B6
    # ========================================================
    # fixed noise & conditions for sampling during training
    try:
        sample_batch = next(iter(loader))
        sample_conds = th.stack((sample_batch[1:]), dim=1).reshape(-1, n_conds, 1, 1).to(device)
        fixed_noise = th.randn(sample_conds.size(0), args.latent_dim, 1, 1, device=device)
    except StopIteration:
        fixed_noise = th.randn(8, args.latent_dim, 1, 1, device=device)
        sample_conds = th.zeros(8, n_conds, 1, 1, device=device)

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
            # Train Discriminator
            net_d.zero_grad()
            real_imgs = designs.view(-1, 1, design_shape[0], design_shape[1]).to(device)
            conds = conds.to(device)

            # Real loss
            real_pred = net_d(real_imgs, conds)
            real_pred = real_pred.view(-1, 1)
            loss_real = adversarial_loss(real_pred, valid)

            # Fake loss
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), conds)
            fake_pred = fake_pred.view(-1, 1)
            loss_fake = adversarial_loss(fake_pred, fake)

            d_loss = (loss_real + loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            # Train Generator
            net_g.zero_grad()
            gen_pred = net_d(gen_imgs, conds)
            gen_pred = gen_pred.view(-1, 1)
            g_loss = adversarial_loss(gen_pred, valid)
            g_loss.backward()
            optimizer_G.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Logging and sample saving
            if i % args.sample_interval == 0:
                with th.no_grad():
                    sample = net_g(fixed_noise, sample_conds)
                # save a small grid image for quick inspection
                grid = sample[: min(8, sample.size(0))].cpu().numpy()
                # Log to wandb if tracking
                if args.track:
                    wandb.log({"g_loss": g_loss.item(), "d_loss": d_loss.item(), "sample": [wandb.Image(g) for g in grid]}, step=epoch * len(loader) + i)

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
