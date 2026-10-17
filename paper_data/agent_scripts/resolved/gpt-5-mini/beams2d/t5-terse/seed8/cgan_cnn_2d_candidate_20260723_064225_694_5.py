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
        # Project latent+condition into a small spatial feature map,
        # then upsample to reach the design shape. We allow non-square
        # designs and interpolate to exact size at the end.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        # target spatial size
        H, W = design_shape
        # start from a quarter resolution and upsample twice
        self.init_h = max(1, H // 4)
        self.init_w = max(1, W // 4)

        self.num_filters = num_filters

        # fully-connected projection from (z + cond) to feature map
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + n_conds, num_filters[0] * self.init_h * self.init_w),
            nn.ReLU(True),
        )

        # convolutional upsampling blocks: Upsample x2 -> Conv -> BN -> ReLU
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(num_filters[0]),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
            nn.Conv2d(num_filters[2], out_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),  # designs are in [0,1]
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
        # Flatten latent and condition then project and reshape to feature map
        B = z.size(0)
        z_vec = z.view(B, -1)
        c_vec = c.view(B, -1)
        x = th.cat((z_vec, c_vec), dim=1)
        x = self.fc(x)
        x = x.view(B, self.num_filters[0], self.init_h, self.init_w)
        out = self.conv_blocks(x)
        # interpolate to exact design shape (handles non-divisible dims)
        out = th.nn.functional.interpolate(out, size=self.design_shape, mode='bilinear', align_corners=False)
        return out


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
        # A simple CNN discriminator that concatenates condition channels
        # spatially with the input design and downsamples with strided convs.
        self.n_conds = n_conds
        self.in_channels = in_channels
        self.out_channels = out_channels

        layers = []
        in_ch = in_channels + n_conds
        # progressively increase filters while downsampling
        for idx, nf in enumerate(num_filters):
            layers.append(nn.Conv2d(in_ch, nf, kernel_size=4, stride=2, padding=1))
            if idx != 0:
                layers.append(nn.BatchNorm2d(nf))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_ch = nf

        self.model = nn.Sequential(*layers)
        # final classification head -> adaptive pool to 1x1 then conv to out_channels
        self.adv_layer = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(num_filters[-1], out_channels, kernel_size=1), nn.Sigmoid())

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
        # concatenate condition as extra channels and run through conv stack
        # x: (B, C, H, W), c: (B, n_conds, H, W)
        inp = th.cat((x, c), dim=1)
        feat = self.model(inp)
        out = self.adv_layer(feat)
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
    # Instantiate networks, loss and optimizers
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    adversarial_loss = nn.BCELoss()

    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # ========================================================
    # BLANK B1c
    # ========================================================
    # Tensor types and fixed noise for sampling
    Tensor = th.cuda.FloatTensor if device.type == 'cuda' else th.FloatTensor
    fixed_noise = th.randn(16, args.latent_dim, 1, 1, device=device)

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
    # bookkeeping
    n_batches = len(loader)
    print(f"Training on device={device}, dataset size={len(training_ds)}, batches={n_batches}")

    # ========================================================
    # BLANK B6
    # ========================================================
    batches_done = 0
    start_time = time.time()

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
            net_d.train()
            net_g.train()
            optimizer_D.zero_grad()

            # reshape designs to images
            real_imgs = designs.view(designs.size(0), 1, design_shape[0], design_shape[1]).to(device)
            # expand condition to spatial maps
            conds_img = conds.repeat(1, 1, design_shape[0], design_shape[1]).to(device)

            # sample noise
            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device)

            # Real loss
            real_pred = net_d(real_imgs, conds_img)
            real_loss = adversarial_loss(real_pred.view(-1, 1), valid)

            # Fake loss
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), conds_img)
            fake_loss = adversarial_loss(fake_pred.view(-1, 1), fake)

            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            gen_imgs = net_g(z, conds)
            pred = net_d(gen_imgs, conds_img)
            g_loss = adversarial_loss(pred.view(-1, 1), valid)
            g_loss.backward()
            optimizer_G.step()

            # Logging
            batches_done += 1
            if batches_done % args.sample_interval == 0:
                # save a few samples to wandb and disk
                sample = gen_imgs.detach().cpu().numpy()
                # pick up to 8 examples
                imgs = [sample[k, 0] for k in range(min(8, sample.shape[0]))]
                if args.track:
                    wandb.log({
                        "g_loss": g_loss.item(),
                        "d_loss": d_loss.item(),
                        "examples": [wandb.Image(img) for img in imgs],
                        "epoch": epoch,
                        "batches_done": batches_done,
                    })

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
