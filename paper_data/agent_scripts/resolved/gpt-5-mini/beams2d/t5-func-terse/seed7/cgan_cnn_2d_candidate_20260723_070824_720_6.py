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
        # Implement a simple generator: map (z,c) -> fc -> small feature map -> conv -> upsample to 100x100
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        # project latent+cond to a 25x25 feature map
        in_dim = latent_dim + n_conds
        self.init_size = 25  # we will upsample 25x25 -> 100x100
        self.fc = nn.Linear(in_dim, num_filters[0] * self.init_size * self.init_size)

        # convolutional refinement at low resolution
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(num_filters[0]),
            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(True),
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
        )

        # after upsampling, refine and output
        self.upsample = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.final_conv = nn.Sequential(
            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[3]),
            nn.ReLU(True),
            nn.Conv2d(num_filters[3], out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),  # output in [0,1]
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
        # flatten inputs
        B = z.size(0)
        z = z.view(B, -1)
        c = c.view(B, -1)
        x = th.cat([z, c], dim=1)
        x = self.fc(x)
        x = x.view(B, -1, self.init_size, self.init_size)
        x = self.conv_blocks(x)
        x = self.upsample(x)
        out = self.final_conv(x)
        # ensure output spatial size matches design_shape
        out = th.nn.functional.interpolate(out, size=self.design_shape, mode="bilinear", align_corners=False)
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
        # Simple CNN discriminator: concat condition as channels, downsample, classify
        self.n_conds = n_conds
        self.in_channels = in_channels
        self.num_filters = num_filters

        input_ch = in_channels + n_conds
        self.model = nn.Sequential(
            nn.Conv2d(input_ch, num_filters[0], kernel_size=4, stride=2, padding=1),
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
        )
        # final classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(num_filters[3], out_channels),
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
        # Concatenate condition as extra channels
        # c may be provided as (B, n_conds, 1, 1) - expand to spatial size
        if c.ndim == 4 and c.size(2) == 1 and c.size(3) == 1:
            c = c.repeat(1, 1, x.size(2), x.size(3))
        inp = th.cat([x, c], dim=1)
        features = self.model(inp)
        out = self.classifier(features)
        # return as (B, out_channels)
        return out.unsqueeze(-1).unsqueeze(-1)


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
    # Instantiate models, optimizers, and loss
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    adversarial_loss = nn.BCEWithLogitsLoss().to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # image / channel configuration
    img_channels = 1
    img_size = design_shape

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
    g_losses = []
    d_losses = []
    batches_done = 0

    # ========================================================
    # BLANK B6
    # ========================================================
    # optional tracking
    if args.track:
        wandb.watch(net_g, log="all", log_freq=100)
        wandb.watch(net_d, log="all", log_freq=100)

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
            B = designs.size(0)
            real_imgs = designs.view(B, img_channels, img_size[0], img_size[1]).to(device)

            # prepare condition image for discriminator
            conds_img = conds.repeat(1, 1, img_size[0], img_size[1])

            z = th.randn(B, args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)

            optimizer_D.zero_grad()
            real_pred = net_d(real_imgs, conds_img)
            fake_pred = net_d(gen_imgs.detach(), conds_img)

            real_loss = adversarial_loss(real_pred.view(B, -1), valid)
            fake_loss = adversarial_loss(fake_pred.view(B, -1), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            gen_pred = net_d(gen_imgs, conds_img)
            g_loss = adversarial_loss(gen_pred.view(B, -1), valid)
            g_loss.backward()
            optimizer_G.step()

            # logging
            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())
            batches_done += 1

            if batches_done % args.sample_interval == 0:
                # save a small grid image
                with th.no_grad():
                    sample_z = th.randn(min(16, B), args.latent_dim, 1, 1, device=device)
                    sample_conds = conds[: sample_z.size(0)]
                    sample_imgs = net_g(sample_z, sample_conds).cpu().numpy()
                    # visualize first channel
                    grid = np.concatenate([sample_imgs[i, 0] for i in range(sample_imgs.shape[0])], axis=1)
                    plt.imsave(f"images/{batches_done}.png", grid, cmap="gray")
                    if args.track:
                        wandb.log({"examples": wandb.Image(f"images/{batches_done}.png")}, step=batches_done)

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
# ========================================================
# BLANK B9.sample
# ========================================================

def sample(n_samples: int, seed: int | None = None) -> np.ndarray:
    """Functional adapter used by the evaluation harness.

    Returns n_samples designs as a numpy array with shape (n_samples, *design_shape)
    and values in [0,1]. The adapter loads the trained generator weights from
    ``generator.pth`` (if present) and samples random conditions from the
    problem dataset.
    """
    if seed is not None:
        th.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

    problem = BUILTIN_PROBLEMS["beams2d"]()
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    device = th.device("cpu")
    net = Generator(32, n_conds, design_shape).to(device)

    # try to load checkpoint if available
    if os.path.exists("generator.pth"):
        ckpt = th.load("generator.pth", map_location=device)
        if "generator" in ckpt:
            net.load_state_dict(ckpt["generator"])
        else:
            # assume whole-state was saved
            try:
                net.load_state_dict(ckpt)
            except Exception:
                pass

    net.eval()

    # sample conditions from the train split
    ds = problem.dataset.with_format("torch", device=device)["train"]
    total = ds[problem.conditions_keys[0]][:].size(0)
    idxs = np.random.choice(total, size=n_samples, replace=True)
    conds = []
    for k in problem.conditions_keys:
        conds.append(ds[k][idxs])
    conds = th.stack(conds, dim=1).reshape(-1, n_conds, 1, 1).to(device)

    z = th.randn(n_samples, 32, 1, 1, device=device)
    with th.no_grad():
        gen = net(z, conds).cpu().numpy()
    # shape (n_samples, channels, H, W) -> take channel 0
    gen = gen[:, 0]
    # ensure shape (n_samples, H, W)
    return gen
