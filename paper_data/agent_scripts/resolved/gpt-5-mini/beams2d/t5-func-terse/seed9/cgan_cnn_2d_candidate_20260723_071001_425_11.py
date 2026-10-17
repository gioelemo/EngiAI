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
        # Build a simple upsampling conv generator. We accept z and c as
        # (B, channels, 1, 1), concatenate and project to a small spatial
        # map, then upsample to the desired design_shape.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        in_ch = latent_dim + n_conds

        # initial projection from 1x1 to a small spatial map (4x4)
        self.init = nn.ConvTranspose2d(in_ch, num_filters[0], kernel_size=4)

        # progressive upsampling blocks
        blocks = []
        prev = num_filters[0]
        for nf in num_filters[1:]:
            blocks.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))
            blocks.append(nn.Conv2d(prev, nf, kernel_size=3, padding=1))
            blocks.append(nn.BatchNorm2d(nf))
            blocks.append(nn.ReLU(True))
            prev = nf
        self.ups = nn.Sequential(*blocks)

        # final conv to output channels followed by sigmoid to constrain to [0,1]
        self.final_conv = nn.Sequential(
            nn.Upsample(size=design_shape, mode='bilinear', align_corners=False),
            nn.Conv2d(prev, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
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
        # Concatenate noise and condition along channel dimension
        x = th.cat([z, c], dim=1)
        x = self.init(x)  # (B, num_filters[0], 4, 4)
        x = self.ups(x)   # progressively upsamples
        out = self.final_conv(x)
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
        # Simple conv discriminator that downsamples via stride-2 convs.
        self.n_conds = n_conds
        input_ch = in_channels + n_conds

        layers = []
        prev = input_ch
        for nf in num_filters:
            layers.append(nn.Conv2d(prev, nf, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(nf))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            prev = nf
        self.model = nn.Sequential(*layers)

        # final classifier: conv1x1 followed by adaptive pool to 1x1
        self.classifier = nn.Conv2d(prev, out_channels, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_act = nn.Sigmoid()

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
        # Concatenate image and condition along channels and run through convs
        if c.dim() == 4 and (c.shape[2] != x.shape[2] or c.shape[3] != x.shape[3]):
            c = th.nn.functional.interpolate(c, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)
        xc = th.cat([x, c], dim=1)
        h = self.model(xc)
        out = self.classifier(h)
        out = self.pool(out)
        out = self.out_act(out)
        # flatten to (B, out_channels)
        return out.view(out.size(0), -1)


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
    # instantiate models
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # optimizers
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
    adversarial_loss = nn.BCELoss().to(device)

    # ========================================================
    # BLANK B6
    # ========================================================
    if args.track:
        try:
            wandb.watch(net_g, log='all')
            wandb.watch(net_d, log='all')
        except Exception:
            pass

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

            real_imgs = designs.view(designs.size(0), 1, *design_shape).to(device)

            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device)
            gen_imgs = net_g(z, conds).detach()

            # Discriminator outputs
            d_real = net_d(real_imgs, conds)
            d_fake = net_d(gen_imgs, conds)

            # make shapes (B,1)
            d_real = d_real.view(-1, 1)
            d_fake = d_fake.view(-1, 1)

            loss_real = adversarial_loss(d_real, valid)
            loss_fake = adversarial_loss(d_fake, fake)
            d_loss = (loss_real + loss_fake) * 0.5

            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device)
            gen_imgs = net_g(z, conds)
            g_pred = net_d(gen_imgs, conds)
            g_pred = g_pred.view(-1, 1)
            g_loss = adversarial_loss(g_pred, valid)
            g_loss.backward()
            optimizer_G.step()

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

def sample(n_samples: int = 16, seed: int | None = None) -> np.ndarray:
    """Functional-sampling adapter expected by the evaluation harness.

    Returns an array of shape (n_samples, *design_shape) with values in [0,1].
    """
    problem = BUILTIN_PROBLEMS["beams2d"]()
    if seed is not None:
        problem.reset(seed=seed)

    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    # Build generator and load local checkpoint if present
    net = Generator(latent_dim=32, n_conds=n_conds, design_shape=design_shape).to("cpu")
    if os.path.exists("generator.pth"):
        try:
            ckpt = th.load("generator.pth", map_location="cpu")
            if "generator" in ckpt:
                net.load_state_dict(ckpt["generator"])
            else:
                net.load_state_dict(ckpt)
        except Exception:
            pass
    net.eval()

    ds = problem.dataset.with_format("torch", device="cpu")["test"]
    rng = np.random.default_rng(seed)
    idxs = rng.integers(0, len(ds["optimal_design"]), size=n_samples)
    conds_list = [ds[key][idxs] for key in problem.conditions_keys]
    conds = th.stack(conds_list, dim=1).reshape(-1, n_conds, 1, 1)

    z = th.randn((n_samples, 32, 1, 1))
    with th.no_grad():
        gen = net(z, conds).cpu().numpy()
    if gen.shape[1] == 1:
        gen = gen[:, 0]
    # ensure shape (n_samples, *design_shape)
    gen = gen.reshape(n_samples, *design_shape)
    gen = np.clip(gen, 0.0, 1.0)
    return gen
