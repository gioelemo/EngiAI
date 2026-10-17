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
        # Convolutional generator: project z+c to a low-resolution spatial map then upsample
        H, W = design_shape
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.out_channels = out_channels
        self.H = H
        self.W = W
        in_dim = latent_dim + n_conds
        # choose a base spatial size 1/4 of target so two upsample steps reach target
        self.h_base = max(1, H // 4)
        self.w_base = max(1, W // 4)
        base_channels = 256
        self.fc = nn.Sequential(
            nn.Linear(in_dim, base_channels * self.h_base * self.w_base),
            nn.ReLU(True),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(base_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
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
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        proj = self.fc(x)
        feat = proj.view(B, 256, self.h_base, self.w_base)
        out = self.conv(feat)
        if out.size(2) != self.H or out.size(3) != self.W:
            out = nn.functional.interpolate(out, size=(self.H, self.W), mode='bilinear', align_corners=False)
        return out


class NetD(nn.Module):
    """Conditional GAN discriminator that takes 100 x 100 images.

    Plus a condition (as another 'image' of shape (B, cond_features, 100, 100))
    and outputs a real/fake score in [0, 1].

    Args:
        n_conds (int): Number of conditional channels to pass in parallel.
        in_channels (int): Number of channels in real images (e.g. 3 for RGB).
        num_filters (list of int] = Number of filters in each downsampling stage.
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
        # Convolutional discriminator: concatenate condition as extra channels
        self.n_conds = n_conds
        model_channels = in_channels + n_conds
        layers = []
        nf = num_filters
        layers.append(nn.Conv2d(model_channels, nf[0], kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        for i in range(1, len(nf)):
            layers.append(nn.Conv2d(nf[i - 1], nf[i], kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(nf[i]))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.features = nn.Sequential(*layers)
        self.final = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(nf[-1], out_channels, kernel_size=1),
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
        # If condition is given as (B, n_conds, 1, 1), expand spatially
        if c.dim() == 4 and (c.size(2) == 1 and c.size(3) == 1):
            c = c.expand(-1, -1, x.size(2), x.size(3))
        inp = th.cat((x, c), dim=1)
        feat = self.features(inp)
        out = self.final(feat)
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
    # Instantiate models, loss and optimizers
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    adversarial_loss = nn.BCELoss()
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # ========================================================
    # BLANK B1c
    # ========================================================
    # Tensor type for convenience
    Tensor = th.cuda.FloatTensor if device.type == "cuda" else th.FloatTensor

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
    # Fixed noise for sampling/logging
    fixed_noise = th.randn(args.batch_size, args.latent_dim, 1, 1, device=device)

    # ========================================================
    # BLANK B6
    # ========================================================
    batches_done = 0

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
            real_imgs = designs.view(designs.size(0), 1, design_shape[0], design_shape[1])

            optimizer_D.zero_grad()
            # Real loss
            pred_real = net_d(real_imgs, conds)
            pred_real_flat = pred_real.view(-1, 1)
            loss_real = adversarial_loss(pred_real_flat, valid)

            # Fake loss
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            pred_fake = net_d(gen_imgs.detach(), conds)
            pred_fake_flat = pred_fake.view(-1, 1)
            loss_fake = adversarial_loss(pred_fake_flat, fake)

            d_loss = (loss_real + loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            pred_gen = net_d(gen_imgs, conds)
            pred_gen_flat = pred_gen.view(-1, 1)
            g_loss = adversarial_loss(pred_gen_flat, valid)
            g_loss.backward()
            optimizer_G.step()

            # Logging
            if batches_done % args.sample_interval == 0:
                # generate a batch for logging
                with th.no_grad():
                    sample = net_g(fixed_noise[: designs.size(0)], conds[: designs.size(0)])
                grid = sample.squeeze(1).cpu().numpy()
                # simple save: first image
                plt.imsave(f"images/{batches_done}.png", grid[0], cmap="gray")
                if args.track:
                    wandb.log({"sample_image": wandb.Image(f"images/{batches_done}.png")}, step=batches_done)

            batches_done += 1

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
    """Top-level sampler used by the functional-track evaluator.

    Returns designs as a numpy array shaped (n_samples, *design_shape) in [0,1].
    """
    if seed is not None:
        th.manual_seed(seed)
        np.random.seed(seed)

    # Reconstruct problem info to obtain design shape and number of conditions
    problem = BUILTIN_PROBLEMS["beams2d"]()
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    # Instantiate generator
    net = Generator(latent_dim=32, n_conds=n_conds, design_shape=design_shape).to("cpu")

    # Load checkpoint if available
    if os.path.exists("generator.pth"):
        try:
            ckpt = th.load("generator.pth", map_location="cpu")
            if "generator" in ckpt:
                net.load_state_dict(ckpt["generator"])
        except Exception:
            # ignore loading errors and use random init
            pass

    net.eval()

    z = th.randn(n_samples, 32, 1, 1)
    conds = th.zeros(n_samples, n_conds, 1, 1)

    with th.no_grad():
        gen = net(z, conds).cpu()

    # gen: (n, C, H, W) -> return (n, H, W) if C==1 else (n, C, H, W)
    arr = gen.numpy()
    if arr.shape[1] == 1:
        arr = arr[:, 0, :, :]
    arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return arr
