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
        # Implement a small decoder: project (z+c) to a low-res feature map
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        in_ch = latent_dim + n_conds
        self.project = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch, num_filters[0] * 8 * 8),
            nn.BatchNorm1d(num_filters[0] * 8 * 8),
            nn.ReLU(True),
        )
        # Upsampling stages: upsample by 2 four times: 8->16->32->64->128
        layers = []
        prev = num_filters[0]
        for nf in num_filters[1:]:
            layers += [
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(prev, nf, kernel_size=3, padding=1),
                nn.BatchNorm2d(nf),
                nn.ReLU(True),
            ]
            prev = nf
        # additional upsample to get higher resolution
        layers += [
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(prev, prev // 2 if prev // 2 >= out_channels else out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(prev // 2 if prev // 2 >= out_channels else out_channels),
            nn.ReLU(True),
        ]
        self.upsampler = nn.Sequential(*layers)
        # final conv to out_channels
        self.final_conv = nn.Conv2d(prev // 2 if prev // 2 >= out_channels else out_channels, out_channels, kernel_size=3, padding=1)
        self.output_activation = nn.Sigmoid()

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
        # Concatenate noise and conditioning and project
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat([z_flat, c_flat], dim=1)
        x = self.project(x)
        x = x.view(B, -1, 8, 8)
        x = self.upsampler(x)
        x = self.final_conv(x)
        # Interpolate to target design shape
        x = nn.functional.interpolate(x, size=self.design_shape, mode='bilinear', align_corners=False)
        out = self.output_activation(x)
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
        # Build a CNN that downsamples the image and condition jointly
        self.n_conds = n_conds
        input_ch = in_channels + n_conds
        layers = []
        prev = input_ch
        for nf in num_filters:
            layers += [
                nn.Conv2d(prev, nf, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(nf),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            prev = nf
        self.features = nn.Sequential(*layers)
        # final conv to single output: use 1x1 conv after pooling to avoid small spatial dims
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.final = nn.Conv2d(prev, out_channels, kernel_size=1)
        self.output_activation = nn.Sigmoid()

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
        # Concatenate image and condition along channel dim
        # Ensure condition has same spatial dims as x
        if c.dim() == 4 and c.shape[2] == x.shape[2] and c.shape[3] == x.shape[3]:
            cond_img = c
        else:
            cond_img = c.expand(-1, -1, x.shape[2], x.shape[3])
        inp = th.cat([x, cond_img], dim=1)
        features = self.features(inp)
        pooled = self.pool(features)
        out = self.final(pooled)
        out = self.output_activation(out)
        # ensure shape (B, out_channels, 1, 1)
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
    # Instantiate models and optimizers
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # Loss and optimizers
    adversarial_loss = nn.BCELoss()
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
    fixed_noise = th.randn(args.batch_size, args.latent_dim, 1, 1, device=device)

    # ========================================================
    # BLANK B6
    # ========================================================
    # bookkeeping
    g_loss = th.tensor(0.0)
    d_loss = th.tensor(0.0)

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
            real_imgs = designs.view(-1, 1, *design_shape).to(device)
            # Real loss
            optimizer_D.zero_grad()
            real_pred = net_d(real_imgs, conds)
            real_pred = real_pred.view(-1, 1)
            real_loss = adversarial_loss(real_pred, valid)
            # Fake loss
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), conds)
            fake_pred = fake_pred.view(-1, 1)
            fake_loss = adversarial_loss(fake_pred, fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            gen_pred = net_d(gen_imgs, conds)
            gen_pred = gen_pred.view(-1, 1)
            g_loss = adversarial_loss(gen_pred, valid)
            g_loss.backward()
            optimizer_G.step()

            # Logging and sample saving
            if i % args.sample_interval == 0:
                # save a grid of generated images
                with th.no_grad():
                    sample_imgs = net_g(fixed_noise[: designs.size(0)], conds[: designs.size(0)])
                # convert to numpy grid and save
                grid = th.cat([sample_imgs[i] for i in range(min(4, sample_imgs.size(0)))], dim=2) if sample_imgs.size(0) >= 1 else sample_imgs
                # save a small image for visual inspection
                img = sample_imgs[0, 0].cpu().numpy()
                plt.imsave(f"images/epoch{epoch}_iter{i}.png", img, cmap='gray')
                if args.track:
                    wandb.log({"g_loss": g_loss.item(), "d_loss": d_loss.item(), "example_image": wandb.Image(img)}, step=epoch * len(loader) + i)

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

def sample(n_samples: int, conditions=None, seed: int | None = None) -> np.ndarray:
    """Top-level sampling adapter used by the functional evaluation.

    Args:
        n_samples: number of designs to produce
        conditions: optional array/tensor of conditions with shape (n_samples, n_conds)
        seed: optional RNG seed

    Returns:
        designs: numpy array of shape (n_samples, *design_shape) in [0,1]
    """
    if seed is not None:
        th.manual_seed(seed)
        np.random.seed(seed)
    # instantiate problem to get design_shape and n_conds
    problem = BUILTIN_PROBLEMS["beams2d"]()
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    net = Generator(32, n_conds, design_shape).to(device)
    # try to load local checkpoint if present
    if os.path.exists("generator.pth"):
        try:
            ckpt = th.load("generator.pth", map_location=device)
            if "generator" in ckpt:
                net.load_state_dict(ckpt["generator"])
            else:
                net.load_state_dict(ckpt)
        except Exception:
            # ignore loading errors and proceed with random init
            pass
    net.eval()

    # Prepare conditions
    if conditions is None:
        # sample zeros
        conds = th.zeros((n_samples, n_conds, 1, 1), dtype=th.float32, device=device)
    else:
        arr = conditions
        if isinstance(arr, np.ndarray):
            arr = th.from_numpy(arr)
        # expect shape (n_samples, n_conds) or (n_samples, n_conds, 1, 1)
        if arr.dim() == 2:
            conds = arr.to(device).float().unsqueeze(-1).unsqueeze(-1)
        elif arr.dim() == 4:
            conds = arr.to(device).float()
        else:
            conds = arr.to(device).float()
            conds = conds.view(n_samples, n_conds, 1, 1)

    z = th.randn(n_samples, 32, 1, 1, device=device)
    with th.no_grad():
        out = net(z, conds).cpu().numpy()
    # out shape (n_samples, 1, H, W) -> squeeze channel
    out = out.reshape(n_samples, *design_shape)
    out = np.clip(out, 0.0, 1.0)
    return out
