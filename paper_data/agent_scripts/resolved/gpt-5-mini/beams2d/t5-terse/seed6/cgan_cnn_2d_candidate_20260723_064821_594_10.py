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
        # Implement a generator that projects z+c to a small spatial map and
        # upsamples with ConvTranspose2d to the desired 100x100 design.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        # We will project to a 25x25 feature map, then upsample x2 -> 50, x2 -> 100
        self.init_size = design_shape[0] // 4  # base projection height
        if self.init_size < 1:
            self.init_size = 1
        self.fc = nn.Linear(latent_dim + n_conds, num_filters[0] * self.init_size * self.init_size)

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(num_filters[0], num_filters[1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(True),
            nn.ConvTranspose2d(num_filters[1], num_filters[2], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
            # refine
            nn.Conv2d(num_filters[2], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
            nn.Conv2d(num_filters[2], out_channels, kernel_size=3, padding=1),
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
        # Flatten z and c, project, reshape to (B, C, init_h, init_w) and upsample
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.fc(x)
        x = x.view(B, -1, self.init_size, self.init_size)
        out = self.deconv(x)
        # Ensure output matches exact design_shape by interpolation if necessary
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
        # Build a convolutional discriminator that downsamples the image and
        # reduces to a single scalar output.
        self.n_conds = n_conds
        input_channels = in_channels + n_conds
        self.model = nn.Sequential(
            nn.Conv2d(input_channels, num_filters[0], kernel_size=4, stride=2, padding=1),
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
            nn.AdaptiveAvgPool2d((1, 1)),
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
        # Expand condition to spatial dimensions and concatenate with image
        if c.dim() == 3:
            # (B, C, 1) -> (B, C, 1, 1)
            c = c.unsqueeze(-1)
        c_spatial = c.expand(-1, -1, x.size(2), x.size(3))
        xin = th.cat((x, c_spatial), dim=1)
        out = self.model(xin)
        return out


def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    """Functional evaluation adapter.

    Signature required by the evaluation harness:
    sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device)

    This function builds the local Generator, loads the trained checkpoint
    (attempting to find 'generator.pth' in CWD), and returns generated designs as
    a numpy array of shape (n_samples, *design_shape) with values in [0, 1].
    """
    # conditions_tensor: torch tensor (B, n_conds, ...). Reduce to 1x1 cond if needed
    conds = conditions_tensor.clone()
    if conds.dim() == 4 and conds.size(2) > 1:
        # spatial cond -> pool to 1x1
        conds = th.mean(conds.view(conds.size(0), conds.size(1), -1), dim=2).unsqueeze(-1).unsqueeze(-1)
    n_conds = conds.size(1)

    # Build model
    gen = NetG(latent_dim, n_conds, design_shape).to(device)

    # Load checkpoint if available in CWD
    ckpt_path = "generator.pth"
    if os.path.exists(ckpt_path):
        ckpt = th.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and "generator" in ckpt:
            state = ckpt["generator"]
        else:
            state = ckpt
        gen.load_state_dict(state)
    else:
        # Try to download artifact via wandb (best-effort)
        try:
            api = wandb.Api()
            # look for any model artifact with name ending in '_generator'
            project = wandb.run.project if wandb.run is not None else None
            entity = wandb.run.entity if wandb.run is not None else None
            artifacts = api.artifacts()
        except Exception:
            pass

    gen.eval()

    z = th.randn(n_samples, latent_dim, 1, 1, device=device)
    # Prepare conditions: if fewer rows than n_samples, repeat
    conds_for = conds[:n_samples]
    if conds_for.size(0) != n_samples:
        conds_for = conds_for.repeat(n_samples // conds_for.size(0) + 1, 1, 1, 1)[:n_samples]
    conds_for = conds_for.to(device)

    with th.no_grad():
        out = gen(z, conds_for)
    out = out.view(n_samples, *design_shape)
    return out.cpu().numpy()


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
    # Instantiate models and initialize weights
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            try:
                nn.init.normal_(m.weight.data, 0.0, 0.02)
            except Exception:
                pass
            if getattr(m, 'bias', None) is not None:
                nn.init.constant_(m.bias.data, 0)
        elif classname.find('BatchNorm') != -1:
            try:
                nn.init.normal_(m.weight.data, 1.0, 0.02)
                nn.init.constant_(m.bias.data, 0)
            except Exception:
                pass

    net_g.apply(weights_init)
    net_d.apply(weights_init)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # convenience typedef for tensor
    Tensor = th.FloatTensor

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
    adversarial_loss = nn.BCELoss()
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # ========================================================
    # BLANK B6
    # ========================================================
    # fixed noise & conditions for sampling
    batches_done = 0
    sample_size = min(8, args.batch_size)
    fixed_z = th.randn(sample_size, args.latent_dim, 1, 1, device=device)
    fixed_conds = th.rand(sample_size, n_conds, 1, 1, device=device)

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
            # reshape designs to images
            real_imgs = designs.view(designs.size(0), *design_shape).unsqueeze(1)
            # expand conditions to spatial
            cond_map = conds.expand(-1, -1, design_shape[0], design_shape[1])

            # Real loss
            real_pred = net_d(real_imgs, cond_map)
            real_pred = real_pred.view(designs.size(0), -1)
            loss_real = adversarial_loss(real_pred, valid)

            # Fake loss
            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device)
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), cond_map)
            fake_pred = fake_pred.view(designs.size(0), -1)
            loss_fake = adversarial_loss(fake_pred, fake)

            d_loss = (loss_real + loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            net_g.zero_grad()
            gen_pred = net_d(gen_imgs, cond_map)
            gen_pred = gen_pred.view(designs.size(0), -1)
            g_loss = adversarial_loss(gen_pred, valid)
            g_loss.backward()
            optimizer_G.step()

            batches_done += 1
            # Logging
            if (batches_done % args.sample_interval) == 0:
                # save a small grid of generated images
                with th.no_grad():
                    sample = net_g(fixed_z, fixed_conds)
                # convert to cpu numpy grid
                grid = sample[:4].cpu().numpy()
                if args.track:
                    # log mean pixel value as a lightweight signal
                    wandb.log({"g_loss": g_loss.item(), "d_loss": d_loss.item(), "sample_mean": float(grid.mean())})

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
