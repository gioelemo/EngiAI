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
        # Implement a generator that projects the latent+cond vector into a
        # small spatial map (25x25) and upsamples twice to reach 100x100.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        input_dim = latent_dim + n_conds
        hidden_channels = num_filters[0]
        self.project = nn.Sequential(
            nn.Linear(input_dim, hidden_channels * 25 * 25),
            nn.BatchNorm1d(hidden_channels * 25 * 25),
            nn.ReLU(True),
        )

        # conv blocks after reshape (B, hidden_channels, 25,25)
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(hidden_channels, num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),  # 25 -> 50

            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),  # 50 -> 100

            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[3]),
            nn.ReLU(True),

            nn.Conv2d(num_filters[3], out_channels, kernel_size=3, padding=1),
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
        # Flatten z and c, project and reshape, then run conv blocks.
        b = z.size(0)
        z_flat = z.view(b, -1)
        c_flat = c.view(b, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.project(x)
        x = x.view(b, -1, 25, 25)
        out = self.conv_blocks(x)
        # ensure output spatial size matches design_shape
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
        # Build a ConvNet that ingests image + condition channels and down-samples
        # to a small spatial map, followed by global pooling and a final linear.
        self.n_conds = n_conds
        self.in_channels = in_channels
        total_in = in_channels + n_conds

        layers = []
        in_ch = total_in
        for nf in num_filters:
            layers += [
                nn.Conv2d(in_ch, nf, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(nf),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            in_ch = nf
        self.conv = nn.Sequential(*layers)
        # after conv, spatial size reduced; use adaptive pool + final conv
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.final = nn.Sequential(nn.Conv2d(in_ch, out_channels, kernel_size=1), nn.Sigmoid())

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
        # Concatenate condition as additional channels and run conv.
        if c.dim() == 4 and c.size(2) == 1 and c.size(3) == 1:
            # expand singleton spatial dims
            c = c.expand(-1, -1, x.size(2), x.size(3))
        x_in = th.cat((x, c), dim=1)
        h = self.conv(x_in)
        h = self.pool(h)
        out = self.final(h)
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
    net_g = NetG(args.latent_dim, n_conds, design_shape)
    net_d = NetD(n_conds, in_channels=1)
    net_g.to(device)
    net_d.to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # Small informational print
    print(f"Using device: {device}. Generator params: {sum(p.numel() for p in net_g.parameters())}, Discriminator params: {sum(p.numel() for p in net_d.parameters())}")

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
    # Loss and optimizers
    adversarial_loss = nn.BCELoss()
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # ========================================================
    # BLANK B6
    # ========================================================
    # Fixed noise and conditions for monitoring
    fixed_noise = th.randn(8, args.latent_dim, 1, 1, device=device)
    # take first 8 condition vectors from the dataset
    cond_tensors = training_ds.tensors[1:]
    fixed_conds = th.stack([t[:8] for t in cond_tensors], dim=1).reshape(8, n_conds, 1, 1).to(device)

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
            real_imgs = designs.view(designs.size(0), 1, design_shape[0], design_shape[1]).to(device)
            # expand conds to image spatial size for discriminator
            conds_img = conds.expand(-1, -1, design_shape[0], design_shape[1])

            optimizer_D.zero_grad()
            # Real loss
            pred_real = net_d(real_imgs, conds_img)
            d_real_loss = adversarial_loss(pred_real, valid)

            # Fake loss
            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device)
            gen_imgs = net_g(z, conds)
            pred_fake = net_d(gen_imgs.detach(), conds_img)
            d_fake_loss = adversarial_loss(pred_fake, fake)

            d_loss = (d_real_loss + d_fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            # generate new batch of noise
            z2 = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device)
            gen_imgs2 = net_g(z2, conds)
            pred_gen = net_d(gen_imgs2, conds_img)
            g_loss = adversarial_loss(pred_gen, valid)
            g_loss.backward()
            optimizer_G.step()

            # Logging
            if i % 50 == 0:
                msg = f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(loader)}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
                print(msg)
                if args.track:
                    wandb.log({"d_loss": d_loss.item(), "g_loss": g_loss.item(), "epoch": epoch})

            # sample images at intervals
            batches_done = epoch * len(loader) + i
            if batches_done % args.sample_interval == 0:
                with th.no_grad():
                    sample_imgs = net_g(fixed_noise, fixed_conds).cpu()
                # save first image grid
                try:
                    from torchvision.utils import make_grid

                    grid = make_grid(sample_imgs, nrow=4, normalize=True)
                    npimg = grid.numpy()
                    plt.imsave(f"images/{batches_done}.png", np.transpose(npimg, (1, 2, 0)))
                    if args.track:
                        wandb.log({"samples": [wandb.Image(f"images/{batches_done}.png")]})
                except Exception:
                    pass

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


# Provide a functional sampling adapter so the evaluation harness can use the trained checkpoint
def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    """Functional adapter required by the functional eval harness.

    Args:
        model: the instantiated generator with weights already loaded
        conditions_tensor: tensor of candidate conditions (M, cond_features, 1, 1)
        n_samples: number of designs to generate in total
        latent_dim: latent dimensionality (int)
        design_shape: tuple (H, W)
        device: torch device

    Returns:
        Tensor of generated designs, shape (n_samples, H, W) or (n_samples, C, H, W)
    """
    model = model.to(device)
    model.eval()
    with th.no_grad():
        conds = conditions_tensor
        if conds.ndim == 3:
            # (M, cond_features, 1) -> (M, cond_features, 1, 1)
            conds = conds.unsqueeze(-1)
        M = conds.size(0)
        # choose random condition index for each sample
        idx = th.randint(0, M, (n_samples,), device=device)
        chosen = conds[idx].to(device)
        z = th.randn(n_samples, latent_dim, 1, 1, device=device)
        gen = model(z, chosen)
        # If single-channel, squeeze the channel dim to return (N, H, W)
        if gen.ndim == 4 and gen.size(1) == 1:
            gen = gen.squeeze(1)
        return gen.cpu()


# Eval companions import ``Generator`` by name; keep this alias at module top level.
Generator = NetG
