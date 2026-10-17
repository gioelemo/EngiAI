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
        # We'll project the concatenated latent+cond vector into a small spatial
        # feature map and then progressively upsample to the desired 100x100 size.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        in_dim = latent_dim + n_conds
        # project to features
        self.project = nn.Sequential(
            nn.Linear(in_dim, num_filters[0] * 7 * 7),
            nn.BatchNorm1d(num_filters[0] * 7 * 7),
            nn.ReLU(True),
        )

        # Upsampling blocks: each block upsamples by factor 2 then conv
        self.ups = nn.ModuleList([
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(num_filters[0] if i == 0 else num_filters[i-1], num_filters[i], kernel_size=3, padding=1),
                nn.BatchNorm2d(num_filters[i]),
                nn.ReLU(True),
            )
            for i in range(1, len(num_filters))
        ])

        # A final conv to reduce to smaller filters before final upsample
        self.mid_conv = nn.Sequential(
            nn.Conv2d(num_filters[-1], 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
        )

        # Final conv to produce single channel followed by upsampling to exact size
        self.final_conv = nn.Sequential(
            nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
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
        # Flatten spatial dims of z and c and concatenate
        bz = z.shape[0]
        # handle cases where c might be provided as (B, n_conds) as well
        if c.ndim == 2:
            c_in = c
        else:
            c_in = c.reshape(bz, self.n_conds)
        z_in = z.reshape(bz, self.latent_dim)
        x = th.cat([z_in, c_in], dim=1)
        # Project to feature map
        x = self.project(x)
        x = x.view(bz, -1, 7, 7)

        # Upsample through blocks
        for up in self.ups:
            x = up(x)

        x = self.mid_conv(x)

        # Upsample to exact design size
        x = th.nn.functional.interpolate(x, size=self.design_shape, mode='bilinear', align_corners=False)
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
        self.n_conds = n_conds
        in_ch = in_channels + n_conds
        layers = []
        prev = in_ch
        for nf in num_filters:
            layers.append(nn.Conv2d(prev, nf, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(nf))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            prev = nf
        self.conv = nn.Sequential(*layers)
        # After downsampling several times, pool to 1x1 and linear to out
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(prev * 1 * 1, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, out_channels),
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
        # Ensure condition has spatial dims matching x
        if c.ndim == 2:
            # shape (B, n_conds) -> expand
            c_sp = c.reshape(c.shape[0], self.n_conds, 1, 1).expand(-1, -1, x.shape[2], x.shape[3])
        elif c.ndim == 4 and (c.shape[2] == 1 and c.shape[3] == 1):
            c_sp = c.expand(-1, -1, x.shape[2], x.shape[3])
        else:
            c_sp = c
        inp = th.cat([x, c_sp], dim=1)
        features = self.conv(inp)
        pooled = self.pool(features)
        out = self.fc(pooled)
        # reshape to (B, out_channels, 1, 1) for compatibility
        out = out.view(out.shape[0], out.shape[1], 1, 1)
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

    # Loss function
    crit_adv = th.nn.BCELoss()

    # Initialize generator and discriminator
    net_g = NetG(latent_dim=args.latent_dim, n_conds=n_conds, design_shape=design_shape)
    net_d = NetD(n_conds)

    net_g.to(device)
    net_d.to(device)
    crit_adv.to(device)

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

    # Optimizers
    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    @th.no_grad()
    def draw_batch(n_designs: int) -> tuple[th.Tensor, th.Tensor]:
        """Samples n_designs from the generator."""
        # Sample noise
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)

        linspaces = [
            th.linspace(conds[:, i].min(), conds[:, i].max(), n_designs, device=device) for i in range(conds.shape[1])
        ]

        desired_conds = th.stack(linspaces, dim=1)
        gen_imgs = net_g(z, desired_conds.reshape(-1, conds.shape[1], 1, 1))
        return desired_conds, gen_imgs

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

            # -----------------
            #  Train Generator
            # min log(1 - D(G(z))) <==> max log(D(G(z)))
            # -----------------
            opt_g.zero_grad()

            # Sample noise as generator input
            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device, dtype=th.float)

            # Generate a batch of images
            gen_designs = net_g(z, conds)

            # Loss measures generator's ability to fool the discriminator
            g_loss = crit_adv(net_d(gen_designs, conds)[:, 0, 0], valid)

            g_loss.backward()
            opt_g.step()

            # ---------------------
            #  Train Discriminator
            # max log(D(real)) + log(1 - D(G(z)))
            # ---------------------
            opt_d.zero_grad()

            # Measure discriminator's ability to classify real from generated samples
            real_loss = crit_adv(
                net_d(designs.reshape(-1, 1, design_shape[0], design_shape[1]), conds)[:, 0, 0], valid
            )
            fake_loss = crit_adv(net_d(gen_designs.detach(), conds)[:, 0, 0], fake)
            d_loss = (real_loss + fake_loss) / 2

            d_loss.backward()
            opt_d.step()

            # ----------
            #  Logging
            # ----------
            if args.track:
                batches_done = epoch * len(loader) + i
                wandb.log(
                    {
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                        "epoch": epoch,
                        "batch": batches_done,
                    }
                )
                print(
                    f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(loader)}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]"
                )

                # This saves a grid image of 25 generated designs every sample_interval
                if batches_done % args.sample_interval == 0:
                    # Extract 25 designs
                    desired_conds, designs = draw_batch(25)
                    fig, axes = plt.subplots(5, 5, figsize=(12, 12))

                    # Flatten axes for easy indexing
                    axes = axes.flatten()

                    # Plot each tensor as a scatter plot
                    for j, tensor in enumerate(designs):
                        img = tensor.cpu().numpy().reshape(design_shape[0], design_shape[1])  # Extract x and y coordinates
                        dc = desired_conds[j].cpu()
                        axes[j].imshow(img)  # Scatter plot
                        title = [(problem.conditions_keys[i], f"{dc[i]:.2f}") for i in range(n_conds)]
                        title_string = "\n ".join(f"{condition}: {value}" for condition, value in title)
                        axes[j].title.set_text(title_string)  # Set title
                        axes[j].set_xticks([])  # Hide x ticks
                        axes[j].set_yticks([])  # Hide y ticks

                    plt.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    plt.savefig(img_fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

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
def sample(model, conditions_tensor, n_samples: int, latent_dim: int, design_shape: tuple, device: th.device):
    """Adapter used by the evaluation harness to sample designs from your Generator.

    Args:
        model: an instance of the trained Generator (torch.nn.Module).
        conditions_tensor: Tensor of conditions. Expected shape either (n_samples, n_conds)
            or (n_samples, n_conds, 1, 1). Will be converted appropriately.
        n_samples: number of designs to generate.
        latent_dim: latent dimensionality used by the model.
        design_shape: tuple (H, W) of output design.
        device: torch device to run on.

    Returns:
        Tensor of shape (n_samples, *design_shape) with values in [0, 1].
    """
    model.to(device)
    model.eval()
    # Prepare conditions
    conds = conditions_tensor
    if isinstance(conds, np.ndarray):
        conds = th.tensor(conds, dtype=th.float32, device=device)
    else:
        conds = conds.to(device=device, dtype=th.float32)

    if conds.ndim == 2:
        conds_in = conds.reshape(n_samples, conds.shape[1], 1, 1)
    elif conds.ndim == 4:
        # assume (n_samples, n_conds, 1, 1) or (n_samples, n_conds, H, W)
        if conds.shape[2] != 1 or conds.shape[3] != 1:
            # collapse spatial dims to 1x1 by global average
            conds_in = conds.mean(dim=[2, 3], keepdim=True)
        else:
            conds_in = conds
    else:
        raise ValueError("Unsupported conditions_tensor shape")

    # Sample latent noise
    z = th.randn((n_samples, latent_dim, 1, 1), device=device, dtype=th.float32)

    with th.no_grad():
        out = model(z, conds_in)
        # out shape: (n_samples, 1, H, W)
        if out.ndim == 4 and out.shape[1] == 1:
            out = out.squeeze(1)
        # Ensure correct shape
        out = th.nn.functional.interpolate(out.unsqueeze(1) if out.ndim == 3 else out, size=design_shape, mode='bilinear', align_corners=False)
        if out.ndim == 4 and out.shape[1] == 1:
            out = out.squeeze(1)
        out = out.clamp(0.0, 1.0)
        # Return (n_samples, H, W)
        return out
