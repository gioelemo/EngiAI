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
    """Conditional GAN generator that outputs images of design_shape.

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
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        # choose initial spatial size
        self.init_h = max(4, design_shape[0] // 2)
        self.init_w = max(4, design_shape[1] // 4)
        in_ch = latent_dim + n_conds
        self.in_ch = in_ch
        mid_ch = num_filters[0]

        # Use ConvTranspose to project (B, in_ch, 1,1) -> (B, mid_ch, init_h, init_w)
        # Kernel size equals target spatial size to expand 1x1 to init_h x init_w
        self.project = nn.Sequential(
            nn.ConvTranspose2d(in_ch, mid_ch, kernel_size=(self.init_h, self.init_w), stride=1, padding=0),
            nn.ReLU(inplace=True),
        )

        # Convolutional processing
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(mid_ch, num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(inplace=True),
        )

        # Upsampler to reach target design resolution
        self.upsample = nn.Upsample(size=(design_shape[0], design_shape[1]), mode="bilinear", align_corners=False)

        self.final = nn.Sequential(
            nn.Conv2d(num_filters[2], 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Generator.

        Inputs:
            z: (B, z_dim, 1, 1).
            c: (B, cond_features, 1, 1).
        Output:
            out: (B, out_channels, H, W).
        """
        # ========================================================
        # BLANK B3.G.forward
        # ========================================================
        # Concatenate noise and conditions on channel dim
        x = th.cat((z, c), dim=1)
        B = x.size(0)
        # Adapt channel count if necessary to match initialized projector
        if x.size(1) != self.in_ch:
            if x.size(1) > self.in_ch:
                x = x[:, : self.in_ch, :, :]
            else:
                pad = x.new_zeros((B, self.in_ch - x.size(1), 1, 1))
                x = th.cat((x, pad), dim=1)
        feat = self.project(x)
        feat = self.conv_blocks(feat)
        up = self.upsample(feat)
        out = self.final(up)
        return out


class NetD(nn.Module):
    """Conditional GAN discriminator that takes images of design_shape.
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
        self.model = nn.Sequential(
            nn.Conv2d(in_ch, num_filters[0], kernel_size=4, stride=2, padding=1),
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
            nn.Flatten(),
            nn.Linear(num_filters[3], out_channels),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Discriminator.

        Inputs:
            x: (B, in_channels, H, W) - e.g. real or generated image
            c: (B, cond_features, H, W) - condition image
        Output:
            out: (B, out_channels, 1, 1).
        """
        # ========================================================
        # BLANK B3.D.forward
        # ========================================================
        # Ensure condition has spatial dims
        if c.dim() == 2:
            c = c.unsqueeze(-1).unsqueeze(-1)
        if c.shape[-2:] != x.shape[-2:]:
            c = th.nn.functional.interpolate(c, size=x.shape[-2:], mode="nearest")
        inp = th.cat((x, c), dim=1)
        out = self.model(inp)
        return out.view(-1, out.size(-1), 1, 1)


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
# Use canonical algorithm stem so evaluate_model can locate artifacts.
# Name the class as before and export Generator alias.
Generator = NetG
# ========================================================
# BLANK B9.sample
# ========================================================

def sample(model, conditions_tensor: th.Tensor, n_samples: int, latent_dim: int, design_shape: tuple, device: th.device):
    """Functional sampler adapter used by the evaluation harness.

    Args:
        model: Either the Generator class or an instantiated Generator nn.Module.
        conditions_tensor: tensor of shape (n_conds,) or (1, n_conds) giving the conditioning values.
        n_samples: number of designs to generate.
        latent_dim: latent dimensionality expected by the Generator.
        design_shape: tuple (H, W) of design shape.
        device: torch device to run generation on.

    Returns:
        designs: Tensor of shape (n_samples, H, W) with values in [0,1].
    """
    cond = conditions_tensor.squeeze()
    if cond.dim() == 0:
        cond = cond.unsqueeze(0)
    n_conds = cond.numel()

    if isinstance(model, type):
        gen = model(latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape).to(device)
        gen_latent = latent_dim
    else:
        gen = model
        gen.to(device)
        gen_latent = getattr(gen, "latent_dim", latent_dim)
    gen.eval()

    z = th.randn((n_samples, gen_latent, 1, 1), device=device, dtype=th.float)
    conds = cond.reshape(1, n_conds, 1, 1).expand(n_samples, -1, 1, 1).to(device)

    with th.no_grad():
        # Ensure generator can accept z with possibly different channel size by adjusting
        if hasattr(gen, "in_ch") and z.size(1) != gen.in_ch:
            if z.size(1) > gen.in_ch:
                z = z[:, : gen.in_ch, :, :]
            else:
                pad = z.new_zeros((n_samples, gen.in_ch - z.size(1), 1, 1))
                z = th.cat((z, pad), dim=1)
        out = gen(z, conds)
        if out.dim() == 4 and out.size(1) == 1:
            designs = out.squeeze(1)
        else:
            designs = out.view(n_samples, *design_shape)
        designs = th.clamp(designs, 0.0, 1.0).cpu()
    return designs
