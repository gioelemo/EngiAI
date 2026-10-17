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
    """Conditional GAN generator that outputs images shaped to design_shape.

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
        # Build a generator that adapts to the requested design_shape.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        # compute a small spatial map that we will upsample by 2 twice
        # so it must be design_shape // 4
        h, w = design_shape[0] // 4, design_shape[1] // 4
        in_dim = latent_dim + n_conds
        self.fc = nn.Linear(in_dim, 256 * h * w)

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # x2
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # x2 -> target
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Generator.

        Inputs:
            z: (B, z_dim, 1, 1) or (B, z_dim).
            c: (B, cond_features, 1, 1) or (B, cond_features).
        Output:
            out: (B, out_channels, H, W) where (H,W)==design_shape.
        """
        # ========================================================
        # BLANK B3.G.forward
        # ========================================================
        if z.dim() == 4:
            z = z.view(z.size(0), z.size(1))
        if c.dim() == 4:
            c = c.view(c.size(0), c.size(1))

        x = th.cat([z, c], dim=1)
        x = self.fc(x)
        h, w = self.design_shape[0] // 4, self.design_shape[1] // 4
        x = x.view(-1, 256, h, w)
        out = self.conv_blocks(x)
        # ensure exact spatial size (may differ by rounding); resize if necessary
        if out.size(2) != self.design_shape[0] or out.size(3) != self.design_shape[1]:
            out = th.nn.functional.interpolate(out, size=self.design_shape, mode='bilinear', align_corners=False)
        return out


class NetD(nn.Module):
    """Conditional GAN discriminator that takes design-shaped images.

    Plus a condition (as another 'image' of shape (B, cond_features, H, W))
    and outputs a real/fake score in logits.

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
        nc = in_channels + n_conds

        self.model = nn.Sequential(
            nn.Conv2d(nc, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, out_channels),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Discriminator.

        Inputs:
            x: (B, in_channels, H, W) - e.g. real or generated image
            c: (B, cond_features, 1, 1) or (B, cond_features, H, W) - condition
        Output:
            out: (B, out_channels).
        """
        # ========================================================
        # BLANK B3.D.forward
        # ========================================================
        # Ensure condition is spatial and matches x; interpolate if necessary
        if c.dim() == 2:
            c = c.view(c.size(0), c.size(1), 1, 1)
        if c.dim() == 3:
            c = c.view(c.size(0), c.size(1), 1, 1)

        if c.dim() == 4:
            if c.size(2) != x.size(2) or c.size(3) != x.size(3):
                c = th.nn.functional.interpolate(c, size=(x.size(2), x.size(3)), mode='nearest')
        else:
            # expand singleton spatial cond to match x
            c = c.expand(-1, -1, x.size(2), x.size(3))

        xin = th.cat([x, c], dim=1)
        features = self.model(xin)
        out = self.classifier(features)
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
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    def weights_init(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            try:
                nn.init.normal_(m.weight.data, 0.0, 0.02)
            except Exception:
                pass
        if hasattr(m, 'bias') and m.bias is not None:
            try:
                nn.init.constant_(m.bias.data, 0)
            except Exception:
                pass

    net_g.apply(weights_init)
    net_d.apply(weights_init)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # no-op placeholder preserved for structural parity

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
    adversarial_loss = nn.BCEWithLogitsLoss()

    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    fixed_z = th.randn((16, args.latent_dim), device=device)

    global_step = 0

    # ========================================================
    # BLANK B6
    # ========================================================
    def sample_and_log(epoch, batch_idx, gen_imgs):
        img = gen_imgs[0:1].detach().cpu().numpy()[0, 0]
        path = f"images/sample_epoch{epoch}_batch{batch_idx}.png"
        plt.imshow(img, cmap='gray')
        plt.axis('off')
        plt.savefig(path, bbox_inches='tight', pad_inches=0)
        plt.close()
        if args.track:
            wandb.log({"sample_image": wandb.Image(path)}, step=global_step)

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
            designs = designs.view(-1, 1, design_shape[0], design_shape[1]).to(device)
            conds = conds.to(device)
            conds_spatial = conds.expand(-1, -1, design_shape[0], design_shape[1])

            optimizer_D.zero_grad()

            real_preds = net_d(designs, conds_spatial)
            loss_real = adversarial_loss(real_preds.view(-1, 1), valid)

            z = th.randn((designs.size(0), args.latent_dim), device=device)
            gen_imgs = net_g(z, conds)

            fake_preds = net_d(gen_imgs.detach(), conds_spatial)
            loss_fake = adversarial_loss(fake_preds.view(-1, 1), fake)

            d_loss = (loss_real + loss_fake) * 0.5
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            optimizer_G.zero_grad()
            z = th.randn((designs.size(0), args.latent_dim), device=device)
            gen_imgs = net_g(z, conds)
            preds = net_d(gen_imgs, conds_spatial)
            g_loss = adversarial_loss(preds.view(-1, 1), valid)
            g_loss.backward()
            optimizer_G.step()

            # Logging
            global_step += 1
            if global_step % 50 == 0:
                msg = f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(loader)}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
                print(msg)
                if args.track:
                    wandb.log({"d_loss": d_loss.item(), "g_loss": g_loss.item()}, step=global_step)

            if i % args.sample_interval == 0:
                with th.no_grad():
                    sampled = net_g(fixed_z, th.zeros((fixed_z.size(0), n_conds), device=device))
                sample_and_log(epoch, i, sampled)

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
