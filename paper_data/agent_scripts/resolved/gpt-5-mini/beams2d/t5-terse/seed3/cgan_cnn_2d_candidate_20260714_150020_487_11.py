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
        # Project z+c into a small spatial grid then upsample to the design size
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        H, W = design_shape

        self.num_filters = num_filters
        # choose a projection size that scales to H,W with two upsample stages
        # ensure at least 4x4
        proj_h = max(4, H // 4)
        proj_w = max(4, W // 4)
        self.proj_size = (proj_h, proj_w)

        # fully connected projection
        self.fc = nn.Linear(latent_dim + n_conds, num_filters[0] * proj_h * proj_w)

        layers = []
        in_ch = num_filters[0]
        # upsample stages to reach target resolution
        # compute number of upsample steps needed from proj_size to H
        up_steps_h = int(round(np.log2(H / proj_h))) if H > proj_h else 0
        up_steps_w = int(round(np.log2(W / proj_w))) if W > proj_w else 0
        up_steps = max(up_steps_h, up_steps_w)
        # Use up_steps of bilinear upsample + conv to gradually increase resolution
        for idx in range(up_steps):
            out_ch = num_filters[min(1 + idx, len(num_filters) - 1)]
            layers.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(True))
            in_ch = out_ch
        # final convs
        for out_ch in num_filters[min(1 + up_steps, len(num_filters) - 1):]:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(True))
            in_ch = out_ch

        layers.append(nn.Conv2d(in_ch, out_channels, kernel_size=3, padding=1))
        layers.append(nn.Sigmoid())  # output in [0,1]

        self.model = nn.Sequential(*layers)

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
        x = th.cat([z_flat, c_flat], dim=1)
        x = self.fc(x)
        ph, pw = self.proj_size
        x = x.view(B, self.num_filters[0], ph, pw)
        out = self.model(x)
        # ensure output matches design shape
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
        self.n_conds = n_conds
        self.in_channels = in_channels
        self.num_filters = num_filters

        layers = []
        in_ch = in_channels + n_conds
        for out_ch in num_filters:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1))
            if out_ch != num_filters[0]:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_ch = out_ch

        self.conv_blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(num_filters[-1], out_channels)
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
        xc = th.cat([x, c], dim=1)
        features = self.conv_blocks(xc)
        pooled = self.pool(features).view(features.size(0), -1)
        logits = self.classifier(pooled)
        out = self.out_act(logits)
        return out.view(-1, 1)


# Provide a functional-sample adapter required by the functional eval harness.
def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    """Functional adapter to draw samples from a trained generator.

    Args:
        model: a Generator instance (NetG) already moved to device and with weights loaded.
        conditions_tensor: tensor-like of shape (n_samples, n_conds) or (n_conds,) or (k, n_conds)
        n_samples: number of designs to generate
        latent_dim: latent dimensionality
        design_shape: (H, W)
        device: torch.device

    Returns:
        designs: numpy array shape (n_samples, H, W) in [0,1]
    """
    model.to(device)
    model.eval()
    with th.no_grad():
        c = th.as_tensor(conditions_tensor)
        if c.dim() == 1:
            c = c.unsqueeze(0)
        # if first dim not equal n_samples, repeat as needed
        if c.size(0) != n_samples:
            repeat_times = int(np.ceil(n_samples / c.size(0)))
            c = c.repeat(repeat_times, 1)[:n_samples]
        # shape into (B, n_conds, 1, 1)
        c = c.view(n_samples, -1, 1, 1).to(device)
        z = th.randn(n_samples, latent_dim, 1, 1, device=device)
        gen = model(z, c)
        gen = gen.squeeze(1).cpu().numpy()
    return gen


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
    net_g = NetG(latent_dim=args.latent_dim, n_conds=n_conds, design_shape=design_shape).to(device)
    net_d = NetD(n_conds=n_conds, in_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))
    adversarial_loss = nn.BCELoss()
    adversarial_loss = adversarial_loss.to(device)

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
    # fixed noise for monitoring
    sample_z = th.randn(args.batch_size, args.latent_dim, 1, 1, device=device)

    def to_cond_small(c):
        # ensure shape (B, n_conds, 1, 1)
        return c.view(-1, n_conds, 1, 1)

    def to_cond_large(c):
        # expand to (B, n_conds, H, W)
        H, W = design_shape
        return c.repeat(1, 1, H, W)

    # ========================================================
    # BLANK B6
    # ========================================================
    net_g.train()
    net_d.train()

    # ensure models on device
    net_g.to(device)
    net_d.to(device)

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
            # prepare real images
            real_imgs = designs.view(-1, 1, *design_shape).to(device)

            # Generator update
            optimizer_G.zero_grad()
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            conds_small = conds.to(device)
            gen_imgs = net_g(z, conds_small)
            # discriminator on generated images
            validity = net_d(gen_imgs, to_cond_large(conds_small))
            # BCELoss expects (B,1)
            g_loss = adversarial_loss(validity.view(-1, 1), valid)
            g_loss.backward()
            optimizer_G.step()

            if args.track:
                step = epoch * len(loader) + i
                wandb.log({"g_loss": g_loss.item()}, step=step)

            # ========================================================
            # BLANK B7
            # ========================================================
            optimizer_D.zero_grad()
            # real loss
            real_pred = net_d(real_imgs, to_cond_large(conds_small))
            real_loss = adversarial_loss(real_pred.view(-1, 1), valid)
            # fake loss
            fake_pred = net_d(gen_imgs.detach(), to_cond_large(conds_small))
            fake_loss = adversarial_loss(fake_pred.view(-1, 1), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            if args.track:
                wandb.log({"d_loss": d_loss.item()}, step=step)

            # save sample images periodically
            if i % args.sample_interval == 0:
                n_show = min(4, gen_imgs.size(0))
                fig, axs = plt.subplots(1, n_show, figsize=(n_show * 2, 2))
                for k in range(n_show):
                    img = gen_imgs[k, 0].detach().cpu().numpy()
                    axs[k].imshow(img, cmap='gray')
                    axs[k].axis('off')
                fpath = f"images/epoch{epoch}_iter{i}.png"
                plt.savefig(fpath, bbox_inches='tight')
                plt.close(fig)
                if args.track:
                    wandb.log({"samples": [wandb.Image(fpath)]}, step=step)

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
