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
        # We'll map the latent vector and condition to a small feature map and
        # then upsample/interpolate to the desired design_shape.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape

        hidden_dim = 128
        # Fully connected to a small spatial grid
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(latent_dim + n_conds, hidden_dim * 8 * 8),
            nn.ReLU(True),
        )

        # Small convolutional backbone to process the coarse feature map
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(True),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim // 2),
            nn.ReLU(True),
            nn.Conv2d(hidden_dim // 2, hidden_dim // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim // 4),
            nn.ReLU(True),
        )

        # Final conv to output channels
        self.to_img = nn.Sequential(
            nn.Conv2d(hidden_dim // 4, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),  # designs are in [0,1]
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
        # Squeeze the 1x1 dims and concatenate z and condition as vectors
        B = z.size(0)
        z_vec = z.view(B, -1)
        c_vec = c.view(B, -1)
        x = th.cat((z_vec, c_vec), dim=1)
        x = self.fc(x)
        x = x.view(B, -1, 8, 8)  # (B, hidden_dim, 8, 8)
        x = self.conv_blocks(x)
        # Upsample to desired design shape
        x = nn.functional.interpolate(x, size=self.design_shape, mode="bilinear", align_corners=False)
        out = self.to_img(x)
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
        # We'll concatenate the condition as additional channels and apply
        # a small convnet with progressive downsampling.
        self.n_conds = n_conds
        input_ch = in_channels + n_conds

        self.model = nn.Sequential(
            nn.Conv2d(input_ch, 32, kernel_size=4, stride=2, padding=1),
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
            # reduce to a single score
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, out_channels),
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
        # Ensure condition has spatial dimensions matching x
        if c.dim() == 4 and c.size(2) == x.size(2) and c.size(3) == x.size(3):
            c_spatial = c
        else:
            # c is likely (B, n_conds, 1, 1) - expand to spatial
            c_spatial = c.repeat(1, 1, x.size(2), x.size(3))
        inp = th.cat((x, c_spatial), dim=1)
        features = self.model(inp)
        out = self.classifier(features)
        # classifier returns shape (B, out_channels)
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
    # Instantiate networks and move to device
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # Initialize weights
    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1 or classname.find('Linear') != -1:
            try:
                nn.init.normal_(m.weight.data, 0.0, 0.02)
            except Exception:
                pass
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0)

    net_g.apply(weights_init)
    net_d.apply(weights_init)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # Loss function
    adversarial_loss = nn.BCELoss()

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
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # ========================================================
    # BLANK B6
    # ========================================================
    # Fixed noise for sampling
    fixed_noise = th.randn(8, args.latent_dim, 1, 1, device=device)
    fixed_conds = th.zeros(8, n_conds, 1, 1, device=device)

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
            # Move inputs to device and shape correctly
            designs = designs.view(-1, 1, design_shape[0], design_shape[1]).to(device)
            conds = conds.to(device)

            # -----------------
            #  Train Discriminator
            # -----------------
            optimizer_D.zero_grad()

            # Real loss
            real_pred = net_d(designs, conds)
            # ensure shape
            real_pred = real_pred.view(-1, 1)
            loss_real = adversarial_loss(real_pred, valid)

            # Fake loss
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), conds)
            fake_pred = fake_pred.view(-1, 1)
            loss_fake = adversarial_loss(fake_pred, fake)

            # Total discriminator loss
            d_loss = (loss_real + loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_G.zero_grad()
            gen_pred = net_d(gen_imgs, conds)
            gen_pred = gen_pred.view(-1, 1)
            g_loss = adversarial_loss(gen_pred, valid)
            g_loss.backward()
            optimizer_G.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Logging and sample saving
            if i % args.sample_interval == 0:
                # save a small grid of samples
                nvis = min(8, gen_imgs.size(0))
                vis = gen_imgs[:nvis].detach().cpu().numpy()
                # vis shape (nvis, 1, H, W) -> (nvis, H, W)
                vis = vis.squeeze(1)
                fig, axes = plt.subplots(1, nvis, figsize=(nvis * 2, 2))
                for k in range(nvis):
                    ax = axes[k] if nvis > 1 else axes
                    ax.imshow(vis[k], cmap='gray')
                    ax.axis('off')
                fname = f"images/epoch{epoch}_batch{i}.png"
                plt.savefig(fname, bbox_inches='tight')
                plt.close(fig)
                if args.track:
                    wandb.log({
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                        "samples": [wandb.Image(fname)],
                        "epoch": epoch,
                        "batch": i,
                    })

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


def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    """Functional evaluation adapter.

    Generates exactly `n_samples` samples using the provided pool of
    condition vectors. The evaluation harness expects a return shape of
    (n_samples, H, W).

    Args:
        model: ignored (keeps the signature expected by the eval harness).
        conditions_tensor: Tensor of shape (M, n_conds) or (M, n_conds, 1, 1).
        n_samples: number of samples to draw in total.
        latent_dim: latent dimensionality.
        design_shape: tuple (H, W).
        device: torch device.

    Returns:
        numpy array of shape (n_samples, H, W) with values in [0,1].
    """
    dev = th.device(device) if isinstance(device, (str,)) else device
    conds = conditions_tensor
    if conds.dim() == 2:
        M, n_conds = conds.shape
    elif conds.dim() == 4:
        M = conds.size(0)
        n_conds = conds.size(1)
        conds = conds.view(M, n_conds)
    else:
        raise ValueError("Unexpected conditions_tensor shape")

    net = NetG(latent_dim, n_conds, tuple(design_shape)).to(dev)
    # Try to load a local checkpoint file created by the training run
    if os.path.exists("generator.pth"):
        ckpt = th.load("generator.pth", map_location=dev)
        if isinstance(ckpt, dict) and "generator" in ckpt:
            net.load_state_dict(ckpt["generator"])
        else:
            net.load_state_dict(ckpt)
    net.eval()

    outs = []
    with th.no_grad():
        for i in range(n_samples):
            idx = int(th.randint(0, M, (1,)).item())
            c = conds[idx : idx + 1].to(dev)
            c = c.view(1, n_conds, 1, 1)
            z = th.randn(1, latent_dim, 1, 1, device=dev)
            img = net(z, c)
            img = img.squeeze(0).squeeze(0).cpu()
            outs.append(img)
    out_tensor = th.stack(outs, dim=0)
    return out_tensor.numpy()
