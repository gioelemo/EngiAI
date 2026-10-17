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
    """Conditional GAN generator that outputs images with design_shape.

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
        # We'll take the flattened latent + condition vector, project to a small
        # feature map and upsample to the desired design_shape.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        in_dim = latent_dim + n_conds
        # project to (C, H, W) with small spatial size then upsample to design_shape
        proj_c = 256
        proj_h = 4
        proj_w = 4
        self.fc = nn.Sequential(
            nn.Linear(in_dim, proj_c * proj_h * proj_w),
            nn.ReLU(True),
            nn.BatchNorm1d(proj_c * proj_h * proj_w),
        )

        # conv head after reshaping; final upsample goes to exact design_shape
        self.conv_head = nn.Sequential(
            nn.Conv2d(proj_c, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
        )

        self.upsample_to_design = nn.Upsample(size=design_shape, mode="bilinear", align_corners=False)
        self.conv_final = nn.Sequential(
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Generator.

        Inputs:
            z: (B, z_dim, 1, 1).
            c: (B, cond_features, 1, 1).
        Output:
            out: (B, out_channels, H, W) where (H,W)=design_shape.
        """
        # ========================================================
        # BLANK B3.G.forward
        # ========================================================
        # flatten z and c
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.fc(x)
        # reshape to (B, C, H, W)
        proj_c = 256
        proj_h = 4
        proj_w = 4
        x = x.view(B, proj_c, proj_h, proj_w)
        x = self.conv_head(x)
        x = self.upsample_to_design(x)
        out = self.conv_final(x)
        return out


class NetD(nn.Module):
    """Conditional GAN discriminator that takes images of shape design_shape.

    Plus a condition (as another 'image' of shape (B, cond_features, H, W))
    and outputs a real/fake score as a logit.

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
        total_in = in_channels + n_conds

        self.model = nn.Sequential(
            nn.Conv2d(total_in, 32, kernel_size=4, stride=2, padding=1),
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
            # adaptive pooling to 1x1 then 1x1 conv to out_channels
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(256, out_channels, kernel_size=1),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Discriminator.

        Inputs:
            x: (B, in_channels, H, W) - e.g. real or generated image
            c: (B, cond_features, H, W) - condition image
        Output:
            out: (B, out_channels, 1, 1) flattened to (B, out_channels).
        """
        # ========================================================
        # BLANK B3.D.forward
        # ========================================================
        # concatenate condition as extra channels
        # handle c shaped (B, n_conds, 1, 1) by expanding spatially
        if c.dim() == 4 and c.shape[2] == 1 and c.shape[3] == 1:
            c_spatial = c.expand(-1, -1, x.shape[2], x.shape[3])
        else:
            c_spatial = c
        xin = th.cat((x, c_spatial), dim=1)
        out = self.model(xin)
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
    # instantiate networks and move to device
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # weight initialization
    def weights_init(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0)
        elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)

    net_g.apply(weights_init)
    net_d.apply(weights_init)

    Tensor = th.cuda.FloatTensor if device.type == "cuda" else th.FloatTensor

    # ========================================================
    # BLANK B1c
    # ========================================================
    adversarial_loss = nn.BCEWithLogitsLoss()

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
    fixed_noise = th.randn(args.batch_size, args.latent_dim, 1, 1, device=device)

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
            # Reshape designs to image shape
            real_imgs = designs.view(designs.size(0), 1, *design_shape).to(device)
            conds = conds.to(device)

            # Train Discriminator
            optimizer_D.zero_grad()
            # Real loss
            pred_real = net_d(real_imgs, conds)
            loss_real = adversarial_loss(pred_real, valid)

            # Fake loss
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            pred_fake = net_d(gen_imgs.detach(), conds)
            loss_fake = adversarial_loss(pred_fake, fake)

            d_loss = (loss_real + loss_fake) * 0.5
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            pred_gen = net_d(gen_imgs, conds)
            g_loss = adversarial_loss(pred_gen, valid)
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

def sample(n_samples: int = 8, seed: int = 1, latent_dim: int = 32) -> np.ndarray:
    """Top-level sampler used by the functional eval track.

    - Instantiates the Generator with latent_dim and the built-in problem's
      condition count and design_shape.
    - Loads a local checkpoint `generator.pth` if present and populates the
      network weights from ckpt['generator'].
    - Samples `n_samples` condition vectors from the training split using the
      provided seed and returns generated designs as a numpy array shaped
      (n_samples, *design_shape) clipped to [0,1].
    """
    # build problem to access dataset and shapes
    problem = BUILTIN_PROBLEMS["beams2d"]()
    problem.reset(seed=seed)
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    # device selection (allow CPU fallback)
    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # instantiate generator
    gen = Generator(latent_dim, n_conds, design_shape)
    gen.to(device)
    gen.eval()

    # try to load checkpoint if available
    ckpt_path = os.path.join(os.getcwd(), "generator.pth")
    if os.path.exists(ckpt_path):
        try:
            ckpt = th.load(ckpt_path, map_location=device)
            if isinstance(ckpt, dict) and "generator" in ckpt:
                gen.load_state_dict(ckpt["generator"])
            else:
                # support older plain-state-dict checkpoints
                gen.load_state_dict(ckpt)
        except Exception:
            # if loading fails, proceed with random weights
            pass

    rng = np.random.default_rng(seed)
    train_ds = problem.dataset.with_format("numpy")["train"]
    n_total = len(train_ds["optimal_design"])
    # sample indices (allow replacement if requested samples > dataset)
    replace = n_samples > n_total
    indices = rng.choice(n_total, size=n_samples, replace=replace)

    cond_list = []
    for key in problem.conditions_keys:
        cond_list.append(th.from_numpy(train_ds[key][indices]).to(device))
    # stack conditions -> (n_samples, n_conds, ...). Conditions are likely scalars;
    # ensure shape (n_samples, n_conds, 1, 1)
    conds = th.stack(cond_list, dim=1).reshape(n_samples, n_conds, 1, 1).float().to(device)

    # sample latent vectors
    z = th.from_numpy(rng.standard_normal(size=(n_samples, latent_dim, 1, 1))).float().to(device)

    with th.no_grad():
        gen_out = gen(z, conds)
    # gen_out is (n_samples, 1, H, W)
    out = gen_out.cpu().numpy()
    out = out.reshape(n_samples, *design_shape)
    out = np.clip(out, 0.0, 1.0)
    return out
