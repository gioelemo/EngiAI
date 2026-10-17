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
    """Conditional GAN generator that outputs images matching design_shape.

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
        # Simple conditional generator: project latent+conds to a small
        # spatial feature map and upsample to the target design size.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        # We'll project to a 25x25 feature map and then upsample
        base_ch = num_filters[0]
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + n_conds, base_ch * 25 * 25),
            nn.ReLU(True),
        )

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(base_ch, num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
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
            out: (B, out_channels, H, W) matching design_shape.
        """
        # ========================================================
        # BLANK B3.G.forward
        # ========================================================
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.fc(x)
        x = x.view(B, -1, 25, 25)
        out = self.conv_blocks(x)
        # Ensure output matches target design shape
        target_h, target_w = self.design_shape
        if out.shape[-2] != target_h or out.shape[-1] != target_w:
            out = th.nn.functional.interpolate(out, size=(target_h, target_w), mode='bilinear', align_corners=False)
        return out


class NetD(nn.Module):
    """Conditional GAN discriminator that takes images and condition maps.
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
        channels_in = in_channels + n_conds

        layers = []
        nf = num_filters
        layers += [
            nn.Conv2d(channels_in, nf[0], kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        layers += [
            nn.Conv2d(nf[0], nf[1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(nf[1]),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        layers += [
            nn.Conv2d(nf[1], nf[2], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(nf[2]),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        layers += [
            nn.Conv2d(nf[2], nf[3], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(nf[3]),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        self.model = nn.Sequential(*layers)
        self.adv_layer = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(nf[3], out_channels, kernel_size=1), nn.Sigmoid())

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Discriminator.

        Inputs:
            x: (B, in_channels, H, W)
            c: (B, cond_features, H, W)
        Output:
            out: (B, out_channels, 1, 1).
        """
        # ========================================================
        # BLANK B3.D.forward
        # ========================================================
        # If condition has singleton spatial dims (1,1), expand to match x
        if c.shape[-2] == 1 and c.shape[-1] == 1:
            c = c.repeat(1, 1, x.shape[-2], x.shape[-1])
        # Concatenate condition as additional channels
        xc = th.cat((x, c), dim=1)
        features = self.model(xc)
        out = self.adv_layer(features)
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
    # Instantiate networks
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # Loss function and tensor type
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
    # Optimizers
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # ========================================================
    # BLANK B6
    # ========================================================
    # Optional logging
    if args.track:
        wandb.watch(net_g, log="all", log_freq=100)
        wandb.watch(net_d, log="all", log_freq=100)

    fixed_noise = th.randn(8, args.latent_dim, 1, 1, device=device)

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
            optimizer_D.zero_grad()
            real_imgs = designs.view(designs.size(0), 1, *design_shape).to(device)
            conds_exp = conds.repeat(1, 1, design_shape[0], design_shape[1])

            # Real loss
            real_pred = net_d(real_imgs, conds_exp)
            real_pred_flat = real_pred.view(-1, 1)
            d_real_loss = adversarial_loss(real_pred_flat, valid)

            # Fake loss
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), conds_exp)
            fake_pred_flat = fake_pred.view(-1, 1)
            d_fake_loss = adversarial_loss(fake_pred_flat, fake)

            d_loss = (d_real_loss + d_fake_loss) * 0.5
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            gen_pred = net_d(gen_imgs, conds_exp)
            gen_pred_flat = gen_pred.view(-1, 1)
            g_loss = adversarial_loss(gen_pred_flat, valid)
            g_loss.backward()
            optimizer_G.step()

            if args.track and (i % 50 == 0):
                wandb.log({"g_loss": g_loss.item(), "d_loss": d_loss.item()})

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

def sample(n_samples: int, seed: int | None = None):
    """Top-level sample adapter required by functional evaluation.

    Returns an array of shape (n_samples, *design_shape) in [0, 1].
    """
    if seed is not None:
        th.manual_seed(seed)
        np.random.seed(seed)

    problem = BUILTIN_PROBLEMS["beams2d"]()
    problem.reset(seed=seed if seed is not None else 0)
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    # Instantiate generator and load checkpoint if present
    device = th.device("cuda") if th.cuda.is_available() else th.device("cpu")
    net = Generator(32, n_conds, design_shape).to(device)

    if os.path.exists("generator.pth"):
        ckpt = th.load("generator.pth", map_location=device)
        if "generator" in ckpt:
            net.load_state_dict(ckpt["generator"])
        else:
            try:
                net.load_state_dict(ckpt)
            except Exception:
                pass

    net.eval()

    # Use numpy format to access dataset arrays reliably
    ds = problem.dataset.with_format("numpy")["train"]
    # Get number of examples robustly
    opt = ds["optimal_design"]
    if isinstance(opt, np.ndarray):
        num_examples = opt.shape[0]
    else:
        try:
            num_examples = len(opt)
        except Exception:
            # fallback
            num_examples = 0

    rng = np.random.default_rng(seed)
    if num_examples > 0:
        idxs = rng.integers(0, num_examples, size=n_samples)
    else:
        idxs = rng.integers(0, 1, size=n_samples)

    conds_list = []
    for key in problem.conditions_keys:
        arr = ds[key]
        arr_np = np.asarray(arr)
        sel = arr_np[idxs]
        sel = sel.reshape(n_samples, -1)
        conds_list.append(th.as_tensor(sel, dtype=th.float32, device=device))

    if len(conds_list) == 0:
        # no conditions, use zeros
        conds = th.zeros((n_samples, 0, 1, 1), device=device)
    else:
        conds = th.stack(conds_list, dim=1).view(n_samples, n_conds, 1, 1)

    z = th.randn(n_samples, 32, 1, 1, device=device)
    with th.no_grad():
        gen = net(z, conds)
        # Ensure tensor has shape (n, C, H, W)
        if gen.ndim == 3:
            gen = gen.unsqueeze(1)
        # Resize if necessary to match design_shape
        target_h, target_w = design_shape
        if gen.shape[-2] != target_h or gen.shape[-1] != target_w:
            gen = th.nn.functional.interpolate(gen, size=(target_h, target_w), mode='bilinear', align_corners=False)
        gen_np = gen.cpu().numpy()

    # Convert (n, 1, H, W) to (n, H, W) if single channel
    if gen_np.ndim == 4 and gen_np.shape[1] == 1:
        gen_np = gen_np[:, 0]

    gen_np = np.clip(gen_np, 0.0, 1.0)
    return gen_np
