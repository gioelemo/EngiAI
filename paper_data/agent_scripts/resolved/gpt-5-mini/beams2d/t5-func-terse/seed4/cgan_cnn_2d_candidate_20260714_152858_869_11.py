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
        # Convolutional generator: project z+c to a 2D feature map and refine
        # with convolutional layers. Produces output in [0,1] via Sigmoid.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        in_dim = latent_dim + n_conds
        nf = num_filters
        # Project to a half-resolution feature map (25 x 50) then upsample
        self.fc = nn.Linear(in_dim, nf[0] * 25 * 50)

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(nf[0], nf[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(nf[1]),
            nn.ReLU(True),
            nn.Conv2d(nf[1], nf[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(nf[2]),
            nn.ReLU(True),
            nn.Conv2d(nf[2], nf[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(nf[3]),
            nn.ReLU(True),
            # upsample from (25,50) to (50,100)
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(nf[3], out_channels, kernel_size=3, padding=1),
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
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.fc(x)
        x = x.view(B, -1, 25, 50)
        out = self.conv_blocks(x)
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
        # Convolutional discriminator that concatenates conditions as extra
        # channels and downsamples with conv layers to produce a scalar.
        self.n_conds = n_conds
        nf = num_filters
        self.model = nn.Sequential(
            nn.Conv2d(in_channels + n_conds, nf[0], kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf[0], nf[1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(nf[1]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf[1], nf[2], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(nf[2]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf[2], nf[3], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(nf[3]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(nf[3], out_channels),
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
        # Expand condition if necessary and concatenate
        if c.dim() == 4 and c.size(2) == 1 and c.size(3) == 1:
            c_img = c.expand(-1, -1, x.size(2), x.size(3))
        else:
            c_img = c
        inp = th.cat((x, c_img), dim=1)
        out = self.model(inp)
        return out.view(out.size(0), -1)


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
    # Instantiate models
    net_g = NetG(latent_dim=args.latent_dim, n_conds=n_conds, design_shape=design_shape, out_channels=1).to(device)
    net_d = NetD(n_conds=n_conds, in_channels=1, out_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # weight init
    def weights_init(m):
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias, 0)

    net_g.apply(weights_init)
    net_d.apply(weights_init)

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

    fixed_noise = th.randn((args.batch_size, args.latent_dim, 1, 1), device=device)

    # ========================================================
    # BLANK B6
    # ========================================================
    # helper to move tensors
    def sample_noise(batch_size: int):
        return th.randn((batch_size, args.latent_dim, 1, 1), device=device)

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
            real_imgs = designs.view(-1, 1, design_shape[0], design_shape[1]).to(device)
            conds = conds.to(device)

            # -----------------
            #  Train Discriminator
            # -----------------
            optimizer_D.zero_grad()

            # Real loss
            real_pred = net_d(real_imgs, conds)
            loss_real = adversarial_loss(real_pred, valid)

            # Fake loss
            z = sample_noise(real_imgs.size(0))
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), conds)
            loss_fake = adversarial_loss(fake_pred, fake)

            d_loss = (loss_real + loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # -----------------
            #  Train Generator
            # -----------------
            optimizer_G.zero_grad()
            gen_pred = net_d(gen_imgs, conds)
            g_loss = adversarial_loss(gen_pred, valid)
            g_loss.backward()
            optimizer_G.step()

        # end epoch: log
        if args.track:
            wandb.log({"g_loss": g_loss.item(), "d_loss": d_loss.item(), "epoch": epoch})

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
# Top-level sample adapter used by the functional evaluation. It must return
# (n_samples, *design_shape) array-like in [0,1]. We'll try to load a trained
# checkpoint 'generator.pth' if present; otherwise the randomly-initialized
# generator will be used.

def sample(n_samples: int, seed: int | None = None):
    # deterministic option
    if seed is not None:
        th.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

    problem = BUILTIN_PROBLEMS["beams2d"]()
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    # build generator on CPU
    gen = Generator(latent_dim=32, n_conds=n_conds, design_shape=design_shape, out_channels=1)
    # try loading checkpoint
    if os.path.exists("generator.pth"):
        try:
            ckpt = th.load("generator.pth", map_location="cpu")
            if isinstance(ckpt, dict) and "generator" in ckpt:
                gen.load_state_dict(ckpt["generator"])
            else:
                gen.load_state_dict(ckpt)
        except Exception:
            # ignore loading errors and proceed with uninitialized weights
            pass

    gen.eval()

    # sample conditions from the training dataset to be realistic
    ds = problem.dataset.with_format("numpy")["train"]
    N = len(ds[problem.conditions_keys[0]])
    idx = np.random.choice(N, size=n_samples, replace=True)
    conds_list = [ds[k][idx] for k in problem.conditions_keys]
    conds = np.stack(conds_list, axis=1)  # (n_samples, n_conds, ...)
    # reduce spatial dims to 1x1 if they exist
    # dataset conditions are scalars per condition; ensure shape (n, n_conds)
    conds = conds.reshape(n_samples, n_conds)
    conds_t = th.from_numpy(conds).float().view(n_samples, n_conds, 1, 1)

    z = th.randn((n_samples, 32, 1, 1))
    with th.no_grad():
        out = gen(z, conds_t)
    out = out.squeeze(1) if out.shape[1] == 1 else out
    out_np = out.numpy()
    # ensure shape (n_samples, H, W)
    if out_np.ndim == 3:
        return out_np
    elif out_np.ndim == 4:
        return out_np.reshape(n_samples, *design_shape)
    else:
        return out_np
