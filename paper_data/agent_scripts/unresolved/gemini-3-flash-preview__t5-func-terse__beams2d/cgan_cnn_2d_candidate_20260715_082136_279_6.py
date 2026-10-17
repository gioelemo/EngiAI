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
        design_shape: tuple[int, ...],
        num_filters: list[int] = [256, 128, 64, 32],  # noqa: B006
        out_channels: int = 1,
    ):
        super().__init__()
        # ========================================================
        # BLANK B3.G.init
        # ========================================================
        self.design_shape = design_shape
        curr_channels = latent_dim + n_conds
        layers = []
        # Initial block: 1x1 -> 4x4
        layers.append(nn.ConvTranspose2d(curr_channels, num_filters[0], 4, 1, 0))
        layers.append(nn.BatchNorm2d(num_filters[0]))
        layers.append(nn.ReLU(True))
        # Upsampling: 4x4 -> 8x8 -> 16x16 -> 32x32
        for i in range(len(num_filters) - 1):
            layers.append(nn.ConvTranspose2d(num_filters[i], num_filters[i+1], 4, 2, 1))
            layers.append(nn.BatchNorm2d(num_filters[i+1]))
            layers.append(nn.ReLU(True))
        # Final layer: 32x32 -> 64x64 -> 128x128
        layers.append(nn.ConvTranspose2d(num_filters[-1], num_filters[-1] // 2, 4, 2, 1))
        layers.append(nn.BatchNorm2d(num_filters[-1] // 2))
        layers.append(nn.ReLU(True))
        layers.append(nn.ConvTranspose2d(num_filters[-1] // 2, out_channels, 4, 2, 1))
        layers.append(nn.Sigmoid())
        self.main = nn.Sequential(*layers)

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
        x = th.cat([z, c], dim=1)
        out = self.main(x)
        return nn.functional.interpolate(out, size=self.design_shape[-2:], mode='bilinear', align_corners=False)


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
        curr_channels = in_channels + n_conds
        layers = []
        for i in range(len(num_filters)):
            layers.append(nn.Conv2d(curr_channels, num_filters[i], 4, 2, 1))
            if i > 0:
                layers.append(nn.BatchNorm2d(num_filters[i]))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            curr_channels = num_filters[i]
        layers.append(nn.AdaptiveAvgPool2d(1))
        layers.append(nn.Conv2d(curr_channels, out_channels, 1, 1, 0))
        layers.append(nn.Sigmoid())
        self.main = nn.Sequential(*layers)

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
        inp = th.cat([x, c], dim=1)
        return self.main(inp).view(-1, 1)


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
    net_d = NetD(n_conds=n_conds).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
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
    def weights_init_normal(m):
        classname = m.__class__.__name__
        if classname.find("Conv") != -1:
            th.nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find("BatchNorm2d") != -1:
            th.nn.init.normal_(m.weight.data, 1.0, 0.02)
            th.nn.init.constant_(m.bias.data, 0.0)

    net_g.apply(weights_init_normal)
    net_d.apply(weights_init_normal)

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
            optimizer_G.zero_grad()
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            gen_designs = net_g(z, conds)
            conds_img = conds.expand(-1, -1, *design_shape[-2:])
            g_loss = adversarial_loss(net_d(gen_designs, conds_img), valid)
            g_loss.backward()
            optimizer_G.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            optimizer_D.zero_grad()
            real_loss = adversarial_loss(net_d(designs.view(-1, 1, *design_shape[-2:]), conds_img), valid)
            fake_loss = adversarial_loss(net_d(gen_designs.detach(), conds_img), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()

            if args.track:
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
def sample(
    n_samples: int,
    conditions: dict[str, th.Tensor],
    problem_id: str = "beams2d",
    algorithm: str = "cgan_cnn_2d",
    seed: int = 1,
    device: str = "cpu",
    **kwargs,
) -> np.ndarray:
    problem = BUILTIN_PROBLEMS[problem_id]()
    n_conds = len(problem.conditions_keys)
    design_shape = problem.design_space.shape
    
    net_g = Generator(latent_dim=32, n_conds=n_conds, design_shape=design_shape).to(device)
    
    ckpt_path = "generator.pth"
    if not os.path.exists(ckpt_path):
        try:
            import wandb
            api = wandb.Api()
            artifact = api.artifact(f"{problem_id}_{algorithm}_generator:seed_{seed}")
            artifact_dir = artifact.download()
            ckpt_path = os.path.join(artifact_dir, "generator.pth")
        except Exception:
            pass
            
    if os.path.exists(ckpt_path):
        ckpt = th.load(ckpt_path, map_location=device)
        net_g.load_state_dict(ckpt["generator"])
    
    net_g.eval()
    cond_list = []
    for k in problem.conditions_keys:
        val = conditions[k]
        if not isinstance(val, th.Tensor):
            val = th.tensor(val)
        cond_list.append(val.to(device).reshape(-1))
    
    c = th.stack(cond_list, dim=1).reshape(n_samples, n_conds, 1, 1)
    
    with th.no_grad():
        z = th.randn(n_samples, 32, 1, 1, device=device)
        samples = net_g(z, c)
        
    return samples.view(n_samples, *design_shape).cpu().numpy()
