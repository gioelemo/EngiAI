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
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape

        curr_channels = latent_dim + n_conds
        layers = []
        # Start from 1x1 to 4x4
        layers.append(nn.ConvTranspose2d(curr_channels, num_filters[0], 4, 1, 0))
        layers.append(nn.BatchNorm2d(num_filters[0]))
        layers.append(nn.ReLU(True))
        
        curr_channels = num_filters[0]
        # 4x4 -> 8x8 -> 16x16 -> 32x32
        for f in num_filters[1:]:
            layers.append(nn.ConvTranspose2d(curr_channels, f, 4, 2, 1))
            layers.append(nn.BatchNorm2d(f))
            layers.append(nn.ReLU(True))
            curr_channels = f
            
        self.main = nn.Sequential(*layers)
        self.final = nn.Sequential(
            nn.Upsample(size=design_shape),
            nn.Conv2d(curr_channels, out_channels, 3, 1, 1),
            nn.Sigmoid()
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
        x = th.cat([z, c], dim=1)
        x = self.main(x)
        return self.final(x)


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
        for f in num_filters:
            layers.append(nn.Conv2d(curr_channels, f, 4, 2, 1))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            curr_channels = f
        
        self.main = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(curr_channels, out_channels, 1, 1, 0),
            nn.Sigmoid()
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
        if c.ndim == 1:
            c = c.view(-1, 1, 1, 1)
        elif c.ndim == 2:
            c = c.view(c.shape[0], c.shape[1], 1, 1)
        
        if c.shape[2:] != x.shape[2:]:
            c = c.expand(-1, -1, x.shape[2], x.shape[3])
        
        inp = th.cat([x, c], dim=1)
        out = self.main(inp)
        return self.classifier(out)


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
    net_d = NetD(n_conds).to(device)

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
            
            g_loss = adversarial_loss(net_d(gen_designs, conds).view(-1, 1), valid)
            
            g_loss.backward()
            optimizer_G.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            optimizer_D.zero_grad()
            
            real_loss = adversarial_loss(net_d(designs.view(-1, 1, *design_shape), conds).view(-1, 1), valid)
            fake_loss = adversarial_loss(net_d(gen_designs.detach(), conds).view(-1, 1), fake)
            d_loss = (real_loss + fake_loss) / 2
            
            d_loss.backward()
            optimizer_D.step()

            if i % 100 == 0:
                tqdm.tqdm.write(f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(loader)}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]")
            
            if args.track:
                wandb.log({"d_loss": d_loss.item(), "g_loss": g_loss.item()})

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
    model: nn.Module,
    conditions: dict[str, th.Tensor] | th.Tensor,
    n_samples: int | None = None,
    device: str | th.device = "cpu",
) -> np.ndarray:
    """Sample designs from the model given conditions.

    Args:
        model: The trained Generator (NetG).
        conditions: Dictionary of condition tensors or a single tensor.
        n_samples: Number of samples to generate.
        device: Device to run inference on.

    Returns:
        designs: (n_samples, 1, H, W) array in [0, 1].
    """
    model.eval()
    
    if isinstance(conditions, th.Tensor):
        c_tensor = conditions.to(device)
    else:
        # It's a dict
        cond_list = []
        # Use the keys in the order they appear in the dict
        for k in conditions:
            v = conditions[k]
            if not isinstance(v, th.Tensor):
                v = th.tensor(v)
            # Reshape to (B, -1, 1, 1)
            if v.ndim == 1:
                v = v.view(-1, 1, 1, 1)
            elif v.ndim == 2:
                v = v.view(v.shape[0], -1, 1, 1)
            elif v.ndim == 4:
                if v.shape[2] > 1 or v.shape[3] > 1:
                    v = nn.functional.adaptive_avg_pool2d(v, (1, 1))
            cond_list.append(v.to(device))
        c_tensor = th.cat(cond_list, dim=1)
    
    # Ensure c_tensor is (B, C, 1, 1)
    if c_tensor.ndim == 2:
        c_tensor = c_tensor.view(c_tensor.shape[0], c_tensor.shape[1], 1, 1)
    elif c_tensor.ndim == 4:
        if c_tensor.shape[2] > 1 or c_tensor.shape[3] > 1:
            c_tensor = nn.functional.adaptive_avg_pool2d(c_tensor, (1, 1))

    B = c_tensor.shape[0]
    if n_samples is not None and n_samples != B:
        if n_samples < B:
            c_tensor = c_tensor[:n_samples]
        else:
            repeats = (n_samples + B - 1) // B
            c_tensor = c_tensor.repeat(repeats, 1, 1, 1)[:n_samples]
        B = n_samples

    z = th.randn(B, model.latent_dim, 1, 1, device=device)
    with th.no_grad():
        samples = model(z, c_tensor)
    return samples.cpu().numpy()
