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
        # We'll implement a simple generator that projects the latent+cond
        # vector into a 256 x 25 x 25 feature map, then upsamples to 50 and 100
        # with conv blocks, producing a single-channel output in [0,1].
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape

        in_dim = latent_dim + n_conds
        self.fc = nn.Linear(in_dim, num_filters[0] * 25 * 25)

        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(num_filters[0]),
            nn.ReLU(True),
            # 256 -> 128
            nn.Upsample(scale_factor=2, mode="nearest"),  # 25 -> 50
            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(True),
            # 128 -> 64
            nn.Upsample(scale_factor=2, mode="nearest"),  # 50 -> 100
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
            # final conv to out_channels
            nn.Conv2d(num_filters[2], out_channels, kernel_size=3, padding=1),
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
        # Flatten z and condition, project through fc, then conv blocks.
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.fc(x)
        x = x.view(B, -1, 25, 25)
        x = self.conv_blocks(x)
        # Ensure final spatial size matches design_shape
        if x.shape[2] != self.design_shape[0] or x.shape[3] != self.design_shape[1]:
            x = th.nn.functional.interpolate(x, size=self.design_shape, mode="bilinear", align_corners=False)
        return x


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
        # Simple conv discriminator: concatenate image and condition along
        # channel dim and apply a few strided convs, finishing with an
        # adaptive pool to scalar score.
        self.n_conds = n_conds
        self.in_channels = in_channels
        channels = in_channels + n_conds

        layers = []
        cur_ch = channels
        for nf in num_filters:
            layers.append(nn.Conv2d(cur_ch, nf, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(nf))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            cur_ch = nf
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(cur_ch, out_channels),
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
        # Concatenate along channel dimension and run through convs.
        # If c is given as (B, n_conds, 1, 1) expand to spatial; otherwise
        # assume it's already (B, n_conds, H, W).
        if c.dim() == 4 and c.shape[2] == 1 and c.shape[3] == 1:
            c_img = c.expand(-1, -1, x.shape[2], x.shape[3])
        else:
            c_img = c
        inp = th.cat((x, c_img), dim=1)
        feats = self.features(inp)
        out = self.classifier(feats)
        # return shape (B, out_channels) to be compatible with BCEWithLogitsLoss
        return out


# Top-level sample adapter required for functional evaluation
def sample(model, conditions_tensor: th.Tensor, n_samples: int, latent_dim: int, design_shape, device):
    """Generate designs using the provided model.

    Args:
        model: a PyTorch Generator instance already moved to `device`.
        conditions_tensor: Tensor of shape (n_conds, cond_features) or (n_conds, cond_features, 1, 1)
        n_samples: number of samples per condition
        latent_dim: dimensionality of latent vector
        design_shape: (H, W)
        device: torch.device

    Returns:
        numpy array of shape (n_conds * n_samples, H, W)
    """
    model.eval()
    with th.no_grad():
        if conditions_tensor.ndim == 2:
            conds = conditions_tensor.unsqueeze(-1).unsqueeze(-1)  # (n_conds, cond, 1,1)
        else:
            conds = conditions_tensor
        n_conds = conds.shape[0]
        outputs = []
        for i in range(n_conds):
            c = conds[i].unsqueeze(0).to(device)  # (1, cond,1,1)
            c_rep = c.repeat(n_samples, 1, 1, 1)
            z = th.randn((n_samples, latent_dim, 1, 1), device=device)
            gen = model(z, c_rep)
            # gen: (n_samples, 1, H, W)
            gen_cpu = gen.squeeze(1).cpu().numpy()
            outputs.append(gen_cpu)
        out = np.vstack(outputs)  # (n_conds * n_samples, H, W)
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
    # Instantiate models
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # Quick model summary
    print(f"Device: {device}")
    print(f"Generator params: {sum(p.numel() for p in net_g.parameters() if p.requires_grad)}")
    print(f"Discriminator params: {sum(p.numel() for p in net_d.parameters() if p.requires_grad)}")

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
    # Optimizers and loss
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))
    criterion = nn.BCEWithLogitsLoss()

    # Fixed noise and conditions for sampling
    fixed_z = th.randn(args.batch_size, args.latent_dim, 1, 1, device=device)
    # take a few conditions from dataset for visualization
    sample_batch = next(iter(loader))
    sample_conds = th.stack((sample_batch[1:]), dim=1).reshape(-1, n_conds, 1, 1)[: args.batch_size].to(device)

    # ========================================================
    # BLANK B6
    # ========================================================
    batches_done = 0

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
            net_d.zero_grad()
            # reshape designs to image form
            designs_img = designs.view(designs.size(0), 1, design_shape[0], design_shape[1]).to(device)
            conds_img = conds.to(device).expand(-1, -1, design_shape[0], design_shape[1])

            # Real loss
            pred_real = net_d(designs_img, conds_img)
            loss_real = criterion(pred_real, valid)

            # Fake loss
            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device)
            gen_imgs = net_g(z, conds.to(device))
            pred_fake = net_d(gen_imgs.detach(), conds_img)
            loss_fake = criterion(pred_fake, fake)

            d_loss = (loss_real + loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # Train Generator
            optimizer_G.zero_grad()
            pred_gen = net_d(gen_imgs, conds_img)
            g_loss = criterion(pred_gen, valid)
            g_loss.backward()
            optimizer_G.step()

            batches_done += 1

            # Logging
            if args.track and (i % 50 == 0):
                wandb.log({"d_loss": d_loss.item(), "g_loss": g_loss.item(), "epoch": epoch})

            if batches_done % args.sample_interval == 0:
                # save a small grid of generated images
                with th.no_grad():
                    sample = net_g(fixed_z, sample_conds[: fixed_z.size(0)])
                grid = sample[:4].cpu().numpy()
                fig, axs = plt.subplots(1, grid.shape[0], figsize=(4 * grid.shape[0], 4))
                for ii in range(grid.shape[0]):
                    axs[ii].imshow(grid[ii, 0], cmap="gray")
                    axs[ii].axis("off")
                plt.tight_layout()
                img_path = f"images/{epoch}_{batches_done}.png"
                plt.savefig(img_path)
                plt.close(fig)
                if args.track:
                    wandb.log({"samples": wandb.Image(img_path), "batches_done": batches_done})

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
