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
        # We'll implement a decoder that starts from a combined (z + cond) vector,
        # projects it to a small spatial map then upsamples to the target shape.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        # project z + c to a small feature map
        self.project_dim = num_filters[0]
        # choose a small initial spatial size
        self.init_h = 7
        self.init_w = 7
        self.fc = nn.Linear((latent_dim + n_conds), self.project_dim * self.init_h * self.init_w)

        # build upsampling blocks
        blocks = []
        in_ch = self.project_dim
        for nf in num_filters[1:]:
            blocks.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))
            blocks.append(nn.Conv2d(in_ch, nf, kernel_size=3, padding=1))
            blocks.append(nn.BatchNorm2d(nf))
            blocks.append(nn.ReLU(True))
            in_ch = nf
        # a few extra upsample layers to reach close to target size
        blocks.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))
        blocks.append(nn.Conv2d(in_ch, in_ch//2 if in_ch//2>0 else in_ch, kernel_size=3, padding=1))
        blocks.append(nn.BatchNorm2d(in_ch//2 if in_ch//2>0 else in_ch))
        blocks.append(nn.ReLU(True))

        self.decoder = nn.Sequential(*blocks)
        # final conv to get output channels
        self.final_conv = nn.Conv2d(in_ch//2 if in_ch//2>0 else in_ch, out_channels, kernel_size=3, padding=1)
        self.final_act = nn.Sigmoid()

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
        # flatten z and c
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat([z_flat, c_flat], dim=1)
        x = self.fc(x)
        x = x.view(B, self.project_dim, self.init_h, self.init_w)
        x = self.decoder(x)
        x = self.final_conv(x)
        # interpolate to exact design shape
        x = th.nn.functional.interpolate(x, size=self.design_shape, mode='bilinear', align_corners=False)
        x = self.final_act(x)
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
        self.n_conds = n_conds
        self.in_channels = in_channels
        layers = []
        # first layer consumes image channels + condition channels
        ch = in_channels + n_conds
        for nf in num_filters:
            layers.append(nn.Conv2d(ch, nf, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(nf))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            ch = nf
        # final classifier
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Conv2d(ch, out_channels, kernel_size=3, padding=1)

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
        # concatenate condition as extra channels
        if c.dim() == 4 and c.size(2) != x.size(2):
            # if provided as (B, n_conds, 1, 1) expand
            c = c.expand(-1, -1, x.size(2), x.size(3))
        inp = th.cat([x, c], dim=1)
        h = self.features(inp)
        out = self.classifier(h)
        # global average pool to (B, out_channels, 1, 1)
        out = out.mean(dim=[2, 3], keepdim=True)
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
    # instantiate networks
    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    # ========================================================
    # BLANK B1c
    # ========================================================
    # loss and optimizers will be set up after weight init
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
    # optimizers
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    # weight init
    def weights_init_normal(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if getattr(m, 'bias', None) is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0.0)

    net_g.apply(weights_init_normal)
    net_d.apply(weights_init_normal)

    # for logging and checkpoints
    g_loss = th.tensor(0.0)
    d_loss = th.tensor(0.0)

    # ========================================================
    # BLANK B6
    # ========================================================
    def sample_noise(batch_size: int):
        return th.randn(batch_size, args.latent_dim, 1, 1, device=device)

    # fixed noise for sampling
    fixed_noise = sample_noise(min(16, args.batch_size))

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
            # reshape designs to image format
            designs_img = designs.view(designs.size(0), 1, design_shape[0], design_shape[1]).to(device)
            conds_img = conds.expand(-1, -1, design_shape[0], design_shape[1]).to(device)

            # -----------------
            # Train Discriminator
            # -----------------
            optimizer_D.zero_grad()

            real_pred = net_d(designs_img, conds_img)
            loss_real = adversarial_loss(real_pred.view(-1, 1), valid)

            z = sample_noise(designs.size(0))
            gen_imgs = net_g(z, conds)
            fake_pred = net_d(gen_imgs.detach(), conds_img)
            loss_fake = adversarial_loss(fake_pred.view(-1, 1), fake)

            d_loss = (loss_real + loss_fake) / 2.0
            d_loss.backward()
            optimizer_D.step()

            # ========================================================
            # BLANK B7
            # ========================================================
            # -----------------
            # Train Generator
            # -----------------
            optimizer_G.zero_grad()
            gen_pred = net_d(gen_imgs, conds_img)
            g_loss = adversarial_loss(gen_pred.view(-1, 1), valid)
            g_loss.backward()
            optimizer_G.step()

            # logging
            if i % args.sample_interval == 0:
                msg = f"Epoch [{epoch}/{args.n_epochs}] Batch [{i}] D_loss: {d_loss.item():.4f} G_loss: {g_loss.item():.4f}"
                print(msg)
                if args.track:
                    wandb.log({"d_loss": d_loss.item(), "g_loss": g_loss.item(), "epoch": epoch})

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

def sample(n_samples: int, seed: int | None = None) -> np.ndarray:
    """Module-level sample adapter required by the evaluator.

    Returns an array of shape (n_samples, *design_shape) with values in [0, 1].
    """
    if seed is not None:
        np.random.seed(seed)
        th.manual_seed(seed)
    # instantiate problem to obtain design_shape and conditions_keys
    problem = BUILTIN_PROBLEMS['beams2d']()
    problem.reset(seed=seed or 0)
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    gen = Generator(32, n_conds, design_shape).to(device)
    # try to load checkpoint if available
    if os.path.exists('generator.pth'):
        try:
            ckpt = th.load('generator.pth', map_location=device)
            if 'generator' in ckpt:
                gen.load_state_dict(ckpt['generator'])
            else:
                gen.load_state_dict(ckpt)
        except Exception:
            pass
    gen.eval()

    # sample conditions from the dataset randomly
    ds = problem.dataset.with_format('numpy')['train']
    n_data = len(ds[problem.conditions_keys[0]])
    idx = np.random.choice(n_data, size=n_samples, replace=True)
    conds_list = [ds[k][idx] for k in problem.conditions_keys]
    conds = np.stack(conds_list, axis=1)
    conds = th.tensor(conds, dtype=th.float32, device=device).reshape(n_samples, n_conds, 1, 1)

    z = th.randn(n_samples, 32, 1, 1, device=device)
    with th.no_grad():
        out = gen(z, conds)
    out = out.cpu().numpy()
    # shape (n_samples, channels, H, W) -> (n_samples, H, W)
    if out.shape[1] == 1:
        out = out[:, 0]
    # ensure in [0, 1]
    out = np.clip(out, 0.0, 1.0)
    return out
