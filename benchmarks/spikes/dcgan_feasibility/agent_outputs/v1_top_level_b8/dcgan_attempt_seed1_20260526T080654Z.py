"""Train an unconditional DCGAN on EngiBench Beams2D.

T5 skeleton for the journal-extension feasibility spike (Apr 24 go/no-go gate, see
extension_report.pdf section 10).

Goal: complete the BLANK region so this file is a working, runnable DCGAN training
script.

Reference algorithms (you will receive their contents in the prompt):
  - references/cgan_cnn_2d.py  -- conditional CNN-GAN with the architectural blocks
                                  to adapt (ConvTranspose2d up-stack, Conv2d
                                  down-stack, BatchNorm, ReLU/LeakyReLU, BCE loss,
                                  paired Adam optimizers, EngiBench dataloader,
                                  wandb logging, checkpoint format).
  - references/gan_2d.py       -- unconditional MLP-GAN. Reference for the
                                  unconditional training structure (no condition
                                  tensor anywhere, simpler dataset wrangling).

Naming convention (applied throughout this skeleton, must match in your fill-in):
  - Generator class    -> NetG       (kept alias `Generator = NetG` at module bottom)
  - Discriminator class-> NetD
  - adversarial_loss   -> crit_adv
  - optimizer_g/d      -> opt_g / opt_d
  - dataloader         -> loader
  - sample_designs     -> draw_batch (returns Tensor of fake designs)

Constructor & checkpoint contract (DO NOT CHANGE):
  - NetG(latent_dim: int, design_shape: tuple[int, int])
        Forward: z float32 [B, latent_dim, 1, 1] -> out float32 [B, 1, H, W] in (0, 1)
                 where (H, W) = design_shape.
  - NetD(design_shape: tuple[int, int])
        Forward: x float32 [B, 1, H, W] -> out float32 [B, 1] in (0, 1).
  - Final checkpoint dict saved by B8 must contain key "generator" mapping to
    `net_g.state_dict()`.
  - Module-level alias `Generator = NetG` must remain at the bottom of the file.

Run target:
  python t5_skeleton_completed.py --problem-id beams2d --seed 1 --n-epochs 1 \\
                                  --no-track --no-save-model --batch-size 32
  must (a) parse args, (b) build the model, (c) iterate the loader,
  (d) run alternating G/D updates with BCE loss, (e) exit 0.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import random
import time

from engibench.utils.all_problems import BUILTIN_PROBLEMS
import numpy as np
import torch as th
from torch import nn
import tqdm
import tyro

import wandb


# =====================================================================
# B1a -- Imports & Args  (PRESERVED)
# =====================================================================
@dataclass
class Args:
    """Command-line arguments for the unconditional DCGAN training run."""

    problem_id: str = "beams2d"
    """Problem identifier (EngiBench BUILTIN_PROBLEMS key)."""
    algo: str = "dcgan_cnn_2d"
    """The name of this algorithm (used in run names + wandb artifact names)."""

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
    n_epochs: int = 200
    """Number of epochs of training."""
    batch_size: int = 64
    """Batch size."""
    lr_g: float = 2e-4
    """Generator learning rate (DCGAN paper default)."""
    lr_d: float = 2e-4
    """Discriminator learning rate (DCGAN paper default)."""
    b1: float = 0.5
    """Adam beta1 (DCGAN paper default)."""
    b2: float = 0.999
    """Adam beta2."""
    latent_dim: int = 100
    """Dimensionality of the latent noise vector (DCGAN paper default)."""
    sample_interval: int = 400
    """Batches between visualisation snapshots."""


# =====================================================================
# BLANK -- everything B1b..B7  (FILL THIS IN)
#
# In scope (you will write this):
#   * B1b __main__ prelude: tyro.cli(Args), BUILTIN_PROBLEMS[args.problem_id](),
#     problem.reset(seed), wandb.init (only if args.track), seeding
#     (th.manual_seed / np / random / cudnn.deterministic), device selection
#     (mps -> cuda -> cpu, following the references), os.makedirs("images", ...).
#
#   * B1c Model init: instantiate `net_g = NetG(...)` and `net_d = NetD(...)`
#     using the constructor contract above. Move both to device.
#
#   * B2  Dataloader: load problem.dataset.with_format("torch", device=device)["train"],
#     wrap the optimal_design column into a TensorDataset, build
#     `loader = th.utils.data.DataLoader(...)`. UNCONDITIONAL -- do NOT include
#     condition tensors in the loader.
#
#   * B3  Model classes: define `class NetG(nn.Module)` and `class NetD(nn.Module)`
#     above the __main__ block. DCGAN-style CNN architectures:
#       - NetG: ConvTranspose2d stack with BatchNorm2d + ReLU, final Tanh or
#         Sigmoid mapping to (0, 1); must return shape [B, 1, design_shape[0],
#         design_shape[1]]. Use the cgan_cnn_2d Generator as the architectural
#         reference but DROP the condition path (no n_conds, no c_path,
#         no concat of c_feat). Use a torchvision Resize at the end to match
#         design_shape if your stack outputs a different (H, W).
#       - NetD: Conv2d stack with BatchNorm2d + LeakyReLU(0.2), final Sigmoid;
#         input shape [B, 1, design_shape[0], design_shape[1]]; output [B, 1]
#         (squeeze spatial dims).
#
#   * B4a Loss: `crit_adv = nn.BCELoss().to(device)`.
#   * B4b Optimizers: `opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g,
#                                              betas=(args.b1, args.b2))`
#                     `opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d,
#                                              betas=(args.b1, args.b2))`.
#
#   * B5  Training loop: `for epoch in tqdm.trange(args.n_epochs): for i, data
#     in enumerate(loader):` ... unconditional alternating G/D updates with
#     BCE loss against `valid = th.ones((B, 1))` / `fake = th.zeros((B, 1))`.
#     Use `opt_g.zero_grad()` / `opt_d.zero_grad()` correctly. Track scalar
#     `g_loss` and `d_loss` (.item()) for the logging step.
#
#   * B6  Sampling helper: `@th.no_grad()` `def draw_batch(n: int) -> th.Tensor`
#     that puts net_g in eval mode, samples z ~ N(0,1) of shape
#     [n, args.latent_dim, 1, 1], does a forward pass, restores train mode,
#     and returns a detached CPU tensor of shape [n, 1, H, W] in (0, 1).
#
#   * B7  Logging: every batch, if args.track, wandb.log({"d_loss":..., "g_loss":...,
#     "epoch":..., "batch":...}). Print a one-line "[Epoch e/E] [Batch i/N] [D
#     loss: ...] [G loss: ...]" each batch so verify.py can detect that training
#     started. Every args.sample_interval batches, draw_batch(25), save a 5x5
#     matplotlib grid to images/{batches_done}.png and wandb.log a
#     wandb.Image(...). Do NOT call wandb.finish() inside the loop.
#
# Required globals at end of training (consumed by B8 below):
#   net_g, opt_g, g_loss, net_d, opt_d, d_loss, epoch, batches_done, args
# =====================================================================
import matplotlib.pyplot as plt  # local import needed for plotting

class NetG(nn.Module):
    """DCGAN-style generator (unconditional)."""

    def __init__(self, latent_dim: int, design_shape: tuple[int, int], num_filters: list[int] = [256, 128, 64, 32], out_channels: int = 1):
        super().__init__()
        self.design_shape = design_shape

        # Stem for z: produce 7x7 feature map similar to reference
        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, num_filters[0] // 2, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(num_filters[0] // 2),
            nn.ReLU(inplace=True),
        )

        # Upsampling transposed conv blocks (mirrors cgan architecture without condition)
        self.up_blocks = nn.Sequential(
            # 7x7 -> 13x13
            nn.ConvTranspose2d(num_filters[0], num_filters[1], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(inplace=True),
            # 13x13 -> 25x25
            nn.ConvTranspose2d(num_filters[1], num_filters[2], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(inplace=True),
            # 25x25 -> 50x50
            nn.ConvTranspose2d(num_filters[2], num_filters[3], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[3]),
            nn.ReLU(inplace=True),
            # 50x50 -> 100x100 (or nearest large size)
            nn.ConvTranspose2d(num_filters[3], out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Sigmoid(),  # produce outputs in (0,1) as required by contract
        )

    def forward(self, z: th.Tensor) -> th.Tensor:
        """z: (B, latent_dim, 1, 1) -> out: (B, 1, H, W) in (0,1)."""
        z_feat = self.z_path(z)  # -> (B, num_filters[0]//2, 7, 7)
        # Concat is not needed; expand channels to num_filters[0] for up_blocks
        # emulate having num_filters[0] channels by padding/conv: create a tensor that matches channels
        # Instead of complex transformations, simply concatenate z_feat with a zero tensor to match expected channels
        # z_feat has channels num_filters[0]//2, need num_filters[0] to feed to first up_blocks convtranspose
        # We'll pad channel dimension with zeros:
        needed_ch = self.up_blocks[0].in_channels  # num_filters[0]
        if z_feat.size(1) < needed_ch:
            pad_ch = needed_ch - z_feat.size(1)
            pad_tensor = z_feat.new_zeros((z_feat.size(0), pad_ch, z_feat.size(2), z_feat.size(3)))
            x = th.cat([z_feat, pad_tensor], dim=1)
        else:
            x = z_feat

        out = self.up_blocks(x)  # -> (B, out_channels, maybe 100, 100)
        # Resize to target design shape exactly
        return nn.functional.interpolate(out, size=(self.design_shape[0], self.design_shape[1]), mode="bilinear", align_corners=False)


class NetD(nn.Module):
    """DCGAN-style discriminator (unconditional)."""

    def __init__(self, design_shape: tuple[int, int], num_filters: list[int] = [32, 64, 128, 256], in_channels: int = 1, out_channels: int = 1):
        super().__init__()
        # initial stem: downsample image
        self.img_path = nn.Sequential(
            nn.Conv2d(in_channels, num_filters[0] // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # downsampling blocks
        self.down_blocks = nn.Sequential(
            # 50->25
            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[1]),
            nn.LeakyReLU(0.2, inplace=True),
            # 25->13
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[2]),
            nn.LeakyReLU(0.2, inplace=True),
            # 13->7
            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[3]),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # final conv to single value
        self.final_conv = nn.Sequential(
            nn.Conv2d(num_filters[3], out_channels, kernel_size=7, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        """x: (B,1,H,W) -> out: (B,1)"""
        # Resize to the size that the network expects (reference used 100x100)
        x = nn.functional.interpolate(x, size=(100, 100), mode="bilinear", align_corners=False)
        x_feat = self.img_path(x)
        h = self.down_blocks(x_feat)
        out = self.final_conv(h)  # shape (B, 1, 1, 1)
        return out.view(out.size(0), -1)  # -> (B,1)


if __name__ == "__main__":
    args = tyro.cli(Args)

    # Problem setup
    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape

    # Logging setup
    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    # Seeding
    th.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True

    os.makedirs("images", exist_ok=True)

    # Device selection
    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # Loss
    crit_adv = nn.BCELoss().to(device)

    # Initialize networks
    net_g = NetG(args.latent_dim, design_shape)
    net_d = NetD(design_shape)

    net_g.to(device)
    net_d.to(device)
    crit_adv.to(device)

    # Configure data loader (unconditional)
    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    # keep designs flattened similarly to other references; will reshape before passing to CNNs
    training_ds = th.utils.data.TensorDataset(training_ds["optimal_design"][:].flatten(1))
    loader = th.utils.data.DataLoader(training_ds, batch_size=args.batch_size, shuffle=True)

    # Optimizers (naming required by contract)
    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    # Initialize losses as tensors so B8 can inspect them even if training is skipped
    g_loss = th.tensor(0.0, device=device)
    d_loss = th.tensor(0.0, device=device)
    epoch = 0
    batches_done = 0

    @th.no_grad()
    def draw_batch(n: int) -> th.Tensor:
        """Sample n designs from the generator. Returns (n, 1, H, W) on CPU in (0,1)."""
        net_g_mode = net_g.training
        net_g.eval()
        z = th.randn((n, args.latent_dim, 1, 1), device=device, dtype=th.float)
        gen = net_g(z)
        # ensure correct shape and device->cpu
        gen_cpu = gen.detach().cpu()
        if net_g_mode:
            net_g.train()
        return gen_cpu

    # ----------
    #  Training
    # ----------
    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(loader):
            designs = data[0]  # flattened along dim 1
            # Reshape to (B,1,H,W) for CNN
            real_imgs = designs.reshape(-1, 1, design_shape[0], design_shape[1]).to(device)

            # Adversarial ground truths
            valid = th.ones((real_imgs.size(0), 1), requires_grad=False, device=device)
            fake = th.zeros((real_imgs.size(0), 1), requires_grad=False, device=device)

            # -----------------
            #  Train Generator
            # -----------------
            opt_g.zero_grad()

            # Sample noise
            z = th.randn((real_imgs.size(0), args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_imgs = net_g(z)

            # Loss measures generator's ability to fool the discriminator
            g_loss = crit_adv(net_d(gen_imgs), valid)
            g_loss.backward()
            opt_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            opt_d.zero_grad()

            real_loss = crit_adv(net_d(real_imgs), valid)
            fake_loss = crit_adv(net_d(gen_imgs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2.0

            d_loss.backward()
            opt_d.step()

            # ----------
            #  Logging
            # ----------
            batches_done = epoch * len(loader) + i
            if args.track:
                wandb.log(
                    {
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                        "epoch": epoch,
                        "batch": batches_done,
                    }
                )

            # Print exactly one line with substring "[Epoch" per batch (as required)
            print(f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(loader)}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]")

            # Save samples every sample_interval batches
            if batches_done % args.sample_interval == 0:
                samples = draw_batch(25)
                fig, axes = plt.subplots(5, 5, figsize=(8, 8))
                axes = axes.flatten()
                for j, tensor in enumerate(samples):
                    # tensor shape (1,H,W) or (H,W)
                    img = tensor.cpu().numpy().reshape(design_shape[0], design_shape[1])
                    axes[j].imshow(img, cmap="gray")
                    axes[j].set_xticks([])
                    axes[j].set_yticks([])
                plt.tight_layout()
                img_fname = f"images/{batches_done}.png"
                plt.savefig(img_fname)
                plt.close()
                if args.track:
                    wandb.log({"designs": wandb.Image(img_fname)})

    # After training loop, ensure g_loss/d_loss are available and numeric (they are tensors)
    # End of BLANK region.


# =====================================================================
# B8 -- Checkpoint  (PRESERVED -- contract: ckpt["generator"] holds the state_dict)
# =====================================================================
if args.save_model:
    ckpt_gen = {
        "epoch": epoch,
        "batches_done": batches_done,
        "generator": net_g.state_dict(),
        "optimizer_generator": opt_g.state_dict(),
        "loss": g_loss.item() if hasattr(g_loss, "item") else float(g_loss),
    }
    ckpt_disc = {
        "epoch": epoch,
        "batches_done": batches_done,
        "discriminator": net_d.state_dict(),
        "optimizer_discriminator": opt_d.state_dict(),
        "loss": d_loss.item() if hasattr(d_loss, "item") else float(d_loss),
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


# =====================================================================
# Module-level alias (PRESERVED -- Option A" from rename-map section 6).
# Eval companions import `Generator` by name; keep this line at the
# bottom of the file.
# =====================================================================
Generator = NetG
