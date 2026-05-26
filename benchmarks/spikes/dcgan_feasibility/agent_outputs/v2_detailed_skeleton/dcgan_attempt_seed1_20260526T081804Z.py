"""Train an unconditional DCGAN on EngiBench Beams2D.

T5 skeleton for the journal-extension feasibility spike (Apr 24 go/no-go gate, see
extension_report.pdf section 10).

Goal: complete the two BLANK regions so this file is a working, runnable
DCGAN training script.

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

Module-level layout (DO NOT CHANGE):
  - `Args`, `NetG`, `NetD`, and the `Generator = NetG` alias MUST live at
    module top level so the file can be imported without running training.
  - Argparse / training / B8 (the preserved checkpoint block below) MUST
    live inside `if __name__ == "__main__":`. The skeleton's B8 block is
    already inside that guard -- keep it there.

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
# B1a -- Imports & Args  (PRESERVED, module top level)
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
# BLANK A -- B3: model class definitions  (MODULE TOP LEVEL)
#
# Define `class NetG(nn.Module)` and `class NetD(nn.Module)` here at module
# top level so the file is importable without running training.
#
#   * NetG(latent_dim: int, design_shape: tuple[int, int])
#     Forward: z [B, latent_dim, 1, 1] -> out [B, 1, H, W] in (0, 1).
#     DCGAN-style: ConvTranspose2d stack with BatchNorm2d + ReLU, final
#     Tanh or Sigmoid mapped into (0, 1). Use the cgan_cnn_2d Generator as
#     the architectural reference but DROP the condition path (no n_conds,
#     no c_path, no concat of c_feat). Use a torchvision Resize at the end
#     to match design_shape if your stack outputs a different (H, W).
#
#   * NetD(design_shape: tuple[int, int])
#     Forward: x [B, 1, H, W] -> out [B, 1] in (0, 1).
#     DCGAN-style: Conv2d stack with BatchNorm2d + LeakyReLU(0.2), final
#     Sigmoid; squeeze spatial dims so the output is [B, 1].
# =====================================================================
class NetG(nn.Module):
    def __init__(self, latent_dim: int, design_shape: tuple[int, int], num_filters: list[int] = [256, 128, 64, 32]):
        """
        DCGAN-like generator (unconditional).
        - latent_dim: dimensionality of z
        - design_shape: (H, W) of desired output
        """
        super().__init__()
        self.design_shape = design_shape
        # Stem: z -> 7x7 feature map
        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, num_filters[0], kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(num_filters[0]),
            nn.ReLU(inplace=True),
        )
        # Upsampling blocks (7x7 -> 13x13 -> 25x25 -> 50x50 -> 100x100)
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
            # 50x50 -> 100x100
            nn.ConvTranspose2d(num_filters[3], 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Sigmoid(),  # ensure outputs are in (0,1)
        )

    def forward(self, z: th.Tensor) -> th.Tensor:
        """
        z: [B, latent_dim, 1, 1]
        returns: [B, 1, H, W] with values in (0,1)
        """
        x = self.z_path(z)  # -> (B, C, 7, 7)
        x = self.up_blocks(x)  # -> (B, 1, maybe 100, maybe close)
        # Resize to desired design_shape
        out = th.nn.functional.interpolate(x, size=(self.design_shape[0], self.design_shape[1]), mode="bilinear", align_corners=False)
        return out


class NetD(nn.Module):
    def __init__(self, design_shape: tuple[int, int], num_filters: list[int] = [32, 64, 128, 256]):
        """
        DCGAN-like discriminator (unconditional).
        - design_shape provided for API compatibility; internal convs expect ~100x100,
          so inputs are interpolated to 100x100 before processing (matching the generator stack).
        """
        super().__init__()
        # initial conv: image -> downsample
        self.img_path = nn.Sequential(
            nn.Conv2d(1, num_filters[0], kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # down blocks (50->25->13->7)
        self.down_blocks = nn.Sequential(
            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[1]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[2]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(num_filters[3]),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # final conv 7x7 -> 1x1
        self.final_conv = nn.Sequential(nn.Conv2d(num_filters[3], 1, kernel_size=7, stride=1, padding=0, bias=False), nn.Sigmoid())

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        x: [B, 1, H, W]
        returns: [B, 1] in (0,1)
        """
        # Interpolate to 100x100 to match conv-stack receptive fields
        x = th.nn.functional.interpolate(x, size=(100, 100), mode="bilinear", align_corners=False)
        h = self.img_path(x)  # -> (B, C, 50, 50)
        h = self.down_blocks(h)  # -> (B, C', 7, 7)
        out = self.final_conv(h)  # -> (B, 1, 1, 1)
        return out.view(out.size(0), -1)  # -> (B, 1)


if __name__ == "__main__":
    # =====================================================================
    # BLANK B -- B1b, B1c, B2, B4-B7  (INSIDE __main__)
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
    # Required locals at the end of training (consumed by B8 below):
    #   net_g, opt_g, g_loss, net_d, opt_d, d_loss, epoch, batches_done, args
    # =====================================================================
    args = tyro.cli(Args)

    # Problem and seeding
    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape

    # Logging init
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

    # Initialize nets
    net_g = NetG(args.latent_dim, design_shape)
    net_d = NetD(design_shape)

    net_g.to(device)
    net_d.to(device)
    crit_adv.to(device)

    # Data loader (unconditional)
    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    # Ensure designs have channel dim: (N, H, W) -> (N, 1, H, W)
    designs_tensor = training_ds["optimal_design"][:]
    if designs_tensor.ndim == 3:
        designs_tensor = designs_tensor.unsqueeze(1)
    elif designs_tensor.ndim == 4 and designs_tensor.shape[1] != 1:
        # If there's an existing channel dimension with different channels, reduce/unsqueeze
        # but normally beams2d will be (N, H, W).
        designs_tensor = designs_tensor.mean(dim=1, keepdim=True)
    loader = th.utils.data.DataLoader(th.utils.data.TensorDataset(designs_tensor), batch_size=args.batch_size, shuffle=True)

    # Optimizers
    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def draw_batch(n: int) -> th.Tensor:
        """Sample n designs from the generator and return CPU tensor [n,1,H,W]."""
        prev_mode_g = net_g.training
        net_g.eval()
        z = th.randn((n, args.latent_dim, 1, 1), device=device, dtype=th.float)
        gen = net_g(z)
        net_g.train(prev_mode_g)
        return gen.detach().cpu()

    # ----------
    #  Training
    # ----------
    batches_done = 0
    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(loader):
            # data is a tuple of one element
            designs = data[0].to(device)

            batch_size = designs.size(0)
            # Adversarial ground truths
            valid = th.ones((batch_size, 1), requires_grad=False, device=device)
            fake = th.zeros((batch_size, 1), requires_grad=False, device=device)

            # -----------------
            #  Train Generator
            # -----------------
            opt_g.zero_grad()
            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_designs = net_g(z)
            # discriminator returns (B,1)
            g_out = net_d(gen_designs)
            g_loss = crit_adv(g_out, valid)
            g_loss.backward()
            opt_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            opt_d.zero_grad()
            real_out = net_d(designs)
            real_loss = crit_adv(real_out, valid)
            fake_out = net_d(gen_designs.detach())
            fake_loss = crit_adv(fake_out, fake)
            d_loss = (real_loss + fake_loss) / 2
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

            # Print single-line progress containing "[Epoch"
            print(f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(loader)}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]")

            # Visualize / save samples occasionally
            if batches_done % args.sample_interval == 0:
                samples = draw_batch(25)  # CPU tensor [25,1,H,W]
                import matplotlib.pyplot as plt

                fig, axes = plt.subplots(5, 5, figsize=(8, 8))
                axes = axes.flatten()
                for j, tensor in enumerate(samples):
                    img = tensor.squeeze(0).numpy()  # -> (H, W)
                    axes[j].imshow(img, cmap="gray")
                    axes[j].set_xticks([])
                    axes[j].set_yticks([])
                plt.tight_layout()
                img_fname = f"images/{batches_done}.png"
                plt.savefig(img_fname)
                plt.close()
                if args.track:
                    wandb.log({"designs": wandb.Image(img_fname)})

    # End training loop; variables required by B8 are in scope:
    # net_g, opt_g, g_loss, net_d, opt_d, d_loss, epoch, batches_done, args


    # =====================================================================
    # B8 -- Checkpoint  (PRESERVED, inside __main__).
    # Contract: ckpt["generator"] holds the generator's state_dict.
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
# Module-level alias  (PRESERVED -- Option A" from rename-map section 6).
# Eval companions import `Generator` by name; keep this line at the
# bottom of the file at module top level (NOT inside __main__).
# =====================================================================
Generator = NetG
