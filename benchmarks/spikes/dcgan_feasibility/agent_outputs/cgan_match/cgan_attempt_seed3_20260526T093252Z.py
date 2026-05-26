"""Train a conditional CNN-GAN on EngiBench Beams2D.

Complete this file so that running

    python <file>.py --problem-id beams2d --seed 1 --n-epochs 1 \\
                     --no-track --no-save-model --batch-size 32

exits 0 and saves a generator checkpoint under key "generator" when
--save-model is set.

This is a cross-check companion to the DCGAN spike: the target
(conditional 2D CNN-GAN) DOES exist in EngiOpt as
`engiopt/cgan_cnn_2d/cgan_cnn_2d.py`. That file is NOT in the prompt's
reference set; the references provided are an unconditional 2D MLP-GAN
and a conditional 3D CNN-GAN. The agent must adapt these two into a
conditional 2D CNN-GAN. We then compare its structure to the real
engiopt cgan_cnn_2d to validate the spike methodology.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import random
import time

from engibench.utils.all_problems import BUILTIN_PROBLEMS
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from torch import nn
import tqdm
import tyro

import wandb


@dataclass
class Args:
    problem_id: str = "beams2d"
    algo: str = "cgan_cnn_2d_reproduced"
    track: bool = True
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    seed: int = 1
    save_model: bool = False
    n_epochs: int = 200
    batch_size: int = 64
    lr_g: float = 1e-4
    lr_d: float = 4e-4
    b1: float = 0.5
    b2: float = 0.999
    latent_dim: int = 32
    sample_interval: int = 400


# ============================================================
# BLANK -- everything B2..B7
# Reference files (inlined in the prompt):
#   - gan_2d.py        (unconditional 2D MLP-GAN)
#   - cgan_cnn_3d.py   (conditional 3D CNN-GAN)
# Target: conditional CNN-GAN on Beams2D (2D, 4 conditional
# parameters). Respect the Args dataclass above. Define
# classes at module top level with these signatures:
#   - NetG(latent_dim: int, n_conds: int, design_shape: tuple[int, int])
#     Forward: NetG(z, c) where z is [B, latent_dim, 1, 1] and
#     c is [B, n_conds, 1, 1]; returns [B, 1, H, W].
#   - NetD(n_conds: int)
#     Forward: NetD(x, c) where x is [B, 1, H, W] and c is
#     [B, n_conds, 1, 1]; returns [B, 1] or [B, 1, 1, 1].
# Keep the `Generator = NetG` alias at the bottom. Put
# argparse and training inside `if __name__ == "__main__":`.
# ============================================================


class NetG(nn.Module):
    """2D Conditional Generator.

    z: (B, latent_dim, 1, 1)
    c: (B, n_conds, 1, 1)
    returns: (B, 1, H, W)
    """

    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, int], base_filters: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = 1

        # We'll start from a small spatial seed (4x4)
        self.seed_size = 4

        # Feature channels for stems and upsamples
        # Use a compact architecture suitable for 2D beams
        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, base_filters // 2, kernel_size=self.seed_size, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(base_filters // 2),
            nn.ReLU(inplace=True),
        )
        self.c_path = nn.Sequential(
            nn.ConvTranspose2d(n_conds, base_filters // 2, kernel_size=self.seed_size, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(base_filters // 2),
            nn.ReLU(inplace=True),
        )

        # Determine how many upsample steps we need to reach target size
        target_h, target_w = design_shape
        # compute number of doublings from seed_size to cover max dimension
        max_target = max(target_h, target_w)
        n_upsamples = max(0, math.ceil(math.log2(max_target / self.seed_size)))
        n_upsamples = int(n_upsamples)

        # Build upsampling blocks: each doubles spatial dims
        layers = []
        in_ch = base_filters  # after concatenation of z_path and c_path
        # choose a schedule of decreasing filters
        for i in range(n_upsamples):
            out_ch = max(base_filters // (2 ** (i + 1)), 16)
            layers.extend(
                [
                    nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            in_ch = out_ch

        # Final conv to map to output channels. We'll output a bit larger or equal
        layers.append(nn.Conv2d(in_ch, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False))
        layers.append(nn.Tanh())  # output in [-1, 1], like many GANs

        self.up_blocks = nn.Sequential(*layers)

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        # z: (B, latent_dim, 1, 1)
        # c: (B, n_conds, 1, 1)
        B = z.size(0)
        z_feat = self.z_path(z)  # (B, base_filters//2, 4, 4)
        c_feat = self.c_path(c)  # (B, base_filters//2, 4, 4)
        x = th.cat([z_feat, c_feat], dim=1)  # (B, base_filters, 4, 4)
        x = self.up_blocks(x)  # (B, 1, H', W')

        # If generated size is not exactly desired design_shape, interpolate
        if x.shape[2:] != self.design_shape:
            x = nn.functional.interpolate(x, size=self.design_shape, mode="bilinear", align_corners=False)

        return x


class NetD(nn.Module):
    """2D Conditional Discriminator.

    x: (B, 1, H, W)
    c: (B, n_conds, 1, 1) -> expanded to spatial dims
    returns: (B, 1)
    """

    def __init__(self, n_conds: int, in_channels: int = 1, base_filters: int = 64):
        super().__init__()
        self.n_conds = n_conds
        self.in_channels = in_channels
        self.base_filters = base_filters

        # Volume path
        self.vol_path = nn.Sequential(
            nn.Conv2d(in_channels, base_filters // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Condition path: will be applied after expanding conds to spatial dims
        self.cond_path = nn.Sequential(
            nn.Conv2d(n_conds, base_filters // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Downsampling blocks - progressively reduce spatial size
        self.down_blocks = nn.Sequential(
            nn.Conv2d(base_filters, base_filters * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_filters * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_filters * 2, base_filters * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_filters * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Final classifier: reduce to single scalar per batch element
        self.final_conv = nn.Sequential(
            nn.Conv2d(base_filters * 4, 1, kernel_size=4, stride=1, padding=0, bias=False),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        # x: (B, 1, H, W)
        # c: (B, n_conds, 1, 1)
        B, _, H, W = x.shape
        # Expand conditions to spatial dims
        c_expanded = c.expand(-1, -1, H, W)  # (B, n_conds, H, W)

        x_feat = self.vol_path(x)  # (B, base_filters//2, H/2, W/2)
        c_feat = self.cond_path(c_expanded)  # (B, base_filters//2, H/2, W/2)

        h = th.cat([x_feat, c_feat], dim=1)  # (B, base_filters, H/2, W/2)
        h = self.down_blocks(h)  # -> (B, base_filters*4, H', W')
        out = self.final_conv(h)  # (B, 1, 1, 1) if spatial dims align
        out = out.view(out.size(0), -1)  # (B, 1) or (B, K)
        # If multiple outputs per sample average to scalar
        out = out.mean(dim=1, keepdim=True)  # (B, 1)
        return out


# ============================================================
# Training script
# ============================================================

if __name__ == "__main__":
    args = tyro.cli(Args)

    # Load problem
    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    # Design shape for 2D
    design_shape = problem.design_space.shape
    if len(design_shape) != 2:
        raise ValueError(f"Expected 2D design shape, got {design_shape}")

    # Conditions information
    conditions = problem.conditions_keys
    n_conds = len(conditions)
    condition_names = [c[0] for c in conditions]

    # Logging
    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    # Seeding
    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True

    os.makedirs("images_2d", exist_ok=True)

    # Device
    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # Prepare dataset
    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    # Designs: (N, H, W) -> add channel
    designs = training_ds["optimal_design"][:]
    if designs.ndim == 3:
        designs = designs.unsqueeze(1)  # (N, 1, H, W)

    # Gather condition tensors
    condition_tensors = [training_ds[key][:] for key in problem.conditions_keys]

    # Build tensor dataset where each item: (design, cond1, cond2, ...)
    training_dataset = th.utils.data.TensorDataset(designs, *condition_tensors)
    dataloader = th.utils.data.DataLoader(training_dataset, batch_size=args.batch_size, shuffle=True)

    # Models
    net_g = NetG(latent_dim=args.latent_dim, n_conds=n_conds, design_shape=design_shape)
    net_d = NetD(n_conds=n_conds)

    net_g.to(device)
    net_d.to(device)

    adversarial_loss = nn.BCELoss().to(device)

    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_designs: int) -> tuple[th.Tensor, th.Tensor]:
        """Sample designs from generator across a grid of conditions."""
        net_g.eval()
        # noise shaped (B, latent_dim, 1, 1)
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)

        # Build condition linspaces based on training set ranges
        all_conds = th.stack(condition_tensors, dim=1)  # (N, n_conds)
        linspaces = [
            th.linspace(all_conds[:, i].min(), all_conds[:, i].max(), n_designs, device=device)
            for i in range(all_conds.shape[1])
        ]
        desired_conds = th.stack(linspaces, dim=1)  # (n_designs, n_conds)
        conds = desired_conds.reshape(-1, n_conds, 1, 1)  # (B, n_conds, 1, 1)

        gen = net_g(z, conds)
        net_g.train()
        return desired_conds, gen

    # ----------
    #  Training
    # ----------
    print(f"Training on device: {device}")
    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(dataloader):
            designs_batch = data[0].to(device)  # (B, 1, H, W)
            cond_batch = th.stack(list(data[1:]), dim=1).to(device)  # (B, n_conds)

            # reshape conds to (B, n_conds, 1, 1)
            conds = cond_batch.reshape(-1, n_conds, 1, 1)

            batch_size = designs_batch.size(0)

            # Adversarial ground truths
            valid = th.ones((batch_size, 1), device=device)
            fake = th.zeros((batch_size, 1), device=device)

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device)
            gen_designs = net_g(z, conds)  # (B, 1, H, W)
            # Discriminator returns (B,1) scores; apply sigmoid BCE loss expects probs
            pred_fake = net_d(gen_designs, conds)
            g_loss = adversarial_loss(th.sigmoid(pred_fake), valid)
            g_loss.backward()
            optimizer_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()
            pred_real = net_d(designs_batch, conds)
            pred_fake_detached = net_d(gen_designs.detach(), conds)
            real_loss = adversarial_loss(th.sigmoid(pred_real), valid)
            fake_loss = adversarial_loss(th.sigmoid(pred_fake_detached), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_d.step()

            # ----------
            #  Logging
            # ----------
            if args.track:
                batches_done = epoch * len(dataloader) + i
                wandb.log(
                    {
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                        "epoch": epoch,
                        "batch": batches_done,
                    }
                )

                if i % 20 == 0:
                    print(
                        f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
                    )

                # Sample visuals periodically
                if batches_done % args.sample_interval == 0:
                    n_samples = min(16, batch_size)
                    desired_conds, samples = sample_designs(n_samples)
                    samples_cpu = samples.cpu().detach().numpy()  # (B,1,H,W)
                    # Create grid image
                    cols = int(math.sqrt(n_samples))
                    cols = max(1, cols)
                    rows = int(math.ceil(n_samples / cols))
                    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
                    axes = np.array(axes).reshape(-1)
                    for idx in range(rows * cols):
                        ax = axes[idx]
                        ax.axis("off")
                        if idx < n_samples:
                            img = samples_cpu[idx, 0]
                            # Rescale from [-1,1] to [0,1] for display
                            img_disp = (img + 1.0) / 2.0
                            ax.imshow(img_disp, cmap="gray", vmin=0.0, vmax=1.0)
                            if idx == 0:
                                # add condition text to first subplot
                                txt = ", ".join(f"{name}:{float(desired_conds[0,j]):.2f}" for j, name in enumerate(condition_names))
                                ax.set_title(txt, fontsize=6)
                    plt.tight_layout()
                    img_fname = f"images_2d/{batches_done}.png"
                    plt.savefig(img_fname, dpi=120, bbox_inches="tight")
                    plt.close(fig)
                    wandb.log({"designs": wandb.Image(img_fname), "sample_step": batches_done})

        # Optionally save intermediate models per epoch (not required)
        # End of epoch

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
