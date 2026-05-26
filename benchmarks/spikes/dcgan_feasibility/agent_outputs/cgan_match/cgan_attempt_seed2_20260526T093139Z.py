"""Train a conditional CNN-GAN on EngiBench Beams2D.

Complete this file so that running

    python <file>.py --problem-id beams2d --seed 1 --n-epochs 1 \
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
    """2D conditional generator.

    Inputs:
        z: (B, latent_dim, 1, 1)
        c: (B, n_conds, 1, 1)
    Output:
        (B, 1, H, W) where (H, W) == design_shape
    """

    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, int], base_filters: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape

        # We'll build from a small spatial seed (4x4) and upsample with ConvTranspose2d
        # Feature channels chosen to be moderate for 2D beams problem
        f0 = base_filters * 4  # e.g., 512
        # Stem for z and c: produce 4x4 feature maps each, then concat
        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, f0 // 2, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(f0 // 2),
            nn.ReLU(inplace=True),
        )
        self.c_path = nn.Sequential(
            nn.ConvTranspose2d(n_conds, f0 // 2, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(f0 // 2),
            nn.ReLU(inplace=True),
        )

        # Upsampling blocks: 4->8->16->32 (adjustable)
        self.up_blocks = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(f0, f0 // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f0 // 2),
            nn.ReLU(inplace=True),
            # 8x8 -> 16x16
            nn.ConvTranspose2d(f0 // 2, f0 // 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f0 // 4),
            nn.ReLU(inplace=True),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(f0 // 4, f0 // 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f0 // 8),
            nn.ReLU(inplace=True),
            # 32x32 -> 64x64
            nn.ConvTranspose2d(f0 // 8, f0 // 16, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f0 // 16),
            nn.ReLU(inplace=True),
            # Final conv to 1 channel, keep spatial size
            nn.Conv2d(f0 // 16, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),  # output in [-1,1]
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        # Ensure shapes: z (B, latent, 1,1), c (B, n_conds,1,1)
        z_feat = self.z_path(z)  # (B, f0//2, 4,4)
        c_feat = self.c_path(c)  # (B, f0//2, 4,4)
        x = th.cat([z_feat, c_feat], dim=1)  # (B, f0, 4,4)
        out = self.up_blocks(x)  # (B, 1, maybe 64,64)
        # If output size doesn't match desired design_shape, crop or pad center
        _, _, H_out, W_out = out.shape
        H_target, W_target = self.design_shape
        if (H_out, W_out) != (H_target, W_target):
            # If output larger -> center crop
            if H_out >= H_target and W_out >= W_target:
                start_h = (H_out - H_target) // 2
                start_w = (W_out - W_target) // 2
                out = out[:, :, start_h : start_h + H_target, start_w : start_w + W_target]
            else:
                # Pad to target
                pad_h = max(0, H_target - H_out)
                pad_w = max(0, W_target - W_out)
                # pad tuple (left,right,top,bottom)
                left = pad_w // 2
                right = pad_w - left
                top = pad_h // 2
                bottom = pad_h - top
                out = th.nn.functional.pad(out, (left, right, top, bottom), mode="constant", value=0.0)
        return out


class NetD(nn.Module):
    """2D conditional discriminator.

    Inputs:
        x: (B, 1, H, W)
        c: (B, n_conds, 1, 1)
    Output:
        (B, 1) logits in [0,1] after sigmoid (we will apply BCE loss)
    """

    def __init__(self, n_conds: int, base_filters: int = 64):
        super().__init__()
        self.n_conds = n_conds
        f0 = base_filters
        # Volume path
        self.vol_path = nn.Sequential(
            nn.Conv2d(1, f0 // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Condition path: expand condition to spatial dims inside forward
        self.cond_path = nn.Sequential(
            nn.Conv2d(n_conds, f0 // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Downsample stack
        self.down_blocks = nn.Sequential(
            nn.Conv2d(f0, f0, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f0),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(f0, f0 * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f0 * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(f0 * 2, f0 * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f0 * 4),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Final classification conv to 1x1 output
        self.final = nn.Conv2d(f0 * 4, 1, kernel_size=4, stride=1, padding=0, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        # x: (B,1,H,W), c: (B, n_conds, 1,1)
        B = x.size(0)
        # expand condition to match spatial dims of x
        _, _, H, W = x.shape
        c_expanded = c.expand(-1, -1, H, W)  # (B, n_conds, H, W)
        x_feat = self.vol_path(x)  # downsampled
        c_feat = self.cond_path(c_expanded)
        h = th.cat([x_feat, c_feat], dim=1)
        h = self.down_blocks(h)
        out = self.final(h)  # (B,1,1,1) or small spatial
        out = out.view(B, -1).mean(dim=1, keepdim=True)  # collapse to (B,1)
        out = self.sig(out)
        return out


# ============================================================
# End BLANK
# ============================================================


if __name__ == "__main__":
    args = tyro.cli(Args)

    # Load problem
    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    # Design shape should be 2D
    design_shape = problem.design_space.shape
    if len(design_shape) != 2:
        raise ValueError(f"Expected 2D design shape, got {design_shape}")

    # Conditions keys handling (some problems store tuples)
    raw_conditions = problem.conditions_keys
    # Normalize keys to strings if they are tuples (take first entry)
    cond_keys = [k if isinstance(k, str) else (k[0] if isinstance(k, (list, tuple)) and len(k) > 0 else str(k)) for k in raw_conditions]
    n_conds = len(cond_keys)

    # Logging
    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    # Seeding
    th.manual_seed(args.seed)
    np.random.default_rng(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True

    os.makedirs("images_2d", exist_ok=True)

    # Device selection
    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # Loss
    adversarial_loss = th.nn.BCELoss()

    # Initialize networks
    net_g = NetG(latent_dim=args.latent_dim, n_conds=n_conds, design_shape=design_shape)
    net_d = NetD(n_conds=n_conds)

    net_g.to(device)
    net_d.to(device)
    adversarial_loss.to(device)

    # Prepare dataset
    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    # Extract designs and add channel dim
    designs = training_ds["optimal_design"][:]  # (N,H,W) or (N,H,W)
    if len(designs.shape) == 3:
        designs = designs.unsqueeze(1)  # (N,1,H,W)

    # Extract condition tensors in order
    condition_tensors = []
    for k in cond_keys:
        if k in training_ds:
            condition_tensors.append(training_ds[k][:])
        else:
            # Fallback: try the raw_conditions entry if that indexing works
            try:
                condition_tensors.append(training_ds[k][:])
            except Exception:
                # create zeros fallback
                condition_tensors.append(th.zeros((designs.shape[0],), device=device))

    # Ensure condition tensors are 1D (N,) and on CPU tensors for DataLoader (we'll move to device later)
    condition_tensors = [t.detach().cpu() for t in condition_tensors]
    designs_cpu = designs.detach().cpu()

    # Build TensorDataset: (designs, cond1, cond2, ...)
    tensor_ds = th.utils.data.TensorDataset(designs_cpu, *condition_tensors)
    dataloader = th.utils.data.DataLoader(tensor_ds, batch_size=args.batch_size, shuffle=True)

    # Optimizers
    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_designs: int) -> tuple[th.Tensor, th.Tensor]:
        """Sample n designs from the generator and produce corresponding condition grid."""
        net_g.eval()
        # Sample noise
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)
        # Build condition linspaces from dataset stats (on CPU)
        all_conditions = th.stack(condition_tensors, dim=1) if len(condition_tensors) > 0 else th.empty((designs_cpu.shape[0], 0), device=device)
        if all_conditions.numel() == 0:
            conds = th.zeros((n_designs, 0), device=device)
        else:
            linspaces = [
                th.linspace(all_conditions[:, i].min(), all_conditions[:, i].max(), n_designs, device=device)
                for i in range(all_conditions.shape[1])
            ]
            conds = th.stack(linspaces, dim=1).to(device)
        conds_in = conds.reshape(-1, n_conds, 1, 1) if n_conds > 0 else conds.reshape(-1, 0, 1, 1)
        gen = net_g(z, conds_in)
        net_g.train()
        return conds, gen

    # ----------
    #  Training
    # ----------
    print(f"Using device: {device}")
    print(f"Design shape: {design_shape}")
    print(f"Number of conditions: {n_conds}")

    for epoch in tqdm.trange(args.n_epochs):
        for i, batch in enumerate(dataloader):
            # batch: (designs, cond1, cond2, ...)
            batch_designs = batch[0].to(device)  # (B,1,H,W)
            if n_conds > 0:
                conds_list = [b for b in batch[1:1 + n_conds]]
                conds = th.stack(conds_list, dim=1).to(device)  # (B, n_conds)
            else:
                conds = th.empty((batch_designs.size(0), 0), device=device)

            # reshape conditions to (B,n_conds,1,1)
            conds_in = conds.reshape(-1, n_conds, 1, 1) if n_conds > 0 else conds.reshape(-1, 0, 1, 1)

            batch_size = batch_designs.size(0)
            valid = th.ones((batch_size, 1), requires_grad=False, device=device)
            fake = th.zeros((batch_size, 1), requires_grad=False, device=device)

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_designs = net_g(z, conds_in)
            # Discriminator expects (B,1,H,W) and conds_in
            g_pred = net_d(gen_designs, conds_in)
            g_loss = adversarial_loss(g_pred, valid)
            g_loss.backward()
            optimizer_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()
            real_pred = net_d(batch_designs, conds_in)
            fake_pred = net_d(gen_designs.detach(), conds_in)
            real_loss = adversarial_loss(real_pred, valid)
            fake_loss = adversarial_loss(fake_pred, fake)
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
                    print(f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")

                # Sample visualizations periodically
                batches_done = epoch * len(dataloader) + i
                if batches_done % args.sample_interval == 0:
                    conds_sample, designs_sample = sample_designs(16)
                    # Save a grid image: layouts 4x4
                    import matplotlib.pyplot as plt

                    imgs = designs_sample.detach().cpu().numpy()
                    # imgs shape: (N,1,H,W)
                    N = imgs.shape[0]
                    cols = 4
                    rows = int(np.ceil(N / cols))
                    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
                    axes = np.atleast_2d(axes)
                    for idx in range(rows * cols):
                        r = idx // cols
                        c = idx % cols
                        ax = axes[r, c]
                        ax.axis("off")
                        if idx < N:
                            im = imgs[idx, 0]
                            ax.imshow(im, cmap="Reds_r", vmin=-1, vmax=1)
                    plt.tight_layout()
                    img_fname = f"images_2d/{batches_done}.png"
                    plt.savefig(img_fname, dpi=150, bbox_inches="tight")
                    plt.close()
                    wandb.log({"designs_2d": wandb.Image(img_fname), "sample_step": batches_done})

        # Optionally save model at last epoch
        if args.save_model and epoch == args.n_epochs - 1:
            th.save({"generator": net_g.state_dict()}, "generator.pth")

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
