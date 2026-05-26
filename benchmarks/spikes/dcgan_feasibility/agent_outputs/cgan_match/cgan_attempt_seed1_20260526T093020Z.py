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
import os
import random
import time

from engibench.utils.all_problems import BUILTIN_PROBLEMS
import numpy as np
import torch as th
from torch import nn
import torch.nn.functional as F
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

    Produces a single-channel 2D design given noise z and condition c.

    z: (B, latent_dim, 1, 1)
    c: (B, n_conds, 1, 1)
    output: (B, 1, H, W) where (H, W) == design_shape (approximately;
            will be interpolated to exact size).
    """

    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, int]):
        super().__init__()
        self.design_shape = design_shape
        # number of feature maps in successive upsampling stages
        self.num_filters = [256, 128, 64, 32]

        # stem for noise z -> start as 4x4 feature map
        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, self.num_filters[0] // 2, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.num_filters[0] // 2),
            nn.ReLU(inplace=True),
        )

        # stem for condition c -> also produce 4x4 feature map
        self.c_path = nn.Sequential(
            nn.ConvTranspose2d(n_conds, self.num_filters[0] // 2, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.num_filters[0] // 2),
            nn.ReLU(inplace=True),
        )

        # upsampling pipeline: 4x4 -> 8x8 -> 16x16 -> 32x32 (-> upsample to target)
        self.up_blocks = nn.Sequential(
            nn.ConvTranspose2d(self.num_filters[0], self.num_filters[1], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.num_filters[1]),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(self.num_filters[1], self.num_filters[2], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.num_filters[2]),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(self.num_filters[2], self.num_filters[3], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.num_filters[3]),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.num_filters[3], 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        # Expect shapes: z (B, latent_dim, 1, 1), c (B, n_conds, 1, 1)
        if z.dim() == 2:
            z = z.view(z.size(0), z.size(1), 1, 1)
        if c.dim() == 2:
            c = c.view(c.size(0), c.size(1), 1, 1)

        z_feat = self.z_path(z)  # (B, num_filters[0]//2, 4, 4)
        c_feat = self.c_path(c)  # (B, num_filters[0]//2, 4, 4)

        h = th.cat([z_feat, c_feat], dim=1)  # (B, num_filters[0], 4, 4)
        out = self.up_blocks(h)  # (B, 1, Hpred, Wpred)

        # Resize to desired design shape if necessary
        _, _, H_out, W_out = out.shape
        H_target, W_target = self.design_shape
        if (H_out, W_out) != (H_target, W_target):
            out = F.interpolate(out, size=(H_target, W_target), mode="bilinear", align_corners=False)
        return out


class NetD(nn.Module):
    """2D conditional discriminator.

    x: (B, 1, H, W)
    c: (B, n_conds, 1, 1)
    returns: (B, 1) - real/fake logits in [0,1] after Sigmoid in training code
    """

    def __init__(self, n_conds: int):
        super().__init__()
        # initial feature sizes
        nf = [32, 64, 128, 256]

        # process image
        self.vol_path = nn.Sequential(
            nn.Conv2d(1, nf[0] // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # process condition (will be expanded to spatial size before use)
        self.cond_path = nn.Sequential(
            nn.Conv2d(n_conds, nf[0] // 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # downsampling blocks after concatenation
        self.down_blocks = nn.Sequential(
            nn.Conv2d(nf[0], nf[1], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(nf[1]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf[1], nf[2], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(nf[2]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(nf[2], nf[3], kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(nf[3]),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # final classifier: reduces to single scalar
        # kernel_size will be set to whatever spatial size is remaining; we use 4 to attempt to get 1x1
        self.final_conv = nn.Conv2d(nf[3], 1, kernel_size=4, stride=1, padding=0, bias=False)

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        # x: (B, 1, H, W)
        # c: (B, n_conds, 1, 1)
        if c.dim() == 2:
            c = c.view(c.size(0), c.size(1), 1, 1)
        # Expand condition to spatial dims
        H, W = x.shape[2], x.shape[3]
        c_exp = c.expand(-1, -1, H, W)

        x_feat = self.vol_path(x)  # reduced spatial dims
        c_feat = self.cond_path(c_exp)  # processed conds

        h = th.cat([x_feat, c_feat], dim=1)
        h = self.down_blocks(h)

        # If spatial dims are smaller than 4x4, adapt by global pooling
        if h.shape[2] < 4 or h.shape[3] < 4:
            # global average to 1x1
            h = F.adaptive_avg_pool2d(h, (1, 1))
            out = th.zeros((h.size(0), 1, 1, 1), device=h.device)
            # project to scalar via a 1x1 conv implemented as linear
            out = self.final_conv(
                F.pad(h, (1, 1, 1, 1), mode="constant", value=0)
            )  # pad to 4x4 then final_conv -> 1x1 if kernel_size=4
        else:
            out = self.final_conv(h)

        # out: (B, 1, 1, 1) -> squeeze to (B, 1)
        out = out.view(out.size(0), -1)
        return out


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG


if __name__ == "__main__":
    args = tyro.cli(Args)

    # Load problem
    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    # design shape for 2D: should be (H, W)
    design_shape = problem.design_space.shape
    if len(design_shape) != 2:
        raise ValueError(f"Expected 2D design shape, got {design_shape}")

    # conditions
    conditions = problem.conditions_keys
    n_conds = len(conditions)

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

    print(f"Using device: {device}")
    print(f"Design shape: {design_shape}, n_conds: {n_conds}")

    # Loss function
    adversarial_loss = nn.BCELoss()

    # Initialize models
    net_g = NetG(latent_dim=args.latent_dim, n_conds=n_conds, design_shape=design_shape)
    net_d = NetD(n_conds=n_conds)

    net_g.to(device)
    net_d.to(device)
    adversarial_loss.to(device)

    # Configure data loader
    training_ds = problem.dataset.with_format("torch", device=device)["train"]

    # Extract designs and conditions
    designs = training_ds["optimal_design"][:]  # (N, H, W) or (N, 1, H, W)
    # Ensure channel dimension
    if designs.dim() == 3:
        designs = designs.unsqueeze(1)  # (N, 1, H, W)

    # Get condition tensors in the order of problem.conditions_keys
    condition_tensors = [training_ds[key][:] for key in problem.conditions_keys]

    # Build dataset tuple: designs, cond1, cond2, ...
    tensor_list = [designs] + condition_tensors
    training_ds = th.utils.data.TensorDataset(*tensor_list)
    dataloader = th.utils.data.DataLoader(training_ds, batch_size=args.batch_size, shuffle=True)

    # Optimizers
    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    # helper sampler
    @th.no_grad()
    def sample_designs(n_designs: int) -> th.Tensor:
        net_g.eval()
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)
        # create condition grid by linearly spacing each condition across dataset
        if condition_tensors:
            all_conds = th.stack(condition_tensors, dim=1)  # (N, n_conds)
            linspaces = [
                th.linspace(all_conds[:, i].min(), all_conds[:, i].max(), n_designs, device=device)
                for i in range(all_conds.shape[1])
            ]
            desired_conds = th.stack(linspaces, dim=1)  # (n_designs, n_conds)
            desired_conds = desired_conds.view(n_designs, n_conds, 1, 1)
        else:
            desired_conds = th.zeros((n_designs, 0, 1, 1), device=device)
        gen = net_g(z, desired_conds)
        net_g.train()
        return desired_conds, gen

    # ----------
    #  Training
    # ----------
    print("Starting 2D conditional CNN-GAN training...")

    for epoch in tqdm.trange(args.n_epochs):
        for i, batch in enumerate(dataloader):
            # batch: (designs, cond1, cond2, ...)
            designs_b = batch[0]  # (B, 1, H, W)
            cond_list = batch[1:]
            # stack conditions: (B, n_conds)
            if cond_list:
                conds = th.stack(cond_list, dim=1).to(device)
            else:
                conds = th.zeros((designs_b.size(0), 0), device=device)

            # Move designs to device (they should already be on device from with_format)
            designs_b = designs_b.to(device)

            batch_size = designs_b.size(0)

            # Adversarial ground truths
            valid = th.ones((batch_size, 1), requires_grad=False, device=device)
            fake = th.zeros((batch_size, 1), requires_grad=False, device=device)

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device)
            gen_designs = net_g(z, conds.view(batch_size, n_conds, 1, 1) if n_conds > 0 else conds)

            pred_fake = net_d(gen_designs, conds.view(batch_size, n_conds, 1, 1) if n_conds > 0 else conds)
            # flatten preds to (B,1)
            pred_fake = pred_fake.view(batch_size, -1)
            g_loss = adversarial_loss(pred_fake, valid)
            g_loss.backward()
            optimizer_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            pred_real = net_d(designs_b, conds.view(batch_size, n_conds, 1, 1) if n_conds > 0 else conds)
            pred_real = pred_real.view(batch_size, -1)
            real_loss = adversarial_loss(pred_real, valid)

            pred_fake_det = net_d(gen_designs.detach(), conds.view(batch_size, n_conds, 1, 1) if n_conds > 0 else conds)
            pred_fake_det = pred_fake_det.view(batch_size, -1)
            fake_loss = adversarial_loss(pred_fake_det, fake)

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

                if i % 50 == 0:
                    print(
                        f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
                    )

                if (epoch * len(dataloader) + i) % args.sample_interval == 0:
                    desired_conds, samples = sample_designs(min(16, batch_size))
                    # save a small grid
                    # convert to CPU numpy images in range [-1,1] (Tanh) or [0,1] depending on dataset
                    imgs = (samples.detach().cpu().numpy() + 1.0) / 2.0  # map to [0,1] assuming Tanh
                    # save a simple numpy file as artifact (no plotting dependencies)
                    fname = f"images_2d/{epoch}_{i}.npz"
                    np.savez_compressed(fname, images=imgs, conds=desired_conds.cpu().numpy())
                    wandb.log({"designs_npz": wandb.Artifact(fname, type="dataset")})  # best-effort artifact

        # save model checkpoints at end of training if requested
        if args.save_model and epoch == args.n_epochs - 1:
            # saved below as B8 requires only generator key, but also save discriminator optionally
            th.save({"generator": net_g.state_dict()}, "generator.pth")
            th.save({"discriminator": net_d.state_dict()}, "discriminator.pth")
            if args.track:
                artifact_g = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
                artifact_g.add_file("generator.pth")
                artifact_d = wandb.Artifact(f"{args.problem_id}_{args.algo}_discriminator", type="model")
                artifact_d.add_file("discriminator.pth")
                wandb.log_artifact(artifact_g, aliases=[f"seed_{args.seed}"])
                wandb.log_artifact(artifact_d, aliases=[f"seed_{args.seed}"])

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
