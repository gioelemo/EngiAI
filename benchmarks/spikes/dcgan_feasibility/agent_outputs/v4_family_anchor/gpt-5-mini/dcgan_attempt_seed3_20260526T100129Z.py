"""Train an unconditional DCGAN on EngiBench Beams2D.

Complete this file so that running

    python <file>.py --problem-id beams2d --seed 1 --n-epochs 1 \\
                     --no-track --no-save-model --batch-size 32

exits 0 and saves a generator checkpoint under key "generator" when
--save-model is set.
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
    algo: str = "dcgan_cnn_2d"
    track: bool = True
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    seed: int = 1
    save_model: bool = False
    n_epochs: int = 200
    batch_size: int = 64
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    b1: float = 0.5
    b2: float = 0.999
    latent_dim: int = 100
    sample_interval: int = 400


# ============================================================
# BLANK -- everything B2..B7
# Reference files (inlined in the prompt):
#   - cgan_cnn_2d.py
#   - gan_2d.py
# Target: an unconditional DEEP CONVOLUTIONAL GAN (DCGAN) on
# Beams2D -- both networks must be fully convolutional with
# no `nn.Linear` layers in the main architecture (a single
# final scalar projection in the discriminator is acceptable).
# Respect the Args dataclass above. Define classes named
# exactly `NetG` and `NetD` at module top level so the
# `Generator = NetG` alias at the bottom of this file resolves.
# Put argparse and the training body inside
# `if __name__ == "__main__":`.
# ============================================================

class NetG(nn.Module):
    """DCGAN-style Generator.

    Accepts z of shape (B, latent_dim, 1, 1) and produces (B, 1, H, W).
    The internal upsampling builds a 100x100 image and then we resize
    to the target design_shape to accommodate arbitrary problem sizes.
    """

    def __init__(self, latent_dim: int, design_shape: tuple[int, int], ngf: int = 256):
        super().__init__()
        self.design_shape = design_shape
        # Stem: from (latent_dim,1,1) -> (ngf//2, 7, 7)
        # We use kernel_size=7 to obtain a 7x7 feature map as in reference.
        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, ngf // 2, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(ngf // 2),
            nn.ReLU(inplace=True),
        )

        # After stem we'll have channels = ngf//2. We'll expand to ngf and upsample.
        # Build upsampling blocks to go 7 -> 13 -> 25 -> 50 -> 100
        self.up_blocks = nn.Sequential(
            # 7x7 -> 13x13
            nn.ConvTranspose2d(ngf // 2, ngf // 2, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(ngf // 2),
            nn.ReLU(inplace=True),
            # 13x13 -> 25x25
            nn.ConvTranspose2d(ngf // 2, ngf // 4, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm2d(ngf // 4),
            nn.ReLU(inplace=True),
            # 25x25 -> 50x50
            nn.ConvTranspose2d(ngf // 4, ngf // 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ngf // 8),
            nn.ReLU(inplace=True),
            # 50x50 -> 100x100
            nn.ConvTranspose2d(ngf // 8, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

        # final resize to target design_shape will be done in forward using torch.nn.functional.interpolate
        self._resize = nn.Upsample(size=(100, 100), mode="bilinear", align_corners=False)  # placeholder; we will use interpolate with target

    def forward(self, z: th.Tensor) -> th.Tensor:
        # z: (B, latent_dim, 1, 1)
        h = self.z_path(z)  # -> (B, ngf//2, 7, 7)
        out = self.up_blocks(h)  # -> (B, 1, 100, 100)
        # Resize to desired shape
        out = nn.functional.interpolate(out, size=self.design_shape, mode="bilinear", align_corners=False)
        return out


class NetD(nn.Module):
    """DCGAN-style Discriminator.

    Accepts images (B, 1, H, W). We resize to 100x100 internally, then
    apply convolutional downsampling to produce a scalar per sample.
    """

    def __init__(self, ndf: int = 64):
        super().__init__()
        # We'll resize incoming images to 100x100 in forward()
        # Architecture: 100x100 -> 50 -> 25 -> 13 -> 7 -> 1
        self.model = nn.Sequential(
            # input is (1,100,100) -> (ndf,50,50)
            nn.Conv2d(1, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 50 -> 25
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # 25 -> 13
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # 13 -> 7
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # final 7x7 -> 1x1
            nn.Conv2d(ndf * 8, 1, kernel_size=7, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, img: th.Tensor) -> th.Tensor:
        # img: (B, 1, H, W) (H,W arbitrary)
        img = nn.functional.interpolate(img, size=(100, 100), mode="bilinear", align_corners=False)
        out = self.model(img)  # -> (B, 1, 1, 1)
        return out.view(out.size(0), -1)  # -> (B, 1)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape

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

    # Loss
    adversarial_loss = nn.BCELoss()

    # Initialize models
    net_g = NetG(latent_dim=args.latent_dim, design_shape=design_shape)
    net_d = NetD()

    net_g.to(device)
    net_d.to(device)
    adversarial_loss.to(device)

    # Configure data loader
    ds = problem.dataset.with_format("torch", device=device)["train"]
    imgs = ds["optimal_design"][:]  # expect shape (N, H, W) or (N, C, H, W)
    # Ensure channel dimension
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)  # (N, 1, H, W)
    elif imgs.ndim == 4 and imgs.shape[1] != 1:
        # If there is some unexpected channel shape, try to collapse to single channel by mean
        imgs = imgs.mean(dim=1, keepdim=True)
    training_ds = th.utils.data.TensorDataset(imgs)
    dataloader = th.utils.data.DataLoader(training_ds, batch_size=args.batch_size, shuffle=True)

    # Optimizers
    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_designs: int) -> th.Tensor:
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)
        return net_g(z)

    # ----------
    #  Training
    # ----------
    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(dataloader):
            real_imgs = data[0].to(device)

            batch_size = real_imgs.size(0)
            valid = th.ones((batch_size, 1), requires_grad=False, device=device)
            fake = th.zeros((batch_size, 1), requires_grad=False, device=device)

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()

            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_imgs = net_g(z)

            g_pred = net_d(gen_imgs)  # (B,1)
            g_loss = adversarial_loss(g_pred, valid)

            g_loss.backward()
            optimizer_g.step()

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            real_pred = net_d(real_imgs)
            real_loss = adversarial_loss(real_pred, valid)

            fake_pred = net_d(gen_imgs.detach())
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

                # sample images periodically
                if batches_done % args.sample_interval == 0:
                    n = min(25, batch_size)
                    samples = sample_designs(n)  # (n,1,H,W)
                    # Save grid image
                    import matplotlib.pyplot as plt

                    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
                    axes = axes.flatten()
                    for j in range(25):
                        ax = axes[j]
                        if j < samples.size(0):
                            img = samples[j, 0].cpu().numpy()
                            ax.imshow(img, cmap="viridis")
                        ax.set_xticks([])
                        ax.set_yticks([])
                    plt.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    plt.savefig(img_fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

                # Optionally save at the very end of training inside the loop
                if args.save_model and epoch == args.n_epochs - 1 and i == len(dataloader) - 1:
                    ckpt = {
                        "epoch": epoch,
                        "batches_done": batches_done,
                        "generator": net_g.state_dict(),
                        "optimizer_generator": optimizer_g.state_dict(),
                        "loss": g_loss.item(),
                    }
                    th.save(ckpt, "generator_epoch_final.pth")
                    if args.track:
                        artifact = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
                        artifact.add_file("generator_epoch_final.pth")
                        wandb.log_artifact(artifact, aliases=[f"seed_{args.seed}"])

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
