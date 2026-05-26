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


class NetG(nn.Module):
    """Fully convolutional DCGAN generator."""

    def __init__(self, latent_dim: int, design_shape: tuple[int, int]):
        super().__init__()
        self.design_shape = design_shape

        h, w = design_shape
        self.base_hw = (max(4, min(8, h // 4 or 4)), max(4, min(8, w // 4 or 4)))
        base_h, base_w = self.base_hw

        self.proj = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, kernel_size=(base_h, base_w), stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.main = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor) -> th.Tensor:
        if z.ndim == 2:
            z = z[:, :, None, None]
        x = self.proj(z)
        x = self.main(x)
        return nn.functional.interpolate(x, size=self.design_shape, mode="bilinear", align_corners=False)


class NetD(nn.Module):
    """Fully convolutional DCGAN discriminator."""

    def __init__(self, design_shape: tuple[int, int]):
        super().__init__()
        self.design_shape = design_shape

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.head = nn.Sequential(
            nn.Conv2d(256, 1, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        if x.ndim == 2:
            x = x[:, None, :, :]
        elif x.ndim == 3:
            x = x[:, None, :, :] if x.shape[1] != 1 else x
        x = nn.functional.interpolate(x, size=self.design_shape, mode="bilinear", align_corners=False)
        x = self.features(x)
        x = self.head(x)
        return x.mean(dim=(2, 3), keepdim=True)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape

    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

    os.makedirs("images", exist_ok=True)

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    net_g = NetG(args.latent_dim, design_shape).to(device)
    net_d = NetD(design_shape).to(device)

    criterion = nn.BCELoss().to(device)

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    training_ds = th.utils.data.TensorDataset(training_ds["optimal_design"][:].flatten(1))
    dataloader = th.utils.data.DataLoader(training_ds, batch_size=args.batch_size, shuffle=True)

    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_designs: int) -> th.Tensor:
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)
        return net_g(z)

    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(dataloader):
            real_designs = data[0].reshape(-1, 1, design_shape[0], design_shape[1])

            valid = th.ones((real_designs.size(0), 1, 1, 1), device=device)
            fake = th.zeros((real_designs.size(0), 1, 1, 1), device=device)

            optimizer_g.zero_grad(set_to_none=True)
            z = th.randn((real_designs.size(0), args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_designs = net_g(z)
            g_loss = criterion(net_d(gen_designs), valid)
            g_loss.backward()
            optimizer_g.step()

            optimizer_d.zero_grad(set_to_none=True)
            real_loss = criterion(net_d(real_designs), valid)
            fake_loss = criterion(net_d(gen_designs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_d.step()

            if args.track:
                batches_done = epoch * len(dataloader) + i
                wandb.log({"d_loss": d_loss.item(), "g_loss": g_loss.item(), "epoch": epoch, "batch": batches_done})
                print(
                    f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] "
                    f"[D loss: {d_loss.item()}] [G loss: {g_loss.item()}]"
                )

                if batches_done % args.sample_interval == 0:
                    samples = sample_designs(25)
                    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
                    axes = axes.flatten()
                    for j, tensor in enumerate(samples):
                        img = tensor.detach().cpu().numpy().reshape(design_shape[0], design_shape[1])
                        axes[j].imshow(img)
                        axes[j].set_xticks([])
                        axes[j].set_yticks([])
                    plt.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    plt.savefig(img_fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

                if args.save_model and epoch == args.n_epochs - 1 and i == len(dataloader) - 1:
                    ckpt_gen = {
                        "epoch": epoch,
                        "batches_done": batches_done,
                        "generator": net_g.state_dict(),
                        "optimizer_generator": optimizer_g.state_dict(),
                        "loss": g_loss.item(),
                    }
                    th.save(ckpt_gen, "generator.pth")
                    artifact_gen = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
                    artifact_gen.add_file("generator.pth")
                    wandb.log_artifact(artifact_gen, aliases=[f"seed_{args.seed}"])

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
