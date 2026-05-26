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


class NetG(nn.Module):
    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, int]):
        super().__init__()
        self.design_shape = design_shape
        self.h, self.w = design_shape
        if self.h % 16 != 0 or self.w % 16 != 0:
            raise ValueError(f"Expected design shape divisible by 16, got {design_shape}")

        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.c_path = nn.Sequential(
            nn.ConvTranspose2d(n_conds, 256, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.up_blocks = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        z = z.view(z.size(0), z.size(1), 1, 1)
        c = c.view(c.size(0), c.size(1), 1, 1)
        z_feat = self.z_path(z)
        c_feat = self.c_path(c)
        x = th.cat([z_feat, c_feat], dim=1)
        return self.up_blocks(x)


class NetD(nn.Module):
    def __init__(self, n_conds: int):
        super().__init__()
        self.vol_path = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.cond_path = nn.Sequential(
            nn.Conv2d(n_conds, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down_blocks = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.final_conv = nn.Sequential(
            nn.Conv2d(256, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        c_expanded = c.expand(-1, -1, *x.shape[2:])
        x_feat = self.vol_path(x)
        c_feat = self.cond_path(c_expanded)
        h = th.cat([x_feat, c_feat], dim=1)
        h = self.down_blocks(h)
        out = self.final_conv(h)
        return out.view(out.size(0), -1)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape
    if len(design_shape) != 2:
        raise ValueError(f"Expected 2D design shape, got {design_shape}")

    conditions = getattr(problem, "conditions_keys", [])
    n_conds = len(conditions)
    if n_conds == 0:
        raise ValueError("Conditional CNN-GAN requires problem.conditions_keys to be non-empty")

    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    os.makedirs("images", exist_ok=True)

    adversarial_loss = nn.BCELoss()

    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds).to(device)
    adversarial_loss = adversarial_loss.to(device)

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    designs = training_ds["optimal_design"][:]
    if designs.ndim == 3:
        designs = designs.unsqueeze(1)
    condition_tensors = [training_ds[key][:] for key in conditions]
    conds = th.stack(condition_tensors, dim=1).reshape(-1, n_conds, 1, 1)

    dataset = th.utils.data.TensorDataset(designs, conds)
    dataloader = th.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_designs: int) -> th.Tensor:
        net_g.eval()
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)
        all_conditions = th.stack(condition_tensors, dim=1)
        linspaces = [
            th.linspace(all_conditions[:, i].min(), all_conditions[:, i].max(), n_designs, device=device)
            for i in range(all_conditions.shape[1])
        ]
        desired_conds = th.stack(linspaces, dim=1).reshape(n_designs, n_conds, 1, 1)
        out = net_g(z, desired_conds)
        net_g.train()
        return out

    for epoch in tqdm.trange(args.n_epochs):
        for i, (real_designs, real_conds) in enumerate(dataloader):
            batch_size = real_designs.size(0)
            if real_designs.ndim == 3:
                real_designs = real_designs.unsqueeze(1)

            valid = th.ones((batch_size, 1), device=device)
            fake = th.zeros((batch_size, 1), device=device)

            # Train generator
            opt_g.zero_grad()
            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device)
            gen_designs = net_g(z, real_conds)
            g_loss = adversarial_loss(net_d(gen_designs, real_conds), valid)
            g_loss.backward()
            opt_g.step()

            # Train discriminator
            opt_d.zero_grad()
            real_loss = adversarial_loss(net_d(real_designs, real_conds), valid)
            fake_loss = adversarial_loss(net_d(gen_designs.detach(), real_conds), fake)
            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            opt_d.step()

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

                if batches_done % args.sample_interval == 0:
                    samples = sample_designs(25)
                    fig, axes = __import__("matplotlib.pyplot").pyplot.subplots(5, 5, figsize=(12, 12))
                    axes = axes.flatten()
                    for j, tensor in enumerate(samples):
                        img = tensor.squeeze(0).detach().cpu().numpy()
                        axes[j].imshow(img, cmap="gray")
                        axes[j].set_xticks([])
                        axes[j].set_yticks([])
                    __import__("matplotlib.pyplot").pyplot.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    __import__("matplotlib.pyplot").pyplot.savefig(img_fname)
                    __import__("matplotlib.pyplot").pyplot.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

                print(
                    f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] "
                    f"[D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
                )

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
