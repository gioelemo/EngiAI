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

        self.z_stem = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.c_stem = nn.Sequential(
            nn.ConvTranspose2d(n_conds, 128, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.main = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1, bias=False),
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
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        if z.dim() == 2:
            z = z[:, :, None, None]
        if c.dim() == 2:
            c = c[:, :, None, None]
        z_feat = self.z_stem(z)
        c_feat = self.c_stem(c)
        x = th.cat([z_feat, c_feat], dim=1)
        out = self.main(x)
        if out.shape[-2:] != self.design_shape:
            out = nn.functional.interpolate(out, size=self.design_shape, mode="bilinear", align_corners=False)
        return out


class NetD(nn.Module):
    def __init__(self, n_conds: int):
        super().__init__()
        self.x_stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.c_stem = nn.Sequential(
            nn.Conv2d(n_conds, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.main = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        if c.dim() == 2:
            c = c[:, :, None, None]
        c_expanded = c.expand(-1, -1, *x.shape[2:])
        x_feat = self.x_stem(x)
        c_feat = self.c_stem(c_expanded)
        h = th.cat([x_feat, c_feat], dim=1)
        h = self.main(h)
        out = self.head(h)
        return out.view(out.size(0), -1)


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape
    if len(design_shape) != 2:
        raise ValueError(f"Expected 2D design shape, got {design_shape}")

    conditions = problem.conditions_keys
    n_conds = len(conditions)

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

    adversarial_loss = nn.BCELoss()

    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds).to(device)
    adversarial_loss.to(device)

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    designs = training_ds["optimal_design"][:]
    if designs.dim() == 3:
        designs = designs.unsqueeze(1)
    condition_tensors = [training_ds[key][:] for key in problem.conditions_keys]
    conds = th.stack(condition_tensors, dim=1)

    if designs.shape[-2:] != design_shape:
        designs = nn.functional.interpolate(designs.float(), size=design_shape, mode="bilinear", align_corners=False)
    else:
        designs = designs.float()

    if designs.min() >= 0.0 and designs.max() <= 1.0:
        designs = designs * 2.0 - 1.0

    training_ds_torch = th.utils.data.TensorDataset(designs, conds)
    dataloader = th.utils.data.DataLoader(
        training_ds_torch,
        batch_size=args.batch_size,
        shuffle=True,
    )

    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    os.makedirs("images", exist_ok=True)

    @th.no_grad()
    def sample_designs(n_designs: int) -> th.Tensor:
        net_g.eval()
        z = th.randn((n_designs, args.latent_dim), device=device, dtype=th.float)
        cond_sample = conds[:n_designs]
        out = net_g(z, cond_sample)
        net_g.train()
        return out

    for epoch in tqdm.trange(args.n_epochs):
        for i, (real_designs, real_conds) in enumerate(dataloader):
            real_designs = real_designs.to(device)
            real_conds = real_conds.to(device).float()

            valid = th.ones((real_designs.size(0), 1), device=device)
            fake = th.zeros((real_designs.size(0), 1), device=device)

            optimizer_g.zero_grad()
            z = th.randn((real_designs.size(0), args.latent_dim), device=device)
            gen_designs = net_g(z, real_conds)
            g_loss = adversarial_loss(net_d(gen_designs, real_conds), valid)
            g_loss.backward()
            optimizer_g.step()

            optimizer_d.zero_grad()
            real_loss = adversarial_loss(net_d(real_designs, real_conds), valid)
            fake_loss = adversarial_loss(net_d(gen_designs.detach(), real_conds), fake)
            d_loss = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            optimizer_d.step()

            batches_done = epoch * len(dataloader) + i
            if args.track:
                wandb.log(
                    {
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                        "epoch": epoch,
                        "batch": batches_done,
                    }
                )

                if batches_done % args.sample_interval == 0:
                    samples = sample_designs(25).detach().cpu()
                    fig, axes = __import__("matplotlib.pyplot").pyplot.subplots(5, 5, figsize=(12, 12))
                    axes = axes.flatten()
                    for j, tensor in enumerate(samples):
                        img = tensor.squeeze(0).numpy()
                        axes[j].imshow(img, cmap="gray")
                        axes[j].set_xticks([])
                        axes[j].set_yticks([])
                    __import__("matplotlib.pyplot").pyplot.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    __import__("matplotlib.pyplot").pyplot.savefig(img_fname)
                    __import__("matplotlib.pyplot").pyplot.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

        if args.save_model and epoch == args.n_epochs - 1:
            th.save(
                {
                    "epoch": epoch,
                    "batches_done": epoch * len(dataloader) + len(dataloader) - 1,
                    "generator": net_g.state_dict(),
                    "optimizer_generator": optimizer_g.state_dict(),
                    "loss": g_loss.item(),
                    "design_shape": design_shape,
                    "n_conds": n_conds,
                    "args": vars(args),
                },
                "generator.pth",
            )
            th.save(
                {
                    "epoch": epoch,
                    "batches_done": epoch * len(dataloader) + len(dataloader) - 1,
                    "discriminator": net_d.state_dict(),
                    "optimizer_discriminator": optimizer_d.state_dict(),
                    "loss": d_loss.item(),
                    "design_shape": design_shape,
                    "n_conds": n_conds,
                    "args": vars(args),
                },
                "discriminator.pth",
            )
            if args.track:
                artifact_gen = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
                artifact_gen.add_file("generator.pth")
                artifact_disc = wandb.Artifact(f"{args.problem_id}_{args.algo}_discriminator", type="model")
                artifact_disc.add_file("discriminator.pth")
                wandb.log_artifact(artifact_gen, aliases=[f"seed_{args.seed}"])
                wandb.log_artifact(artifact_disc, aliases=[f"seed_{args.seed}"])

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
