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
        self.init_h = 4
        self.init_w = 4

        def deconv_block(in_ch: int, out_ch: int, *, bn: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)
            ]
            if bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.c_path = nn.Sequential(
            nn.ConvTranspose2d(n_conds, 128, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        self.model = nn.Sequential(
            *deconv_block(256, 128),
            *deconv_block(128, 64),
            *deconv_block(64, 32),
            nn.Conv2d(32, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        z = z.view(z.size(0), z.size(1), 1, 1)
        c = c.view(c.size(0), c.size(1), 1, 1)
        z_feat = self.z_path(z)
        c_feat = self.c_path(c)
        x = th.cat([z_feat, c_feat], dim=1)
        out = self.model(x)

        target_h, target_w = self.design_shape
        if out.shape[-2:] != (target_h, target_w):
            out = th.nn.functional.interpolate(out, size=(target_h, target_w), mode="bilinear", align_corners=False)
        return out


class NetD(nn.Module):
    def __init__(self, n_conds: int):
        super().__init__()

        def block(in_ch: int, out_ch: int, *, bn: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [
                nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)
            ]
            if bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.vol_path = nn.Sequential(
            *block(1, 32, bn=False),
            *block(32, 64),
        )
        self.c_path = nn.Sequential(
            *block(n_conds, 32, bn=False),
            *block(32, 64),
        )

        self.model = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 1, kernel_size=4, stride=1, padding=0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        c_expanded = c.expand(-1, -1, *x.shape[2:])
        x_feat = self.vol_path(x)
        c_feat = self.c_path(c_expanded)
        h = th.cat([x_feat, c_feat], dim=1)
        out = self.model(h)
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
    condition_names = [cond[0] for cond in conditions]

    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
            save_code=True,
            name=run_name,
        )

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds).to(device)

    criterion = nn.BCELoss().to(device)
    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    design_key = "optimal_design" if "optimal_design" in training_ds.column_names else "design"
    real_designs = training_ds[design_key][:]
    if real_designs.ndim == 3:
        real_designs = real_designs.unsqueeze(1)
    elif real_designs.ndim == 4 and real_designs.shape[1] != 1:
        real_designs = real_designs[:, :1, ...]

    cond_tensors = [training_ds[key][:] for key in problem.conditions_keys]
    cond_stack = th.stack(cond_tensors, dim=1).to(device)
    training_ds = th.utils.data.TensorDataset(real_designs, *cond_tensors)
    dataloader = th.utils.data.DataLoader(training_ds, batch_size=args.batch_size, shuffle=True)

    os.makedirs("images", exist_ok=True)

    @th.no_grad()
    def sample_designs(n_designs: int) -> tuple[th.Tensor, th.Tensor]:
        net_g.eval()
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)
        idx = th.randint(0, cond_stack.shape[0], (n_designs,), device=device)
        c = cond_stack[idx].reshape(n_designs, n_conds, 1, 1)
        samples = net_g(z, c)
        net_g.train()
        return c.squeeze(-1).squeeze(-1), samples

    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(dataloader):
            real_imgs = data[0].to(device)
            if real_imgs.ndim == 3:
                real_imgs = real_imgs.unsqueeze(1)

            conds = th.stack(data[1:], dim=1).to(device).reshape(-1, n_conds, 1, 1)

            batch_size = real_imgs.size(0)
            valid = th.ones((batch_size, 1), device=device)
            fake = th.zeros((batch_size, 1), device=device)

            opt_g.zero_grad(set_to_none=True)
            z = th.randn((batch_size, args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_imgs = net_g(z, conds)
            g_loss = criterion(net_d(gen_imgs, conds), valid)
            g_loss.backward()
            opt_g.step()

            opt_d.zero_grad(set_to_none=True)
            real_loss = criterion(net_d(real_imgs, conds), valid)
            fake_loss = criterion(net_d(gen_imgs.detach(), conds), fake)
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
                if i % 10 == 0:
                    print(
                        f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] "
                        f"[D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]"
                    )

                if batches_done % args.sample_interval == 0:
                    c_samp, samp = sample_designs(25)
                    import matplotlib.pyplot as plt

                    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
                    axes = axes.flatten()
                    for j, tensor in enumerate(samp):
                        img = tensor[0].detach().cpu().numpy()
                        axes[j].imshow(img, cmap="gray")
                        axes[j].set_xticks([])
                        axes[j].set_yticks([])
                        if j < len(condition_names):
                            axes[j].set_title(condition_names[j % len(condition_names)])
                    plt.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    plt.savefig(img_fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
