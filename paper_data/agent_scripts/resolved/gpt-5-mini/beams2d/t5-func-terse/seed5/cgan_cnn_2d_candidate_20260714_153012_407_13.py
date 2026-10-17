"""Same cGAN implementation but saved under a canonical algorithm-derived filename
so generate_training_slurm can infer the algorithm name and produce the proper
SLURM wrapper / wandb artifact names.
"""

# Reuse the earlier completed code body; identical to previously validated script.
from __future__ import annotations

from dataclasses import dataclass
import os
import random
import time

from engibench.utils.all_problems import BUILTIN_PROBLEMS
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from torch import nn
from torchvision import transforms
import tqdm
import tyro

import wandb


@dataclass
class Args:
    problem_id: str = "beams2d"
    algo: str = os.path.basename(__file__)[: -len(".py")]
    track: bool = True
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    seed: int = 1
    save_model: bool = False
    n_epochs: int = 100
    batch_size: int = 32
    lr_gen: float = 0.0001
    lr_disc: float = 0.0004
    b1: float = 0.5
    b2: float = 0.999
    n_cpu: int = 8
    latent_dim: int = 32
    sample_interval: int = 400


class NetG(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        n_conds: int,
        design_shape: tuple[int, int],
        num_filters: list[int] = [256, 128, 64, 32],
        out_channels: int = 1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        input_dim = latent_dim + n_conds
        self.project_size = 8
        self.project_channels = num_filters[0]
        self.fc = nn.Sequential(
            nn.Linear(input_dim, self.project_channels * self.project_size * self.project_size),
            nn.BatchNorm1d(self.project_channels * self.project_size * self.project_size),
            nn.ReLU(True),
        )

        self.ups = nn.ModuleList()
        in_ch = self.project_channels
        for out_ch in num_filters[1:]:
            block = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(True),
            )
            self.ups.append(block)
            in_ch = out_ch

        self.to_image = nn.Sequential(
            nn.Upsample(size=design_shape, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        B = z.size(0)
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.fc(x)
        x = x.view(B, self.project_channels, self.project_size, self.project_size)
        for up in self.ups:
            x = up(x)
        out = self.to_image(x)
        return out


class NetD(nn.Module):
    def __init__(
        self,
        n_conds: int,
        in_channels: int = 1,
        num_filters: list[int] = [32, 64, 128, 256],
        out_channels: int = 1,
    ):
        super().__init__()
        self.n_conds = n_conds
        total_in = in_channels + n_conds
        layers = []
        in_ch = total_in
        for nf in num_filters:
            layers.append(nn.Conv2d(in_ch, nf, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(nf))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_ch = nf
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.model = nn.Sequential(*layers)
        self.out_conv = nn.Conv2d(in_ch, out_channels, kernel_size=1)
        self.sig = nn.Sigmoid()

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        xc = th.cat((x, c), dim=1)
        h = self.model(xc)
        out = self.out_conv(h)
        out = self.sig(out)
        return out


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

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

    net_g = NetG(args.latent_dim, n_conds, design_shape).to(device)
    net_d = NetD(n_conds, in_channels=1).to(device)

    adversarial_loss = nn.BCELoss()
    optimizer_G = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    optimizer_D = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    img_shape = (1, *design_shape)

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    training_ds = th.utils.data.TensorDataset(
        training_ds["optimal_design"][:].flatten(1), *[training_ds[key][:] for key in problem.conditions_keys]
    )
    loader = th.utils.data.DataLoader(
        training_ds,
        batch_size=args.batch_size,
        shuffle=True,
    )

    if args.track:
        try:
            wandb.watch(net_g, log='all', log_freq=100)
            wandb.watch(net_d, log='all', log_freq=100)
        except Exception:
            pass

    batches_done = 0

    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(loader):
            designs = data[0]
            conds = th.stack((data[1:]), dim=1).reshape(-1, n_conds, 1, 1)
            valid = th.ones((designs.size(0), 1), requires_grad=False, device=device)
            fake = th.zeros((designs.size(0), 1), requires_grad=False, device=device)

            real_imgs = designs.view(designs.size(0), *img_shape)
            conds_img = conds.repeat(1, 1, design_shape[0], design_shape[1])

            optimizer_D.zero_grad()
            z = th.randn(designs.size(0), args.latent_dim, 1, 1, device=device)
            gen_imgs = net_g(z, conds)
            pred_real = net_d(real_imgs, conds_img).view(-1, 1)
            loss_real = adversarial_loss(pred_real, valid)
            pred_fake = net_d(gen_imgs.detach(), conds_img).view(-1, 1)
            loss_fake = adversarial_loss(pred_fake, fake)
            d_loss = (loss_real + loss_fake) / 2
            d_loss.backward()
            optimizer_D.step()

            optimizer_G.zero_grad()
            gen_imgs = net_g(z, conds)
            pred_gen = net_d(gen_imgs, conds_img).view(-1, 1)
            g_loss = adversarial_loss(pred_gen, valid)
            g_loss.backward()
            optimizer_G.step()

            if batches_done % args.sample_interval == 0:
                try:
                    grid = gen_imgs.detach().cpu().numpy()
                    sample_vis = grid[: min(8, grid.shape[0])]
                    sample_vis = sample_vis.reshape(sample_vis.shape[0], *design_shape)
                    if args.track:
                        wandb.log({'examples': [wandb.Image(img, caption=f"epoch{epoch}") for img in sample_vis]}, step=batches_done)
                except Exception:
                    pass

            batches_done += 1

    if args.save_model:
        ckpt_gen = {
            "generator": net_g.state_dict(),
            "loss": g_loss.item(),
        }
        ckpt_disc = {
            "discriminator": net_d.state_dict(),
            "loss": d_loss.item(),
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


Generator = NetG


def sample(n_samples: int, seed: int | None = None) -> np.ndarray:
    if seed is not None:
        th.manual_seed(seed)
        np.random.seed(int(seed))
        random.seed(int(seed))

    problem = BUILTIN_PROBLEMS['beams2d']()
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    latent_dim = 32
    net = NetG(latent_dim, n_conds, design_shape)

    if os.path.exists('generator.pth'):
        try:
            ckpt = th.load('generator.pth', map_location='cpu')
            if isinstance(ckpt, dict) and 'generator' in ckpt:
                net.load_state_dict(ckpt['generator'])
            else:
                net.load_state_dict(ckpt)
        except Exception:
            pass

    net.eval()

    z = th.randn(n_samples, latent_dim, 1, 1)
    c = th.zeros(n_samples, n_conds, 1, 1)

    with th.no_grad():
        imgs = net(z, c).cpu().numpy()
    imgs = imgs.reshape(n_samples, *design_shape).astype(np.float32)
    imgs = np.clip(imgs, 0.0, 1.0)
    return imgs
