# Update NetG to match arbitrary design_shape exactly by initial projection + interpol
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
    def __init__(self, latent_dim: int, n_conds: int, design_shape: tuple[int, int], num_filters: list[int] = [256, 128, 64, 32], out_channels: int = 1):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.out_channels = out_channels
        self.design_shape = design_shape

        H, W = design_shape
        # start from quarter resolution
        self.init_h = max(1, (H + 3) // 4)
        self.init_w = max(1, (W + 3) // 4)

        hidden_ch = num_filters[0]
        self.fc = nn.Linear(latent_dim + n_conds, hidden_ch * self.init_h * self.init_w)

        self.conv_blocks = nn.Sequential(
            nn.Conv2d(hidden_ch, num_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters[3]),
            nn.ReLU(True),
        )

        self.conv_out = nn.Sequential(
            nn.Conv2d(num_filters[3], out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        B = z.shape[0]
        z_flat = z.view(B, -1)
        c_flat = c.view(B, -1)
        x = th.cat((z_flat, c_flat), dim=1)
        x = self.fc(x)
        x = x.view(B, -1, self.init_h, self.init_w)
        x = self.conv_blocks(x)
        out = self.conv_out(x)
        # ensure exact design_shape
        H, W = self.design_shape
        if out.shape[2] != H or out.shape[3] != W:
            out = th.nn.functional.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return out


class NetD(nn.Module):
    def __init__(self, n_conds: int, in_channels: int = 1, num_filters: list[int] = [32, 64, 128, 256], out_channels: int = 1):
        super().__init__()
        self.n_conds = n_conds
        input_ch = in_channels + n_conds

        self.model = nn.Sequential(
            nn.Conv2d(input_ch, num_filters[0], kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_filters[0], num_filters[1], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[1]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_filters[1], num_filters[2], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[2]),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(num_filters[2], num_filters[3], kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(num_filters[3]),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Adaptive pooling to (1,1) then 1x1 conv to scalar
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.final_conv = nn.Conv2d(num_filters[3], out_channels, kernel_size=1)
        self.out_act = nn.Sigmoid()

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        B = x.shape[0]
        H, W = x.shape[2], x.shape[3]
        if c.dim() == 2:
            c = c.view(B, -1, 1, 1).expand(-1, -1, H, W)
        elif c.dim() == 3:
            c = c.view(B, -1, 1, 1).expand(-1, -1, H, W)
        elif c.dim() == 4:
            if c.shape[2] == 1 and c.shape[3] == 1:
                c = c.expand(-1, -1, H, W)
            elif c.shape[2] != H or c.shape[3] != W:
                c = th.nn.functional.interpolate(c, size=(H, W), mode='nearest')

        x_in = th.cat((x, c), dim=1)
        feat = self.model(x_in)
        pooled = self.pool(feat)
        out = self.final_conv(pooled)
        out = self.out_act(out)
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

    crit_adv = th.nn.BCELoss()

    net_g = NetG(latent_dim=args.latent_dim, n_conds=n_conds, design_shape=design_shape)
    net_d = NetD(n_conds)

    net_g.to(device)
    net_d.to(device)
    crit_adv.to(device)

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    training_ds = th.utils.data.TensorDataset(
        training_ds["optimal_design"][:].flatten(1), *[training_ds[key][:] for key in problem.conditions_keys]
    )
    loader = th.utils.data.DataLoader(
        training_ds,
        batch_size=args.batch_size,
        shuffle=True,
    )

    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    @th.no_grad()
    def draw_batch(n_designs: int) -> tuple[th.Tensor, th.Tensor]:
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)
        linspaces = [
            th.linspace(conds[:, i].min(), conds[:, i].max(), n_designs, device=device) for i in range(conds.shape[1])
        ]
        desired_conds = th.stack(linspaces, dim=1)
        gen_imgs = net_g(z, desired_conds.reshape(-1, conds.shape[1], 1, 1))
        return desired_conds, gen_imgs

    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(loader):
            designs = data[0]
            conds = th.stack((data[1:]), dim=1).reshape(-1, n_conds, 1, 1)
            valid = th.ones((designs.size(0), 1), requires_grad=False, device=device)
            fake = th.zeros((designs.size(0), 1), requires_grad=False, device=device)

            opt_g.zero_grad()
            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device, dtype=th.float)
            gen_designs = net_g(z, conds)
            g_loss = crit_adv(net_d(gen_designs, conds)[:, 0, 0], valid)
            g_loss.backward()
            opt_g.step()

            opt_d.zero_grad()
            real_loss = crit_adv(
                net_d(designs.reshape(-1, 1, design_shape[0], design_shape[1]), conds)[:, 0, 0], valid
            )
            fake_loss = crit_adv(net_d(gen_designs.detach(), conds)[:, 0, 0], fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            opt_d.step()

            if args.track:
                batches_done = epoch * len(loader) + i
                wandb.log({"d_loss": d_loss.item(), "g_loss": g_loss.item(), "epoch": epoch, "batch": batches_done})
                print(f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(loader)}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]")
                if batches_done % args.sample_interval == 0:
                    desired_conds, designs = draw_batch(25)
                    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
                    axes = axes.flatten()
                    for j, tensor in enumerate(designs):
                        img = tensor.cpu().numpy().reshape(design_shape[0], design_shape[1])
                        dc = desired_conds[j].cpu()
                        axes[j].imshow(img)
                        title = [(problem.conditions_keys[i], f"{dc[i]:.2f}") for i in range(n_conds)]
                        title_string = "\n ".join(f"{condition}: {value}" for condition, value in title)
                        axes[j].title.set_text(title_string)
                        axes[j].set_xticks([])
                        axes[j].set_yticks([])
                    plt.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    plt.savefig(img_fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

    if args.save_model:
        ckpt_gen = {"generator": net_g.state_dict(), "loss": g_loss.item()}
        ckpt_disc = {"discriminator": net_d.state_dict(), "loss": d_loss.item()}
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

# sample adapter

def sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device):
    if isinstance(conditions_tensor, np.ndarray):
        conditions = th.from_numpy(conditions_tensor).float()
    else:
        conditions = conditions_tensor

    if conditions.dim() == 1:
        conditions = conditions.unsqueeze(0).expand(n_samples, -1)
    elif conditions.dim() == 2 and conditions.shape[0] != n_samples:
        if conditions.shape[0] < n_samples:
            repeat_times = int(np.ceil(n_samples / conditions.shape[0]))
            conditions = conditions.repeat(repeat_times, 1)[:n_samples]
        else:
            conditions = conditions[:n_samples]

    conditions = conditions.to(device).float()

    if isinstance(model, type):
        net = model(latent_dim=latent_dim, n_conds=conditions.shape[1], design_shape=design_shape).to(device)
    else:
        net = model
        net.to(device)

    net.eval()
    with th.no_grad():
        z = th.randn((n_samples, latent_dim, 1, 1), device=device)
        conds = conditions.view(n_samples, -1, 1, 1)
        out = net(z, conds)
        H, W = design_shape
        out = th.nn.functional.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        out = out.squeeze(1).clamp(0.0, 1.0)
    return out
