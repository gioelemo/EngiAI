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
    def __init__(self, latent_dim: int, design_shape: tuple[int, int]):
        super().__init__()
        self.design_shape = design_shape
        out_dim = int(np.prod(design_shape))

        def block(in_feat: int, out_feat: int, normalize: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Linear(in_feat, out_feat)]
            if normalize:
                layers.append(nn.BatchNorm1d(out_feat, 0.8))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(latent_dim, 128, normalize=False),
            *block(128, 256),
            *block(256, 512),
            *block(512, 1024),
            nn.Linear(1024, out_dim),
            nn.Tanh(),
        )

    def forward(self, z: th.Tensor) -> th.Tensor:
        img = self.model(z)
        return img.view(img.size(0), *self.design_shape)


class NetD(nn.Module):
    def __init__(self, design_shape: tuple[int, int]):
        super().__init__()
        in_dim = int(np.prod(design_shape))
        self.model = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, img: th.Tensor) -> th.Tensor:
        img_flat = img.view(img.size(0), -1)
        return self.model(img_flat)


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

    os.makedirs("images", exist_ok=True)

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    adversarial_loss = th.nn.BCELoss()

    net_g = NetG(args.latent_dim, design_shape).to(device)
    net_d = NetD(design_shape).to(device)
    adversarial_loss.to(device)

    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    training_ds = th.utils.data.TensorDataset(training_ds["optimal_design"][:].flatten(1))
    dataloader = th.utils.data.DataLoader(training_ds, batch_size=args.batch_size, shuffle=True)

    optimizer_g = th.optim.Adam(net_g.parameters(), lr=args.lr_g, betas=(args.b1, args.b2))
    optimizer_d = th.optim.Adam(net_d.parameters(), lr=args.lr_d, betas=(args.b1, args.b2))

    @th.no_grad()
    def sample_designs(n_designs: int) -> th.Tensor:
        z = th.randn((n_designs, args.latent_dim), device=device, dtype=th.float)
        return net_g(z)

    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(dataloader):
            designs = data[0]

            valid = th.ones((designs.size(0), 1), requires_grad=False, device=device)
            fake = th.zeros((designs.size(0), 1), requires_grad=False, device=device)

            optimizer_g.zero_grad()
            z = th.randn((designs.size(0), args.latent_dim), device=device, dtype=th.float)
            gen_designs = net_g(z)
            g_loss = adversarial_loss(net_d(gen_designs), valid)
            g_loss.backward()
            optimizer_g.step()

            optimizer_d.zero_grad()
            real_loss = adversarial_loss(net_d(designs), valid)
            fake_loss = adversarial_loss(net_d(gen_designs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_d.step()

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
                print(
                    f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(dataloader)}] "
                    f"[D loss: {d_loss.item()}] [G loss: {g_loss.item()}]"
                )

                if batches_done % args.sample_interval == 0:
                    designs = sample_designs(25)
                    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
                    axes = axes.flatten()
                    for j, tensor in enumerate(designs):
                        img = tensor.detach().cpu().numpy()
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
                    ckpt_disc = {
                        "epoch": epoch,
                        "batches_done": batches_done,
                        "discriminator": net_d.state_dict(),
                        "optimizer_discriminator": optimizer_d.state_dict(),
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

    # B8 (preserved): save final generator under key "generator".
    if args.save_model:
        th.save({"generator": net_g.state_dict()}, "generator.pth")
    if args.track:
        wandb.finish()


# Module-level alias preserved so eval companions can `from <module> import Generator`.
Generator = NetG
