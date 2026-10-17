import dataclasses
import os
import random
import time

import numpy as np
import torch as th
import tyro
import wandb
from engibench.utils.all_problems import BUILTIN_PROBLEMS


@dataclasses.dataclass
class Args:
    problem_id: str = "beams2d"
    algo: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    n_epochs: int = 100
    batch_size: int = 32
    sample_interval: int = 400
    latent_dim: int = 32
    track: bool = False
    save_model: bool = False
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "novel"
    lr: float = 1e-3
    beta: float = 1e-4


CONTRACT = {
    "family": "novel",
    "model_class": "Generator",
    "conditioning_layout": "spatial_4d",
    "checkpoint_filename": "model.pth",
    "checkpoint_key": "model",
    "artifact_suffix": "model",
    "sample_args": [
        "model", "conditions", "n_samples", "latent_dim", "design_shape", "device",
    ],
    "latent_dim": 32,
}

import torch.nn as nn
import torch.nn.functional as F

_LAYOUTS = {
    "spatial_4d": lambda c: c.reshape(c.shape[0], -1, 1, 1),
    "flat_2d": lambda c: c.reshape(c.shape[0], -1),
    "seq_3d": lambda c: c.reshape(c.shape[0], 1, -1),
    "none": lambda c: c,
}


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        self.out_dim = int(self.design_shape[0] * self.design_shape[1])

        # condition projector (expects spatial_4d input: B, n_conds, 1, 1)
        self.cond_proj = nn.Sequential(
            nn.Conv2d(self.n_conds, 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=1),
            nn.ReLU(),
        )

        dec_in = self.latent_dim + 32
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, self.out_dim),
        )

        enc_in = self.out_dim + self.n_conds
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, self.latent_dim * 2),
        )

        self.register_buffer("latent_means", th.zeros(self.latent_dim))
        self.register_buffer("latent_m2", th.ones(self.latent_dim))
        self.register_buffer("latent_count", th.tensor(1.0))

    def forward(self, z, conditions):
        c = self.cond_proj(conditions)
        c = c.view(c.shape[0], -1)
        inp = th.cat([z, c], dim=1)
        x = self.decoder(inp)
        x = th.sigmoid(x)
        x = x.view(-1, *self.design_shape)
        return x

    def encode(self, real_flat, conditions_flat):
        inp = th.cat([real_flat, conditions_flat], dim=1)
        h = self.encoder(inp)
        mu, logvar = h.chunk(2, dim=1)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def update_latent_stats(self, z):
        with th.no_grad():
            zmean = z.mean(dim=0)
            zvar = z.var(dim=0, unbiased=False)
            n = self.latent_count.item()
            self.latent_means.mul_(n / (n + 1.0)).add_(zmean / (n + 1.0))
            self.latent_m2.mul_(n / (n + 1.0)).add_(zvar / (n + 1.0))
            self.latent_count.add_(1.0)

    def generate_from_latent(self, z, conditions):
        return self.forward(z, conditions)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    B = conditions.shape[0]
    n = int(n_samples)
    sel = min(B, n)
    cs = conditions[:sel].to(device)
    z = th.randn(sel, int(latent_dim), device=device)
    with th.no_grad():
        out = model.generate_from_latent(z, cs)
        out = out.clamp(0.0, 1.0)
    if n > sel:
        extra = n - sel
        idx = th.randint(0, B, (extra,))
        ecs = conditions[idx].to(device)
        ez = th.randn(extra, int(latent_dim), device=device)
        with th.no_grad():
            eout = model.generate_from_latent(ez, ecs).clamp(0.0, 1.0)
        out = th.cat([out, eout], dim=0)
    return out


def log_design_grid(model, conditions, latent_dim, design_shape,
                    conditions_keys, device):
    if os.environ.get("WANDB_MODE", "").lower() == "offline":
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(25, conditions.shape[0])
    routed = _LAYOUTS[CONTRACT["conditioning_layout"]](conditions[:n])
    avail = {"model": model, "conditions": routed, "conditions_tensor": routed,
             "n_samples": n, "latent_dim": latent_dim,
             "design_shape": design_shape, "device": device}
    designs = sample(**{k: avail[k] for k in CONTRACT["sample_args"]})
    if hasattr(designs, "detach"):
        designs = designs.detach().cpu().numpy()
    designs = np.asarray(designs).reshape(n, *design_shape)
    conds = conditions[:n]
    if hasattr(conds, "detach"):
        conds = conds.detach().cpu().numpy()
    conds = np.asarray(conds).reshape(n, -1)
    n_c = conds.shape[1]
    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
    for j, ax in enumerate(axes.flatten()):
        ax.set_xticks([])
        ax.set_yticks([])
        if j < n:
            ax.imshow(designs[j])
            title = "\n ".join(
                f"{k}: {conds[j][i]:.2f}"
                for i, k in enumerate(conditions_keys)
                if i < n_c
            )
            ax.title.set_text(title)
    fig.tight_layout()
    os.makedirs("images", exist_ok=True)
    fname = "images/designs.png"
    fig.savefig(fname)
    plt.close(fig)
    wandb.log({"designs": wandb.Image(fname)})


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True
    device = th.device("cuda" if th.cuda.is_available() else "cpu")

    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                   config={**vars(args), "tier": "t6v2"}, save_code=True,
                   name=f"{args.problem_id}__{args.algo_label}__{args.seed}__{int(time.time())}")

    ds = problem.dataset.with_format("torch", device=device)["train"]
    ds = th.utils.data.TensorDataset(
        ds["optimal_design"][:].flatten(1),
        *[ds[key][:] for key in problem.conditions_keys],
    )
    loader = th.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    model = Generator(args.latent_dim, n_conds, design_shape).to(device)
    opt = th.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.beta)

    model.train()
    for epoch in range(args.n_epochs):
        for i, batch in enumerate(loader):
            real_flat = batch[0].to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            routed = _LAYOUTS[CONTRACT["conditioning_layout"]](conds)

            mu, logvar = model.encode(real_flat, conds)
            z = model.reparameterize(mu, logvar)
            recon = model.generate_from_latent(z, routed)
            recon_flat = recon.reshape(recon.shape[0], -1)

            rec_loss = F.mse_loss(recon_flat, real_flat)
            kld = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            sparsity = th.mean(th.abs(mu)) / (1.0 + th.mean(th.sqrt(model.latent_m2)))
            loss = rec_loss + 1e-3 * kld + 1e-2 * sparsity

            opt.zero_grad()
            loss.backward()
            opt.step()

            model.update_latent_stats(z.detach())

            if args.track and (i % args.sample_interval == 0):
                try:
                    cond_cols_raw = conds.detach().cpu()
                    log_design_grid(model, cond_cols_raw, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] sampling skipped: {exc}")

        if args.track:
            wandb.log({"epoch": epoch, "loss": loss.item(), "rec_loss": rec_loss.item()})

    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    if args.track:
        try:
            cond_cols = next(iter(loader))[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1)
            log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception as exc:
            print(f"[designs] grid logging skipped: {exc}")

    if args.track:
        wandb.finish()
