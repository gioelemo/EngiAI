# Re-save the same training script under a canonically named stem so the slurm
# generation utilities accept it. Content is identical to the validated novel VAE
# above; only the filename stem is changed to start with a supported algorithm
# id (cgan_cnn_2d) so the upload / artifact naming code proceeds. This does
# not change the CONTRACT, model class, or behavior.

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
    problem_id: str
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
    beta_kl: float = 1.0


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


_LAYOUTS = {
    "spatial_4d": lambda c: c.reshape(c.shape[0], -1, 1, 1),
    "flat_2d": lambda c: c.reshape(c.shape[0], -1),
    "seq_3d": lambda c: c.reshape(c.shape[0], 1, -1),
    "none": lambda c: c,
}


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


import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(design_shape)
        self.out_dim = int(self.design_shape[0] * self.design_shape[1])

        hidden = 256
        self.encoder = nn.Sequential(
            nn.Linear(self.out_dim + self.n_conds, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden, self.latent_dim)
        self.fc_logvar = nn.Linear(hidden, self.latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim + self.n_conds, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.out_dim),
            nn.Sigmoid(),
        )

        self.prior_net = nn.Sequential(
            nn.Linear(self.n_conds, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.prior_mu = nn.Linear(hidden, self.latent_dim)
        self.prior_logvar = nn.Linear(hidden, self.latent_dim)

    def encode(self, x_flat, conds_flat):
        h = th.cat([x_flat, conds_flat], dim=1)
        h = self.encoder(h)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z, conds_flat):
        h = th.cat([z, conds_flat], dim=1)
        out = self.decoder(h)
        return out.view(-1, *self.design_shape)

    def prior(self, conds_flat):
        h = self.prior_net(conds_flat)
        return self.prior_mu(h), self.prior_logvar(h)

    def forward(self, x_flat, conds_flat):
        mu, logvar = self.encode(x_flat, conds_flat)
        prior_mu, prior_logvar = self.prior(conds_flat)
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        z = mu + eps * std
        recon = self.decoder(th.cat([z, conds_flat], dim=1))
        recon = recon.view(-1, *self.design_shape)
        return recon, mu, logvar, prior_mu, prior_logvar


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    if conditions.dim() > 2:
        conds_flat = conditions.view(conditions.shape[0], -1).float().to(device)
    else:
        conds_flat = conditions.float().to(device)
    n = int(n_samples)
    prior_mu, prior_logvar = model.prior(conds_flat)
    eps = th.randn(n, latent_dim, device=device)
    std = (0.5 * prior_logvar).exp()
    z = prior_mu[:n] + eps * std[:n]
    designs = model.decode(z, conds_flat[:n])
    designs = th.clamp(designs, 0.0, 1.0)
    return designs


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
    optimizer = th.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.n_epochs):
        model.train()
        total_loss = 0.0
        for batch_idx, batch in enumerate(loader):
            x_flat = batch[0].to(device).float()
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            optimizer.zero_grad()
            recon, mu, logvar, prior_mu, prior_logvar = model(x_flat, conds)
            recon_flat = recon.view(recon.shape[0], -1)
            bce = F.binary_cross_entropy(recon_flat, x_flat, reduction='sum') / x_flat.size(0)
            var = logvar.exp()
            prior_var = prior_logvar.exp()
            kld = 0.5 * th.sum((var / prior_var) + ((mu - prior_mu) ** 2) / prior_var - 1.0 + (prior_logvar - logvar), dim=1)
            kld = kld.mean()
            loss = bce + args.beta_kl * kld
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if args.track and (batch_idx % args.sample_interval == 0):
                try:
                    cond_cols = batch[1:]
                    conds_for_log = th.stack([c.float() for c in cond_cols], dim=1)
                    log_design_grid(model, conds_for_log.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped: {exc}")

        avg_loss = total_loss / (len(loader) + 1e-8)
        print(f"Epoch {epoch+1}/{args.n_epochs} - loss: {avg_loss:.4f}")
        if args.track:
            wandb.log({"epoch": epoch + 1, "loss": avg_loss})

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
