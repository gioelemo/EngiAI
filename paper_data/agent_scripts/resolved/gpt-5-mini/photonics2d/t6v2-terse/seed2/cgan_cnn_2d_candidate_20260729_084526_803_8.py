# Duplicate of the validated novel T6v2 generator but named to match a canonical algorithm stem
import dataclasses
import os
import random
import time

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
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
    beta_kl: float = 1e-3
    cond_reg: float = 1e-2


# ==== DECLARE YOUR INTERFACE (T6 v2) =================================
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


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        self.design_dim = int(np.prod(self.design_shape))

        hidden = 256
        self.enc_fc1 = nn.Linear(self.design_dim + self.n_conds, hidden)
        self.enc_fc_mu = nn.Linear(hidden, self.latent_dim)
        self.enc_fc_logvar = nn.Linear(hidden, self.latent_dim)

        self.dec_fc1 = nn.Linear(self.latent_dim + self.n_conds, hidden)
        self.dec_fc2 = nn.Linear(hidden, self.design_dim)

        self.z2cond = nn.Linear(self.latent_dim, self.n_conds)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, x_flat, conds):
        h = th.cat([x_flat, conds], dim=1)
        h = F.relu(self.enc_fc1(h))
        mu = self.enc_fc_mu(h)
        logvar = self.enc_fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, conds):
        h = th.cat([z, conds], dim=1)
        h = F.relu(self.dec_fc1(h))
        out = th.sigmoid(self.dec_fc2(h))
        return out

    def forward(self, x_flat, conds):
        mu, logvar = self.encode(x_flat, conds)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, conds)
        cond_pred = self.z2cond(z)
        return recon, mu, logvar, cond_pred

    def generate(self, conds, n_samples, device=None):
        if conds is None:
            raise ValueError("Generator.generate requires conditions tensor")
        cond_flat = conds.view(conds.shape[0], -1).float()
        B = cond_flat.shape[0]
        device = device if device is not None else next(self.parameters()).device
        z = th.randn(B, self.latent_dim, device=device)
        with th.no_grad():
            out = self.decode(z, cond_flat)
        out = out.view(B, *self.design_shape)
        out = out.clamp(0.0, 1.0)
        return out


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    model = model.to(device)
    model.eval()
    conds = conditions[:n_samples]
    designs = model.generate(conds.to(device), n_samples, device=device)
    return designs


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
    opt = th.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    step = 0
    for epoch in range(args.n_epochs):
        for batch in loader:
            x_flat = batch[0].to(device).float()
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)

            recon, mu, logvar, cond_pred = model(x_flat, conds)

            recon_loss = F.mse_loss(recon, x_flat)
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            cond_reg_loss = F.mse_loss(cond_pred, conds)

            loss = recon_loss + args.beta_kl * kl + args.cond_reg * cond_reg_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            if args.track and (step % args.sample_interval == 0):
                try:
                    cond_cols = next(iter(loader))[1:]
                    conds_vis = th.stack([c.float() for c in cond_cols], dim=1)
                    log_design_grid(model, conds_vis.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception:
                    pass

            step += 1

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
