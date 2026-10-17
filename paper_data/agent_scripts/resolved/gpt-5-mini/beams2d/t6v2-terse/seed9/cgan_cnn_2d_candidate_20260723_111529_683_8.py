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


_LAYOUTS = {
    "spatial_4d": lambda c: c.reshape(c.shape[0], -1, 1, 1),
    "flat_2d": lambda c: c.reshape(c.shape[0], -1),
    "seq_3d": lambda c: c.reshape(c.shape[0], 1, -1),
    "none": lambda c: c,
}


import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        self.design_dim = int(self.design_shape[0] * self.design_shape[1])

        # Condition embedding -> small vector
        self.cond_emb = nn.Sequential(
            nn.Linear(self.n_conds, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        # Encoder: design -> (mu, logvar)
        self.encoder = nn.Sequential(
            nn.Linear(self.design_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.enc_mu = nn.Linear(256, self.latent_dim)
        self.enc_logvar = nn.Linear(256, self.latent_dim)

        # Decoder: (z, cond_feat) -> design
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim + 64, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, self.design_dim),
            nn.Sigmoid(),
        )

    def encode(self, x_flat):
        h = self.encoder(x_flat)
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        if self.training:
            std = (0.5 * logvar).exp()
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z, conds):
        # conds: either (B, n_conds) or (B, n_conds,1,1); normalize to vector
        if conds.ndim == 4:
            conds = conds.reshape(conds.shape[0], -1)
        cond_feat = self.cond_emb(conds.float())
        inp = torch.cat([z, cond_feat], dim=1)
        out_flat = self.decoder(inp)
        out = out_flat.view(out_flat.shape[0], *self.design_shape)
        return out

    def forward(self, x_flat, conds):
        mu, logvar = self.encode(x_flat)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, conds)
        return recon, mu, logvar


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    model_device = next(model.parameters()).device if sum(p.numel() for p in model.parameters())>0 else device
    model.to(model_device)
    model.eval()
    with torch.no_grad():
        conds = conditions
        if conds.ndim == 4:
            conds = conds.reshape(conds.shape[0], -1)
        B = conds.shape[0]
        if n_samples <= B:
            conds = conds[:n_samples].to(model_device)
        else:
            reps = (n_samples + B - 1) // B
            conds = conds.repeat(reps, 1)[:n_samples].to(model_device)
        z = torch.randn((n_samples, int(latent_dim)), device=model_device)
        designs = model.decode(z, conds)
        designs = designs.clamp(0.0, 1.0)
        return designs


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

    opt = th.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    steps = 0
    for epoch in range(args.n_epochs):
        for batch in loader:
            steps += 1
            x_flat = batch[0].float().to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            routed = _LAYOUTS[CONTRACT["conditioning_layout"]](conds)
            recon, mu, logvar = model(x_flat, routed)
            recon_flat = recon.view(recon.shape[0], -1)
            loss_recon = F.mse_loss(recon_flat, x_flat)
            loss_kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = loss_recon + 1e-3 * loss_kl
            opt.zero_grad()
            loss.backward()
            opt.step()

            if args.track and (steps % args.sample_interval == 0):
                try:
                    cond_cols = next(iter(loader))[1:]
                    conds_vis = th.stack([c.float() for c in cond_cols], dim=1)
                    log_design_grid(model, conds_vis.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped: {exc}")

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
