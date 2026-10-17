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
    sample_interval: int = 400    # log a 25-design grid every N batches (engiopt's
                                  # progression); the harness also logs one at the end
    latent_dim: int = 32          # the functional eval reads this from the wandb config;
                                  # keep it == CONTRACT["latent_dim"] below
    track: bool = False           # --track enables wandb logging
    save_model: bool = False      # --save-model writes + logs the checkpoint
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "novel"     # set THIS default to a short name for YOUR algo
                                  # (e.g. "cvae"): the runner passes no --algo-label,
                                  # so this default names the wandb run + is logged to
                                  # config. Does NOT change the artifact name.
    # Add your own hyperparameters (lr, betas, ...) as extra fields here.
    lr: float = 1e-3
    beta: float = 1.0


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


# =====================================================================
# YOUR NOVEL ALGORITHM
# Implementing a conditional VAE with FiLM modulation; corrected FiLM sizes
# so scales/shifts match the decoder's intermediate dimension.
# =====================================================================

import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(design_shape)
        self.out_dim = int(np.prod(self.design_shape))

        # Encoder
        enc_in = self.out_dim + self.n_conds
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, self.latent_dim)
        self.fc_logvar = nn.Linear(128, self.latent_dim)

        # Condition projection for FiLM modulation in decoder
        self.cond_proj = nn.Sequential(
            nn.Linear(self.n_conds, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
        )

        # Decoder
        dec_in = self.latent_dim + self.n_conds
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, self.out_dim),
            nn.Sigmoid(),
        )

        # FiLM gates produce scale+shift matching the decoder's first intermediate dim (128)
        self.film_scale = nn.Linear(64, 128)
        self.film_shift = nn.Linear(64, 128)

    def encode(self, x_flat, conds):
        h = th.cat([x_flat, conds], dim=1)
        h = self.encoder(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        if self.training:
            std = (0.5 * logvar).exp()
            eps = th.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z, conds):
        hconds = self.cond_proj(conds)
        dec_in = th.cat([z, conds], dim=1)
        h = F.relu(self.decoder[0](dec_in))  # Linear(dec_in,128)+ReLU
        scale = self.film_scale(hconds)
        shift = self.film_shift(hconds)
        h = h * (1.0 + scale) + shift
        h = self.decoder[2:](h)
        return h.view(h.shape[0], self.out_dim)

    def forward(self, x_flat, conds):
        mu, logvar = self.encode(x_flat, conds)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, conds)
        return recon, mu, logvar

    def sample_from_noise(self, n, latent_dim, design_shape, device, conditions):
        if conditions.dim() == 4:
            conds = conditions.view(conditions.shape[0], -1)
        else:
            conds = conditions.view(conditions.shape[0], -1)
        b = conds.shape[0]
        z = th.randn(n, int(latent_dim), device=device)
        reps = (n + b - 1) // b
        conds_rep = conds.repeat(reps, 1)[:n]
        out = self.decode(z, conds_rep)
        out = out.view(n, *design_shape)
        out = out.clamp(0.0, 1.0)
        return out


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    return model.sample_from_noise(n_samples, latent_dim, design_shape, device, conditions)


# Boilerplate layouts and logging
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
    design_shape = problem.design_space.shape      # (H, W) for this problem
    n_conds = len(problem.conditions_keys)         # this problem's conditioning count

    # Seeding (seed any other RNGs your algorithm uses, too).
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

    # Simple CVAE training loop
    for epoch in range(args.n_epochs):
        model.train()
        for i, batch in enumerate(loader):
            x_flat = batch[0].to(device).float()
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)

            recon, mu, logvar = model(x_flat, conds)
            recon_loss = F.mse_loss(recon, x_flat, reduction='mean')
            kld = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + (args.beta * kld)

            opt.zero_grad()
            loss.backward()
            opt.step()

            if args.track and (i % args.sample_interval == 0):
                try:
                    raw_conds = th.stack([c.float() for c in cond_cols], dim=1)
                    log_design_grid(model, raw_conds.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[progress designs] logging skipped: {exc}")

    model.eval()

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
