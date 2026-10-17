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
    n_epochs: int = 3
    batch_size: int = 32
    sample_interval: int = 400
    latent_dim: int = 32
    track: bool = False
    save_model: bool = False
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "novel_vae"
    lr: float = 1e-3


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


# === NOVEL CONDITIONAL VAE-LITE GENERATOR ==================================
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    """
    A compact conditional VAE-like generator. The encoder (only used for training)
    maps a flattened design + conditions to a Gaussian posterior (mu, logvar).
    The decoder maps z concatenated with conditions to a reconstruction in [0,1].

    The eval will instantiate this class as Generator(latent_dim, n_conds, design_shape).
    """

    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(design_shape)
        self.design_dim = int(self.design_shape[0] * self.design_shape[1])

        hidden = 512
        # encoder: x_flat + cond -> h -> mu, logvar
        self.enc_fc1 = nn.Linear(self.design_dim + self.n_conds, hidden)
        self.enc_fc_mu = nn.Linear(hidden, self.latent_dim)
        self.enc_fc_logvar = nn.Linear(hidden, self.latent_dim)

        # decoder: z + cond -> h -> x_flat
        self.dec_fc1 = nn.Linear(self.latent_dim + self.n_conds, hidden)
        self.dec_fc2 = nn.Linear(hidden, self.design_dim)

        # small conditioning projection to stabilize conditioning influence
        self.cond_proj = nn.Linear(self.n_conds, self.n_conds)

    def encode(self, x_flat, cond):
        # x_flat: [B, design_dim], cond: [B, n_conds]
        inp = th.cat([x_flat, cond], dim=1)
        h = F.relu(self.enc_fc1(inp))
        mu = self.enc_fc_mu(h)
        logvar = self.enc_fc_logvar(h)
        return mu, logvar

    def reparam(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond):
        # cond: [B, n_conds]
        cp = F.relu(self.cond_proj(cond))
        inp = th.cat([z, cp], dim=1)
        h = F.relu(self.dec_fc1(inp))
        x_rec = th.sigmoid(self.dec_fc2(h))  # in [0,1]
        return x_rec

    def forward(self, x_flat, cond):
        mu, logvar = self.encode(x_flat, cond)
        z = self.reparam(mu, logvar)
        x_rec = self.decode(z, cond)
        return x_rec, mu, logvar

    def sample_z(self, n, device):
        return th.randn(n, self.latent_dim, device=device)

    def generate(self, z, cond):
        # cond can be [B, n_conds] or [1, n_conds]
        return self.decode(z, cond)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    """
    Top-level sampler called by the evaluator. CONTRACT declares the arg names
    in this order. The eval will pre-route conditions into CONTRACT['conditioning_layout']
    (spatial_4d here), so `conditions` comes in as (B, n_conds, 1, 1).

    We must return (n_samples, *design_shape) in [0,1]. Everything needed for
    decoding lives in the checkpointed `model` module.
    """
    # convert conditions to flat vectors [B, n_conds]
    # accept both tensors and numpy arrays
    if hasattr(conditions, "detach"):
        c = conditions.detach()
    else:
        c = th.as_tensor(conditions, device=device)
    # spatial_4d -> (B, n_conds, 1, 1)
    if c.ndim == 4:
        c = c.reshape(c.shape[0], -1)
    # sample z
    z = th.randn(n_samples, int(latent_dim), device=device)
    # If fewer conditions than n_samples, tile conditions
    if c.shape[0] == 0:
        conds = th.zeros(n_samples, model.n_conds, device=device)
    else:
        if c.shape[0] < n_samples:
            reps = int((n_samples + c.shape[0] - 1) // c.shape[0])
            conds = c.repeat(reps, 1)[:n_samples]
        else:
            conds = c[:n_samples]
    with th.no_grad():
        out_flat = model.generate(z, conds.to(next(model.parameters()).device))
    out = out_flat.reshape(n_samples, *tuple(design_shape))
    return out


# ======================================================================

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

    # instantiate model
    model = Generator(args.latent_dim, n_conds, design_shape).to(device)

    optimizer = th.optim.Adam(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()

    model.train()
    for epoch in range(args.n_epochs):
        for batch_idx, batch in enumerate(loader):
            x_flat = batch[0].float().to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)

            optimizer.zero_grad()
            x_rec, mu, logvar = model(x_flat, conds)
            rec_loss = mse(x_rec, x_flat)
            # KL
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = rec_loss + 1e-3 * kl
            loss.backward()
            optimizer.step()

            if args.track and (batch_idx % args.sample_interval == 0):
                try:
                    log_design_grid(model, conds, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception:
                    pass

    # finished training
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
