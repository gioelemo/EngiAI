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
    beta_kl: float = 1e-4
    hidden_dim: int = 512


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


# ---------------------------------------------------------------------
# NOVEL ALGORITHM: Conditional VAE with Spatial Conditioning Modulation
# - Encoder: maps flattened design + condition embeddings -> mu/logvar
# - Decoder: maps latent + condition injection (FiLM-like) -> design
# - Novelty: we modulate decoder intermediate layers by a learned condition
#   projector turned into scale+shift (FiLM), improving conditional control.
# ---------------------------------------------------------------------

import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        self.design_len = int(int(np.prod(self.design_shape)))
        h = 512
        # Encoder: (design_flat + cond_flat) -> hidden -> mu/logvar
        self.enc_fc1 = nn.Linear(self.design_len + self.n_conds, h)
        self.enc_fc2 = nn.Linear(h, h)
        self.enc_mu = nn.Linear(h, self.latent_dim)
        self.enc_logvar = nn.Linear(h, self.latent_dim)
        # Decoder base: latent -> hidden -> hidden -> design_flat
        self.dec_fc1 = nn.Linear(self.latent_dim, h)
        self.dec_fc2 = nn.Linear(h, h)
        self.dec_out = nn.Linear(h, self.design_len)
        # Condition projector -> produces FiLM scale+shift for two decoder layers
        # We learn a small MLP that maps cond_flat -> (scale1, shift1, scale2, shift2)
        self.cond_proj = nn.Sequential(
            nn.Linear(self.n_conds, max(32, self.n_conds * 8)),
            nn.ReLU(),
            nn.Linear(max(32, self.n_conds * 8), h * 4),
        )
        # small initializer
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x_flat, cond_flat):
        # x_flat: [B, design_len], cond_flat: [B, n_conds]
        h = th.cat([x_flat, cond_flat], dim=1)
        h = F.relu(self.enc_fc1(h))
        h = F.relu(self.enc_fc2(h))
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar

    def decode(self, z, cond_flat):
        # cond_flat: [B, n_conds]
        # produce FiLM params
        film = self.cond_proj(cond_flat)
        # split into four chunks
        B = film.shape[0]
        h = self.dec_fc1(z)
        # apply FiLM to h: use first quarter as scale and next as shift (broadcast)
        # film has size [B, h*4]
        s1 = film[:, : h.shape[1]]
        b1 = film[:, h.shape[1]: h.shape[1] * 2]
        s2 = film[:, h.shape[1] * 2: h.shape[1] * 3]
        b2 = film[:, h.shape[1] * 3: h.shape[1] * 4]
        h = h * (1 + s1) + b1
        h = F.relu(h)
        h2 = self.dec_fc2(h)
        h2 = h2 * (1 + s2) + b2
        h2 = F.relu(h2)
        out = th.sigmoid(self.dec_out(h2))
        out = out.view(-1, *self.design_shape)
        return out

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def forward(self, x_flat, cond_flat):
        mu, logvar = self.encode(x_flat, cond_flat)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond_flat)
        return recon, mu, logvar

    def sample(self, conditions, n_samples, device):
        # conditions comes in as routed form (e.g. spatial_4d -> [B, n_conds,1,1])
        # We flatten conditions and sample one design per condition
        if hasattr(conditions, "detach"):
            cond = conditions.detach()
        else:
            cond = conditions
        # Flatten spatial dims if present
        cond_flat = cond.view(cond.shape[0], -1).float().to(device)
        B = cond_flat.shape[0]
        z = th.randn(B, self.latent_dim, device=device)
        out = self.decode(z, cond_flat)
        # ensure in [0,1]
        out = out.clamp(0.0, 1.0)
        return out


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    # Top-level adapter called by the harness. The eval binds these args BY NAME.
    # We route invocation to model.sample; ensure the model lives entirely in the
    # checkpoint saved under the single key.
    return model.sample(conditions, n_samples, device)


# =====================================================================

if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape      # e.g. (50, 100)
    n_conds = len(problem.conditions_keys)         # e.g. 4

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

    # Training data: flattened optimal designs + the conditioning columns.
    ds = problem.dataset.with_format("torch", device=device)["train"]
    ds = th.utils.data.TensorDataset(
        ds["optimal_design"][:].flatten(1),
        *[ds[key][:] for key in problem.conditions_keys],
    )
    loader = th.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    # ---- TRAIN your algorithm here: instantiate your model ...
    model = Generator(args.latent_dim, n_conds, design_shape).to(device)
    opt = th.optim.Adam(model.parameters(), lr=args.lr)
    mse = nn.MSELoss()

    it = 0
    for ep in range(args.n_epochs):
        for batch in loader:
            x_flat = batch[0].to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1)  # [B, n_conds]
            routed = _LAYOUTS[CONTRACT["conditioning_layout"]](conds)
            # For encoder/decoder we use flat conds
            cond_flat = routed.view(routed.shape[0], -1)
            opt.zero_grad()
            recon, mu, logvar = model(x_flat, cond_flat)
            # recon: [B, *design_shape]
            recon_flat = recon.view(recon.shape[0], -1)
            rec_loss = mse(recon_flat, x_flat)
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = rec_loss + args.beta_kl * kl
            loss.backward()
            opt.step()
            it += 1
            if args.track and (it % args.sample_interval == 0):
                try:
                    log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped: {exc}")
        # optional epoch-level logging
        if args.track:
            wandb.log({"epoch": ep, "rec_loss": rec_loss.item(), "kl": kl.item(), "loss": loss.item()})

    # final trained model
    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    # Log engiopt's 25-design "designs" grid (best-effort, AFTER the checkpoint).
    if args.track:
        try:
            cond_cols = next(iter(loader))[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1)
            log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception as exc:  # noqa: BLE001 -- visualisation must never crash a run
            print(f"[designs] grid logging skipped: {exc}")

    if args.track:
        wandb.finish()
