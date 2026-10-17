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


# =================== NOVEL ALGORITHM IMPLEMENTATION ====================
# We'll implement a compact conditional Variational Autoencoder (cVAE) that
# treats the flattened design as input and conditions as auxiliary inputs.
# Novelty: we use a lightweight conditional latent modulation where the
# condition vector is passed both to the encoder and decoder and also used
# to modulate decoder hidden activations via FiLM-style affine transforms
# learned from the conditions. Sampling is purely generative from z~N(0,I)
# conditioned on the provided conditions.

import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    """A compact conditional VAE with FiLM modulation from conditions.

    __init__ signature MUST be (latent_dim, n_conds, design_shape)
    """

    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        self.input_dim = int(self.design_shape[0] * self.design_shape[1])

        # Encoder: x_flat + conds -> hidden -> mu/logvar
        enc_in = self.input_dim + self.n_conds
        self.enc_fc1 = nn.Linear(enc_in, 1024)
        self.enc_fc2 = nn.Linear(1024, 256)
        self.mu = nn.Linear(256, self.latent_dim)
        self.logvar = nn.Linear(256, self.latent_dim)

        # Condition embed -> produce FiLM scale & shift for decoder
        self.cond_embed = nn.Sequential(
            nn.Linear(self.n_conds, 128),
            nn.ReLU(),
            nn.Linear(128, 256 * 2),  # scale and shift for a 256-dim hidden
        )

        # Decoder: z + conds -> hidden -> output
        dec_in = self.latent_dim + self.n_conds
        self.dec_fc1 = nn.Linear(dec_in, 256)
        self.dec_fc2 = nn.Linear(256, 1024)
        self.dec_out = nn.Linear(1024, self.input_dim)

    def encode(self, x_flat, conds):
        # conds: (B, n_conds)
        x = th.cat([x_flat, conds], dim=1)
        h = F.relu(self.enc_fc1(x))
        h = F.relu(self.enc_fc2(h))
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, conds):
        # conds: (B, n_conds)
        h = F.relu(self.dec_fc1(th.cat([z, conds], dim=1)))
        # FiLM modulation from conds
        film = self.cond_embed(conds)
        gamma, beta = film.chunk(2, dim=1)  # each (B, 256)
        # ensure shapes
        gamma = gamma
        beta = beta
        # apply to h (which is B x 256)
        h = h * (1.0 + gamma) + beta
        h = F.relu(self.dec_fc2(h))
        out = th.sigmoid(self.dec_out(h))
        return out  # flattened [B, input_dim]

    def forward(self, x_flat, conds):
        # x_flat: [B, input_dim], conds: [B, n_conds]
        mu, logvar = self.encode(x_flat, conds)
        z = self.reparameterize(mu, logvar)
        recon_flat = self.decode(z, conds)
        return recon_flat, mu, logvar

    def sample(self, conditions, n_samples, latent_dim, design_shape, device):
        """Produce n_samples designs in [0,1], using only this module's weights.

        conditions: routed by the harness to CONTRACT['conditioning_layout']
        For our model we accept conds as vectors of shape (B, n_conds, 1, 1)
        (spatial_4d) -> flatten to (B, n_conds). We broadcast/repeat to match
        n_samples when needed.
        """
        # conditions might be a tensor on CPU; move to device
        conds = conditions
        if conds.dim() == 4:
            # spatial_4d: (B, n_conds, 1, 1)
            conds = conds.view(conds.shape[0], -1)
        elif conds.dim() == 2:
            conds = conds
        else:
            conds = conds.view(conds.shape[0], -1)
        conds = conds.float().to(device)
        B = conds.shape[0]
        if B == n_samples:
            use_conds = conds
        elif B == 1:
            use_conds = conds.repeat(n_samples, 1)
        elif B < n_samples:
            reps = (n_samples + B - 1) // B
            use_conds = conds.repeat(reps, 1)[:n_samples]
        else:
            use_conds = conds[:n_samples]

        z = th.randn((n_samples, self.latent_dim), device=device)
        with th.no_grad():
            out_flat = self.decode(z, use_conds)
        out = out_flat.view(n_samples, *self.design_shape)
        return out


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    # adapter that the harness calls: route to model.sample
    return model.sample(conditions, n_samples, latent_dim, design_shape, device)


# =================== END OF NOVEL ALGORITHM =============================


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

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

    # ---- TRAIN your algorithm here: instantiate your model ...
    model = Generator(args.latent_dim, n_conds, design_shape).to(device)
    optimizer = th.optim.Adam(model.parameters(), lr=args.lr)

    # simple VAE training loop
    model.train()
    total_steps = 0
    for epoch in range(args.n_epochs):
        for batch in loader:
            # batch: (design_flat, cond1, cond2, ...)
            x_flat = batch[0].to(device).float()
            conds = th.stack([c.float() for c in batch[1:]], dim=1).to(device)
            recon_flat, mu, logvar = model(x_flat, conds)
            # reconstruction loss (MSE) + KL
            recon_loss = F.mse_loss(recon_flat, x_flat, reduction='mean')
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + args.beta_kl * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_steps += 1
            if args.track and (total_steps % args.sample_interval == 0):
                try:
                    # log a small grid
                    cond_cols = next(iter(loader))[1:]
                    conds_batch = th.stack([c.float() for c in cond_cols], dim=1)
                    log_design_grid(model, conds_batch.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped in-loop: {exc}")

    # finished training -> checkpoint
    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    # Log final designs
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
