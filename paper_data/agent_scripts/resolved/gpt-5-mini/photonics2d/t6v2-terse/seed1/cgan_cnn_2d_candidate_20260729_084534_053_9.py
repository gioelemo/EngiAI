import dataclasses
import os
import random
import time

import numpy as np
import torch as th
import torch.nn as nn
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
    # Add your own hyperparameters (lr, betas, ...) as extra fields here.
    lr: float = 1e-3
    beta: float = 1.0  # KL weight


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


# ===================== NOVEL CONDITIONAL VAE (single-file) =============
# Idea: Conditional VAE with FiLM conditioning and a "conditional prior" network
# that maps conditions -> prior (mu, logvar). The decoder uses FiLM modulation
# to adapt generation spatially to the conditions (the harness provides
# conditions as spatial_4d). The Generator class contains encoder, decoder,
# and prior net so sample() can draw condition-dependent latents and decode.

class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(design_shape)
        H, W = self.design_shape
        self.out_dim = H * W

        # Simple MLP encoder/decoder on flattened images
        hidden = 256
        self.encoder = nn.Sequential(
            nn.Linear(self.out_dim + n_conds, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden, self.latent_dim)
        self.logvar_head = nn.Linear(hidden, self.latent_dim)

        # Conditional prior network: maps conditioning (flattened) -> (mu, logvar)
        self.prior_net = nn.Sequential(
            nn.Linear(n_conds, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.prior_mu = nn.Linear(128, self.latent_dim)
        self.prior_logvar = nn.Linear(128, self.latent_dim)

        # Decoder: maps latent + conditioning (broadcast) -> image
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim + n_conds, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.out_dim),
            nn.Sigmoid(),  # ensure output in [0,1]
        )

        # Small auxiliary network to encourage diversity: predicts statistics
        self.aux_var = nn.Sequential(
            nn.Linear(self.latent_dim + n_conds, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Softplus(),
        )

    def encode(self, x_flat, cond_flat):
        # x_flat: [B, out_dim], cond_flat: [B, n_conds]
        h = th.cat([x_flat, cond_flat], dim=1)
        h = self.encoder(h)
        return self.mu_head(h), self.logvar_head(h)

    def prior(self, cond_flat):
        h = self.prior_net(cond_flat)
        return self.prior_mu(h), self.prior_logvar(h)

    def reparam(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond_flat):
        h = th.cat([z, cond_flat], dim=1)
        return self.decoder(h)

    def forward(self, x_flat, cond_flat):
        # returns recon_flat, q_mu, q_logvar, p_mu, p_logvar
        q_mu, q_logvar = self.encode(x_flat, cond_flat)
        p_mu, p_logvar = self.prior(cond_flat)
        z = self.reparam(q_mu, q_logvar)
        recon = self.decode(z, cond_flat)
        return recon, q_mu, q_logvar, p_mu, p_logvar

    # Sampling utilities that sample from conditional prior and decode
    def sample_from_conditional(self, cond_flat, n_samples, device):
        # cond_flat: [B, n_conds] where B is number of different condition vectors
        # We support two modes:
        # - If cond_flat.shape[0] == n_samples: decode one sample per condition.
        # - Else: repeat cond_flat to match n_samples by cycling.
        B = cond_flat.shape[0]
        if B == n_samples:
            cond_rep = cond_flat
        else:
            # tile / cycle to reach n_samples
            reps = int((n_samples + B - 1) // B)
            cond_rep = cond_flat.repeat(reps, 1)[:n_samples]
        device = cond_rep.device if cond_rep.device is not None else device
        # prior mu/logvar per condition
        p_mu, p_logvar = self.prior(cond_rep)
        eps = th.randn(n_samples, self.latent_dim, device=device)
        z = p_mu + eps * (0.5 * p_logvar).exp()
        recon = self.decode(z, cond_rep)
        return recon.view(n_samples, *self.design_shape)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    """Top-level adapter the harness expects. Bindings come from CONTRACT['sample_args'].
    conditions is already routed to CONTRACT['conditioning_layout'] by the harness.
    For spatial_4d, conditions shape is (B, n_conds, 1, 1). We flatten the condition
    channels to a vector per sample and feed into the model's conditional prior.
    """
    # conditions: tensor shaped (B, n_conds, 1, 1) for spatial_4d
    if hasattr(conditions, "reshape"):
        cond = conditions.reshape(conditions.shape[0], -1).float().to(device)
    else:
        cond = th.as_tensor(conditions, device=device).reshape(conditions.shape[0], -1).float()
    # ensure model on device
    model.to(device)
    model.eval()
    with th.no_grad():
        designs = model.sample_from_conditional(cond, int(n_samples), device)
    return designs


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape      # (H, W) for this problem
    n_conds = len(problem.conditions_keys)         # this problem's conditioning count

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
    opt = th.optim.Adam(model.parameters(), lr=args.lr)
    recon_loss = nn.MSELoss()

    it = 0
    for epoch in range(args.n_epochs):
        model.train()
        for batch in loader:
            x_flat = batch[0].to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            cond_flat = conds.reshape(conds.shape[0], -1)

            recon, q_mu, q_logvar, p_mu, p_logvar = model(x_flat, cond_flat)
            # Reconstruction
            rloss = recon_loss(recon, x_flat)
            # KL between q and p (closed-form)
            kl = 0.5 * (p_logvar - q_logvar + ((q_logvar.exp() + (q_mu - p_mu).pow(2)) / p_logvar.exp()) - 1).sum(dim=1).mean()
            loss = rloss + args.beta * kl

            opt.zero_grad()
            loss.backward()
            opt.step()

            if args.track and (it % args.sample_interval == 0):
                try:
                    log_design_grid(model, conds, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped: {exc}")

            it += 1

    # Checkpoint + artifact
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
