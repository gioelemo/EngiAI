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


# === NOVEL CONDITIONAL VAE: simple MLP conditional VAE =================
import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):
    """
    Conditional Variational Autoencoder (novelty: spatially-broadcasted
    condition tiles into the decoder and a small frequency-based
    latent modulation is applied)
    """
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        self.input_dim = int(np.prod(self.design_shape))
        # Condition embedding
        self.cond_embed = nn.Sequential(
            nn.Linear(self.n_conds, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
        )
        # Encoder: maps design + cond to latent params
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim + 128, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256, self.latent_dim)
        self.fc_logvar = nn.Linear(256, self.latent_dim)
        # Decoder: maps latent + cond to design
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim + 128, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, self.input_dim),
        )
        # small frequency modulation parameters
        self.freq = nn.Parameter(th.randn(self.latent_dim))

    def encode(self, x_flat, cond_raw):
        # cond_raw may be shaped (B, n) or (B, n,1,1)
        if cond_raw.dim() > 2:
            cond = cond_raw.reshape(cond_raw.shape[0], -1)
        else:
            cond = cond_raw
        cemb = self.cond_embed(cond.float())
        h = th.cat([x_flat, cemb], dim=1)
        h = self.encoder(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond_raw):
        if cond_raw.dim() > 2:
            cond = cond_raw.reshape(cond_raw.shape[0], -1)
        else:
            cond = cond_raw
        cemb = self.cond_embed(cond.float())
        # modulation: elementwise multiply z by sinusoidal of learned freqs
        mod = th.sin(z * self.freq.unsqueeze(0))
        zmod = z * (1.0 + 0.1 * mod)
        h = th.cat([zmod, cemb], dim=1)
        out = self.decoder(h)
        out = th.sigmoid(out)
        out = out.view(-1, *self.design_shape)
        return out

    def forward(self, x_flat, cond_raw):
        mu, logvar = self.encode(x_flat, cond_raw)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond_raw)
        return recon, mu, logvar


# sample function must match CONTRACT['sample_args'] order and names exactly
def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    """
    Draw n_samples designs conditioned on `conditions` using the trained model.
    conditions will already be routed to CONTRACT['conditioning_layout'] by the harness.
    """
    model = model.to(device)
    model.eval()
    # conditions may be (B, n,1,1) as spatial_4d; we accept that shape.
    cond = conditions
    # If conditions batch doesn't match requested n_samples, tile or trim
    if cond.shape[0] < n_samples:
        reps = (n_samples + cond.shape[0] - 1) // cond.shape[0]
        cond = cond.repeat(reps, *([1] * (cond.dim() - 1)))
    cond = cond[:n_samples]
    # sample standard normal latents
    z = th.randn(n_samples, latent_dim, device=device)
    with th.no_grad():
        designs = model.decode(z, cond)
    # ensure in [0,1]
    designs = th.clamp(designs, 0.0, 1.0)
    return designs


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape      # e.g. (50, 100)
    n_conds = len(problem.conditions_keys)         # e.g. 4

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

    # optimizer
    opt = th.optim.Adam(model.parameters(), lr=1e-3)

    # training loop: conditional VAE
    model.train()
    for epoch in range(args.n_epochs):
        for i, batch in enumerate(loader):
            x_flat = batch[0].to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)  # [B, n_conds]

            opt.zero_grad()
            recon, mu, logvar = model(x_flat, conds)
            recon_flat = recon.view(recon.shape[0], -1)
            # BCE
            bce = F.binary_cross_entropy(recon_flat, x_flat, reduction='mean')
            # KL
            kld = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = bce + 1e-3 * kld
            loss.backward()
            opt.step()

            if args.track and (i % max(1, args.sample_interval) == 0):
                wandb.log({"train/loss": loss.item(), "train/bce": bce.item(), "train/kld": kld.item()})
                try:
                    log_design_grid(model, conds, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] logging skipped during training: {exc}")

    # Checkpoint + artifact
    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    # final designs grid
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
