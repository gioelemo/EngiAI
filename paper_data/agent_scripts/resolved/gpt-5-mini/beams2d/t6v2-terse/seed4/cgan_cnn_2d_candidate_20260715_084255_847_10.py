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
    algo_label: str = "novel_cvae"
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
        "model",
        "conditions",
        "n_samples",
        "latent_dim",
        "design_shape",
        "device",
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


class Generator(nn.Module):
    """
    Conditional VAE with Fourier-feature augmented decoder. Fixed-size
    condition embedding; all sample-time logic lives inside this module.
    """

    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        self.design_size = int(np.prod(self.design_shape))

        # Condition embedding
        self.cond_emb = nn.Sequential(
            nn.Linear(self.n_conds, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        # Encoder
        enc_in = self.design_size + 64
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(256, self.latent_dim)
        self.logvar_head = nn.Linear(256, self.latent_dim)

        # Decoder
        dec_in = self.latent_dim + 64
        self.dec_in = dec_in
        self.decoder_fc = nn.Sequential(
            nn.Linear(dec_in * 4, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, self.design_size),
        )

        # Fourier mapping matrix (fixed). Shape chosen so (zc @ B) -> (B, dec_in*2)
        B = th.randn(dec_in, dec_in * 2) * 5.0
        self.register_buffer("fourier_B", B)

    def encode(self, x_flat, cond_vec):
        c = self.cond_emb(cond_vec)
        h = th.cat([x_flat, c], dim=1)
        h = self.encoder(h)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def fourier_map(self, zc):
        # zc: (B, dec_in)
        z = zc @ self.fourier_B  # -> (B, dec_in*2)
        return th.cat([z.sin(), z.cos()], dim=1)  # -> (B, dec_in*4)

    def decode(self, z, cond_vec):
        c = self.cond_emb(cond_vec)
        zc = th.cat([z, c], dim=1)
        f = self.fourier_map(zc)
        out = self.decoder_fc(f)
        out = out.sigmoid()
        out = out.view(-1, *self.design_shape)
        return out

    def forward(self, x_flat, cond_vec):
        mu, logvar = self.encode(x_flat, cond_vec)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond_vec)
        return recon, mu, logvar

    # sample helper kept inside module for checkpoint completeness
    def sample_from_conditions(self, conditions, n_samples, latent_dim, design_shape, device):
        # conditions arrives routed in the declared layout; flatten to (B, n_conds)
        cond = conditions.reshape(conditions.shape[0], -1).float().to(device)
        B = cond.shape[0]
        if B == n_samples:
            use_conds = cond
        else:
            reps = int(th.ceil(th.tensor(n_samples / max(1, B)).float()).item())
            use_conds = cond.repeat(reps, 1)[:n_samples]
        z = th.randn(n_samples, latent_dim, device=device)
        designs = self.decode(z, use_conds)
        return designs.clamp(0.0, 1.0)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    # adapter that calls the module method; ensures all weights used are inside
    if hasattr(model, "sample_from_conditions"):
        return model.sample_from_conditions(conditions, n_samples, latent_dim, design_shape, device)
    # fallback (shouldn't happen in evaluator)
    if not th.is_tensor(conditions):
        conditions = th.tensor(conditions, dtype=th.float32, device=device)
    cond = conditions.reshape(conditions.shape[0], -1).float().to(device)
    B = cond.shape[0]
    if B == n_samples:
        use_conds = cond
    else:
        reps = int(th.ceil(th.tensor(n_samples / max(1, B)).float()).item())
        use_conds = cond.repeat(reps, 1)[:n_samples]
    z = th.randn(n_samples, latent_dim, device=device)
    with th.no_grad():
        designs = model.decode(z, use_conds)
    return designs.clamp(0.0, 1.0)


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
    optim = th.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.n_epochs):
        for i, batch in enumerate(loader):
            x_flat = batch[0].to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            conds_flat = conds.reshape(conds.shape[0], -1)

            recon, mu, logvar = model(x_flat, conds_flat)
            recon_flat = recon.view(recon.shape[0], -1)

            rec_loss = F.mse_loss(recon_flat, x_flat, reduction='mean')
            kld = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = rec_loss + args.beta * kld

            optim.zero_grad()
            loss.backward()
            optim.step()

            if args.track and (i % args.sample_interval == 0):
                try:
                    log_design_grid(model, conds.detach().to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] logging skipped: {exc}")
                wandb.log({"train/loss": float(loss), "train/rec_loss": float(rec_loss), "train/kld": float(kld)})

        if args.track:
            wandb.log({"epoch": epoch})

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
