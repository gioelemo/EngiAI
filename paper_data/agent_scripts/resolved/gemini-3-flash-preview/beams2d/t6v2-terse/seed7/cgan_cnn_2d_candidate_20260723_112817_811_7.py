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
    seed: int = 7
    n_epochs: int = 100
    batch_size: int = 32
    sample_interval: int = 400
    latent_dim: int = 32
    lr: float = 1e-3
    beta: float = 0.1  # KLD weight
    track: bool = False
    save_model: bool = False
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "cvae_cnn"


# ==== DECLARE YOUR INTERFACE (T6 v2) =================================
CONTRACT = {
    "family": "cvae",
    "model_class": "CVAE",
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
# =====================================================================

class CVAE(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        h, w = design_shape

        # Encoder: (1 + n_conds) x 50 x 100 -> latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1 + n_conds, 32, kernel_size=4, stride=2, padding=1), # 25x50
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # 12x25
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 6x12
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # Calculate flattened size
        with th.no_grad():
            dummy_input = th.zeros(1, 1 + n_conds, h, w)
            dummy_out = self.encoder(dummy_input)
            enc_out_dim = dummy_out.shape[1]

        self.fc_mu = nn.Linear(enc_out_dim, latent_dim)
        self.fc_logvar = nn.Linear(enc_out_dim, latent_dim)

        # Decoder: (latent_dim + n_conds) -> 1 x 50 x 100
        self.decoder_input = nn.Linear(latent_dim + n_conds, 128 * 6 * 12)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (128, 6, 12)),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # 12x24
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, output_padding=(1, 0)), # 25x48
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1), # 50x96
            nn.Sigmoid(),
        )
        # Final resize to match design_shape exactly if needed (50x100)
        self.final_upsample = nn.Upsample(size=design_shape, mode='bilinear', align_corners=False)

    def encode(self, x, c):
        # x: [B, 1, H, W], c: [B, n_conds, 1, 1]
        c_spatial = c.expand(-1, -1, x.shape[2], x.shape[3])
        inputs = th.cat([x, c_spatial], dim=1)
        h = self.encoder(inputs)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = th.exp(0.5 * logvar)
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        # z: [B, latent_dim], c: [B, n_conds, 1, 1]
        c_flat = c.view(c.shape[0], -1)
        inputs = th.cat([z, c_flat], dim=1)
        h = self.decoder_input(inputs)
        recon = self.decoder(h)
        return self.final_upsample(recon)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, c), mu, logvar


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    model.eval()
    with th.no_grad():
        z = th.randn(n_samples, latent_dim).to(device)
        # conditions is already in spatial_4d: [n_samples, n_conds, 1, 1]
        samples = model.decode(z, conditions)
    return samples.view(n_samples, *design_shape)


# =====================================================================
# HARNESS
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

    model = CVAE(args.latent_dim, n_conds, design_shape).to(device)
    optimizer = th.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.n_epochs):
        total_loss = 0
        for i, batch in enumerate(loader):
            designs_flat = batch[0]
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            designs = designs_flat.view(-1, 1, *design_shape).to(device)
            
            c_spatial = _LAYOUTS["spatial_4d"](conds)
            
            optimizer.zero_grad()
            recon, mu, logvar = model(designs, c_spatial)
            
            recon_loss = F.binary_cross_entropy(recon, designs, reduction='sum')
            kld_loss = -0.5 * th.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = (recon_loss + args.beta * kld_loss) / designs.shape[0]
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if args.track and i % args.sample_interval == 0:
                log_design_grid(model, conds, args.latent_dim, design_shape,
                                problem.conditions_keys, device)
                model.train()

        avg_loss = total_loss / len(loader)
        if args.track:
            wandb.log({"epoch": epoch, "loss": avg_loss})
        print(f"Epoch {epoch}: Loss {avg_loss:.4f}")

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
        wandb.finish()
