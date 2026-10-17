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
    algo_label: str = "cvae"
    lr: float = 1e-3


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


class CVAE(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        H, W = design_shape
        
        self.h_feat = H // 8
        self.w_feat = W // 8
        
        # Encoder
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1 + n_conds, 32, 4, 2, 1), # 20x40
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), # 10x20
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), # 5x10
            nn.ReLU(),
            nn.Flatten()
        )
        self.enc_fc_mu = nn.Linear(128 * self.h_feat * self.w_feat, latent_dim)
        self.enc_fc_logvar = nn.Linear(128 * self.h_feat * self.w_feat, latent_dim)
        
        # Decoder
        self.dec_fc = nn.Linear(latent_dim + n_conds, 128 * self.h_feat * self.w_feat)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),
            nn.Sigmoid()
        )

    def encode(self, x, c):
        # x: (B, 1, H, W), c: (B, n_conds, 1, 1)
        c = c.expand(-1, -1, x.size(2), x.size(3))
        h = self.enc_conv(th.cat([x, c], dim=1))
        return self.enc_fc_mu(h), self.enc_fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = th.exp(0.5 * logvar)
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        # z: (B, latent_dim), c: (B, n_conds, 1, 1)
        h = self.dec_fc(th.cat([z, c.view(c.size(0), -1)], dim=1))
        h = h.view(h.size(0), 128, self.h_feat, self.w_feat)
        return self.dec_conv(h)

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, c), mu, logvar


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    model.eval()
    with th.no_grad():
        z = th.randn(n_samples, latent_dim, device=device)
        # conditions is already in spatial_4d layout (B, n_conds, 1, 1)
        samples = model.decode(z, conditions)
    return samples.view(n_samples, *design_shape)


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
        for i, (design_flat, *cond_cols) in enumerate(loader):
            design = design_flat.view(-1, 1, *design_shape).float()
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            c_spatial = conds.view(conds.size(0), -1, 1, 1)
            
            recon, mu, logvar = model(design, c_spatial)
            
            recon_loss = F.binary_cross_entropy(recon, design, reduction='sum')
            kl_loss = -0.5 * th.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = (recon_loss + kl_loss) / design.size(0)
            
            optimizer.zero_grad()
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
        print(f"Epoch {epoch}: loss {avg_loss:.4f}")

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
