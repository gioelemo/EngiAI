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
    seed: int = 2
    n_epochs: int = 100
    batch_size: int = 32
    sample_interval: int = 400
    latent_dim: int = 32
    track: bool = False
    save_model: bool = False
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "cvae_cnn"
    lr: float = 1e-3


# ==== DECLARE YOUR INTERFACE (T6 v2) =================================
CONTRACT = {
    "family": "cvae",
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
# =====================================================================

class Generator(nn.Module):
    """The Decoder part of the CVAE."""
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = latent_dim
        self.design_shape = design_shape
        
        # Input: (latent_dim + n_conds)
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + n_conds, 128 * 7 * 13),
            nn.ReLU(True)
        )
        
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # 14x26
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 28x52
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),   # 56x104
            nn.Sigmoid()
        )

    def forward(self, z, c):
        # z: [B, latent_dim], c: [B, n_conds, 1, 1]
        c_flat = c.view(c.size(0), -1)
        x = th.cat([z, c_flat], dim=1)
        x = self.fc(x)
        x = x.view(-1, 128, 7, 13)
        x = self.conv(x)
        # Crop to design_shape (50, 100)
        return x[:, 0, :self.design_shape[0], :self.design_shape[1]]

class Encoder(nn.Module):
    """The Encoder part of the CVAE."""
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1 + n_conds, 32, kernel_size=4, stride=2, padding=1), # 25x50
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),          # 12x25
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),         # 6x12
            nn.ReLU(True),
            nn.Flatten()
        )
        # Calculate flattened size: 128 * 6 * 12 = 9216
        self.fc_mu = nn.Linear(128 * 6 * 12, latent_dim)
        self.fc_logvar = nn.Linear(128 * 6 * 12, latent_dim)

    def forward(self, x, c):
        # x: [B, 1, 50, 100], c: [B, n_conds, 50, 100]
        inp = th.cat([x, c], dim=1)
        h = self.conv(inp)
        return self.fc_mu(h), self.fc_logvar(h)

def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    model.eval()
    with th.no_grad():
        z = th.randn(n_samples, latent_dim).to(device)
        # conditions is already in spatial_4d: [n_samples, n_conds, 1, 1]
        designs = model(z, conditions)
    return designs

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
            ax.imshow(designs[j], cmap="Greys", vmin=0, vmax=1)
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

    # Instantiate models
    model = Generator(args.latent_dim, n_conds, design_shape).to(device)
    encoder = Encoder(args.latent_dim, n_conds, design_shape).to(device)
    
    optimizer = th.optim.Adam(list(model.parameters()) + list(encoder.parameters()), lr=args.lr)

    # Training loop
    for epoch in range(args.n_epochs):
        model.train()
        encoder.train()
        total_loss = 0
        for i, (designs_flat, *cond_list) in enumerate(loader):
            batch_size = designs_flat.size(0)
            designs = designs_flat.view(batch_size, 1, *design_shape)
            conds = th.stack([c.float() for c in cond_list], dim=1) # [B, n_conds]
            
            # Prepare conditions for encoder (spatial tiling)
            conds_spatial = conds.view(batch_size, n_conds, 1, 1).expand(-1, -1, *design_shape)
            
            # Encode
            mu, logvar = encoder(designs, conds_spatial)
            
            # Reparameterize
            std = th.exp(0.5 * logvar)
            eps = th.randn_like(std)
            z = mu + eps * std
            
            # Decode
            conds_4d = conds.view(batch_size, n_conds, 1, 1)
            recon_designs = model(z, conds_4d)
            
            # Loss: Reconstruction (BCE) + KL Divergence
            recon_loss = F.binary_cross_entropy(recon_designs, designs.squeeze(1), reduction='sum')
            kl_loss = -0.5 * th.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = (recon_loss + kl_loss) / batch_size
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if args.track and i % args.sample_interval == 0:
                log_design_grid(model, conds, args.latent_dim, design_shape,
                                problem.conditions_keys, device)
        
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

    if args.track:
        wandb.finish()
