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
    algo_label: str = "cvae"
    lr: float = 1e-3
    beta: float = 0.01  # KLD weight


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


class Generator(nn.Module):
    """The Decoder part of the CVAE."""
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = latent_dim
        self.design_shape = design_shape
        
        # Input: (B, latent_dim + n_conds, 1, 1)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim + n_conds, 256, kernel_size=(7, 13), stride=1, padding=0),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            # (B, 256, 7, 13)
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            # (B, 128, 14, 26)
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            # (B, 64, 28, 52)
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            # (B, 32, 56, 104)
            nn.Conv2d(32, 1, kernel_size=(7, 5), stride=1, padding=0),
            # (B, 1, 50, 100)
            nn.Sigmoid()
        )

    def forward(self, z, conds):
        # z: (B, latent_dim), conds: (B, n_conds, 1, 1)
        z = z.view(z.size(0), z.size(1), 1, 1)
        x = th.cat([z, conds], dim=1)
        return self.net(x).squeeze(1)


class Encoder(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.design_shape = design_shape
        # Input: (B, 1 + n_conds, H, W)
        self.net = nn.Sequential(
            nn.Conv2d(1 + n_conds, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.Flatten(),
        )
        # Calculate flatten size: (50, 100) -> (25, 50) -> (12, 25) -> (6, 12)
        flat_size = 128 * 6 * 12
        self.fc_mu = nn.Linear(flat_size, latent_dim)
        self.fc_logvar = nn.Linear(flat_size, latent_dim)

    def forward(self, x, conds):
        # x: (B, 50, 100), conds: (B, n_conds, 1, 1)
        conds_expanded = conds.expand(-1, -1, self.design_shape[0], self.design_shape[1])
        inp = th.cat([x.unsqueeze(1), conds_expanded], dim=1)
        h = self.net(inp)
        return self.fc_mu(h), self.fc_logvar(h)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    model.eval()
    with th.no_grad():
        z = th.randn(n_samples, latent_dim).to(device)
        # conditions is already in spatial_4d: (B, n_conds, 1, 1)
        designs = model(z, conditions)
    return designs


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
        ds["optimal_design"][:].view(-1, *design_shape),
        *[ds[key][:] for key in problem.conditions_keys],
    )
    loader = th.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    model = Generator(args.latent_dim, n_conds, design_shape).to(device)
    encoder = Encoder(args.latent_dim, n_conds, design_shape).to(device)
    optimizer = th.optim.Adam(list(model.parameters()) + list(encoder.parameters()), lr=args.lr)

    for epoch in range(args.n_epochs):
        model.train()
        encoder.train()
        total_loss = 0
        for i, (designs, *cond_list) in enumerate(loader):
            conds = th.stack([c.float() for c in cond_list], dim=1).to(device)
            conds_spatial = conds.view(conds.size(0), -1, 1, 1)
            
            optimizer.zero_grad()
            
            mu, logvar = encoder(designs, conds_spatial)
            std = th.exp(0.5 * logvar)
            eps = th.randn_like(std)
            z = mu + eps * std
            
            recon = model(z, conds_spatial)
            
            recon_loss = F.mse_loss(recon, designs, reduction="sum") / designs.size(0)
            kld_loss = -0.5 * th.sum(1 + logvar - mu.pow(2) - logvar.exp()) / designs.size(0)
            
            loss = recon_loss + args.beta * kld_loss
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
        wandb.finish()
