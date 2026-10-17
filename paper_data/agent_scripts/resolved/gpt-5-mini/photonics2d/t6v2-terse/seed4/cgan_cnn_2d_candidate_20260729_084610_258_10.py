import dataclasses
import os
import random
import time

import numpy as np
import torch as th
import tyro
import wandb
from engibench.utils.all_problems import BUILTIN_PROBLEMS
import torch.nn as nn
import torch.nn.functional as F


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
    algo_label: str = "novel"
    lr: float = 1e-3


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


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        H, W = self.design_shape
        self.out_dim = H * W
        self.cond_proj = nn.Sequential(
            nn.Conv2d(self.n_conds, 16, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(16, 8, kernel_size=1),
            nn.ReLU(),
        )
        enc_in = self.out_dim + self.n_conds
        self.enc_fc1 = nn.Linear(enc_in, 256)
        self.enc_mu = nn.Linear(256, self.latent_dim)
        self.enc_logvar = nn.Linear(256, self.latent_dim)
        dec_in = self.latent_dim + self.n_conds
        self.dec_fc1 = nn.Linear(dec_in, 256)
        self.dec_fc2 = nn.Linear(256, self.out_dim)
        self.post_conv = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=3, padding=1),
        )

    def encode(self, x_flat, cond_flat):
        h = th.cat([x_flat, cond_flat], dim=1)
        h = F.relu(self.enc_fc1(h))
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond_flat):
        h = th.cat([z, cond_flat], dim=1)
        h = F.relu(self.dec_fc1(h))
        out = th.sigmoid(self.dec_fc2(h))
        B = out.shape[0]
        H, W = self.design_shape
        img = out.view(B, 1, H, W)
        img = self.post_conv(img)
        img = th.sigmoid(img)
        img = img.view(B, -1)
        return img

    def forward(self, x_flat, cond_flat):
        mu, logvar = self.encode(x_flat, cond_flat)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond_flat)
        return recon, mu, logvar


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    model_device = next(model.parameters()).device
    model.eval()
    cond = conditions
    if cond.dim() == 4:
        cond_flat = cond.view(cond.shape[0], -1).float().to(model_device)
    else:
        cond_flat = cond.view(cond.shape[0], -1).float().to(model_device)
    reps = (n_samples + cond_flat.shape[0] - 1) // cond_flat.shape[0]
    cond_rep = cond_flat.repeat(reps, 1)[:n_samples]
    z = th.randn((n_samples, int(latent_dim)), device=model_device)
    with th.no_grad():
        out_flat = model.decode(z, cond_rep)
    imgs = out_flat.view(n_samples, *design_shape)
    imgs = imgs.clamp(0.0, 1.0)
    return imgs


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
    opt = th.optim.Adam(model.parameters(), lr=args.lr)

    def loss_fn(recon, target, mu, logvar):
        recon_loss = F.mse_loss(recon, target, reduction='mean')
        kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + 1e-3 * kl, recon_loss, kl

    global_step = 0
    for epoch in range(args.n_epochs):
        model.train()
        for batch in loader:
            x_flat = batch[0].to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            cond_flat = conds.view(conds.shape[0], -1)
            opt.zero_grad()
            recon, mu, logvar = model(x_flat, cond_flat)
            loss, rec, kl = loss_fn(recon, x_flat, mu, logvar)
            loss.backward()
            opt.step()

            if args.track and (global_step % args.sample_interval == 0):
                try:
                    from __main__ import log_design_grid
                    log_design_grid(model, conds, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception:
                    pass
            global_step += 1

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
            from __main__ import log_design_grid
            log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception:
            pass

    if args.track:
        wandb.finish()
