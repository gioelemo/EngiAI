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
    lr: float = 1e-4
    beta: float = 1.0              # KL weight
    tv_weight: float = 1e-5        # spatial smoothness regularizer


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
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    """Conditional Variational Decoder with FiLM modulation.
    """

    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        self.L = int(self.design_shape[0] * self.design_shape[1])

        # encoder: (L + n_conds) -> hidden -> mu/logvar
        self.enc_fc1 = nn.Linear(self.L + self.n_conds, 1024)
        self.enc_fc2 = nn.Linear(1024, 512)
        self.enc_mu = nn.Linear(512, self.latent_dim)
        self.enc_logvar = nn.Linear(512, self.latent_dim)

        # decoder: z + conds -> hidden -> output L
        self.dec_fc1 = nn.Linear(self.latent_dim + self.n_conds, 512)
        self.dec_fc2 = nn.Linear(512, 1024)
        self.dec_out = nn.Linear(1024, self.L)

        # FiLM modulation
        self.film_scale1 = nn.Linear(self.n_conds, 512)
        self.film_shift1 = nn.Linear(self.n_conds, 512)
        self.film_scale2 = nn.Linear(self.n_conds, 1024)
        self.film_shift2 = nn.Linear(self.n_conds, 1024)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, x_flat, conds):
        h = th.cat([x_flat, conds], dim=1)
        h = F.relu(self.enc_fc1(h))
        h = F.relu(self.enc_fc2(h))
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, conds):
        h = th.cat([z, conds], dim=1)
        h = self.dec_fc1(h)
        scale1 = self.film_scale1(conds)
        shift1 = self.film_shift1(conds)
        h = scale1 * h + shift1
        h = F.relu(h)

        h = self.dec_fc2(h)
        scale2 = self.film_scale2(conds)
        shift2 = self.film_shift2(conds)
        h = scale2 * h + shift2
        h = F.relu(h)

        out = self.dec_out(h)
        out = out.view(-1, *self.design_shape)
        out = th.sigmoid(out)
        return out

    def forward(self, x_flat, conds):
        mu, logvar = self.encode(x_flat, conds)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, conds)
        return recon, mu, logvar

    def sample(self, conditions, n_samples, device=None):
        if device is None:
            device = next(self.parameters()).device
        conds = conditions.view(conditions.shape[0], -1).float().to(device)
        B = n_samples
        z = th.randn(B, self.latent_dim, device=device)
        with th.no_grad():
            out = self.decode(z, conds)
        return out


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    return model.sample(conditions, n_samples, device=device)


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

    model = Generator(args.latent_dim, n_conds, design_shape).to(device)

    opt = th.optim.Adam(model.parameters(), lr=args.lr)

    mse = nn.MSELoss()

    def tv_loss(imgs):
        dh = th.abs(imgs[:, 1:, :] - imgs[:, :-1])
        dw = th.abs(imgs[:, :, 1:] - imgs[:, :, :-1])
        return dh.mean() + dw.mean()

    global_step = 0
    for epoch in range(args.n_epochs):
        model.train()
        for batch in loader:
            x_flat = batch[0].to(device)
            conds = th.stack([c.float() for c in batch[1:]], dim=1).to(device)

            recon, mu, logvar = model(x_flat, conds)
            recon_flat = recon.view(recon.shape[0], -1)

            recon_loss = mse(recon_flat, x_flat)
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            smooth = tv_loss(recon)
            loss = recon_loss + args.beta * kl + args.tv_weight * smooth

            opt.zero_grad()
            loss.backward()
            opt.step()

            if args.track and (global_step % args.sample_interval == 0):
                try:
                    c_cols = conds.detach().cpu()
                    log_design_grid(model, c_cols, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] logging skipped during training: {exc}")

            if args.track and (global_step % 50 == 0):
                wandb.log({
                    "train/recon_loss": recon_loss.item(),
                    "train/kl": kl.item(),
                    "train/tv": smooth.item(),
                    "train/total": loss.item(),
                    "step": global_step,
                })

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
            log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception as exc:
            print(f"[designs] grid logging skipped: {exc}")

    if args.track:
        wandb.finish()
