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
    n_epochs: int = 5
    batch_size: int = 32
    sample_interval: int = 400
    latent_dim: int = 32
    track: bool = False
    save_model: bool = False
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "novel"
    lr: float = 1e-3
    beta_div: float = 0.1
    k_samples: int = 4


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
# Novel conditional generative model: "Latent-Mixture Decoder" (LMD)
# - A lightweight MLP decoder that conditions on continuous condition vector
#   broadcasted spatially.
# - During training we generate k samples per condition, enforce that the
#   mean across k reconstructs the optimal design (MSE) while encouraging
#   sample-wise variance (to promote diverse outputs) via a negative-variance
#   bonus. Everything needed by `sample` lives inside this module.
# =====================================================================


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        H, W = self.design_shape
        self.output_dim = H * W

        hidden = 256
        # Simple MLP decoder
        self.fc1 = nn.Linear(self.latent_dim + self.n_conds, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, self.output_dim)

        # small conditioner projection (learned scaling per condition)
        self.cond_proj = nn.Linear(self.n_conds, self.n_conds)

        # store sampling helpers (kept in state dict via buffers so they're in checkpoint)
        # We'll register no buffers requiring gradient, but keep defaults here.
        self.register_buffer("_dummy", th.tensor(0))

    def forward(self, z, conds):
        """
        z: [B, latent_dim]
        conds: either [B, n_conds] OR routed [B, n_conds, 1, 1]
        returns: [B, H, W] in [0,1]
        """
        if conds.ndim > 2:
            # routed spatial format -> squeeze spatial dims
            conds = conds.reshape(conds.shape[0], -1)
        x = th.cat([z, conds], dim=1)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        out = th.sigmoid(self.fc3(h))
        out = out.reshape(out.shape[0], *self.design_shape)
        return out

    @th.no_grad()
    def sample_batch(self, n, conds, latent_dim, device):
        """
        Generate `n` samples, matching the leading batch of `conds`.
        conds is routed (per CONTRACT) e.g. [B, n_conds, 1, 1] or [B, n_conds].
        If conds has batch B==n, generate one per condition; if B==1, generate n
        samples for that single condition. If B>1 and B!=n, repeat/truncate to match.
        """
        if conds.ndim > 2:
            conds_vec = conds.reshape(conds.shape[0], -1).float().to(device)
        else:
            conds_vec = conds.float().to(device)
        B = conds_vec.shape[0]
        if B == n:
            use_conds = conds_vec
        elif B == 1:
            use_conds = conds_vec.repeat(n, 1)
        else:
            # tile or truncate to match n
            reps = (n + B - 1) // B
            tiled = conds_vec.repeat(reps, 1)
            use_conds = tiled[:n]
        z = th.randn(n, int(latent_dim), device=device)
        return self.forward(z, use_conds)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    """
    Top-level sample adapter declared in CONTRACT. The eval binds args by name
    and expects an output shape (n_samples, *design_shape) with values in [0,1].
    We route conditions as provided (spatial_4d) and use the model's sample_batch.
    """
    # model is an instance of Generator already on `device`.
    return model.sample_batch(n_samples, conditions, latent_dim, device)


# Reshape layouts (copied from harness)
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

    # Instantiate model
    model = Generator(args.latent_dim, n_conds, design_shape).to(device)

    # optimizer
    opt = th.optim.Adam(model.parameters(), lr=args.lr)

    # training loop
    model.train()
    for epoch in range(int(args.n_epochs)):
        for bi, batch in enumerate(loader):
            x_flat = batch[0].float().to(device)  # [B, H*W]
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)  # [B, n_conds]

            B = x_flat.shape[0]
            k = int(args.k_samples)
            # Expand to k samples per condition
            zs = th.randn(B * k, args.latent_dim, device=device)
            conds_rep = conds.unsqueeze(1).repeat(1, k, 1).reshape(B * k, -1)

            outs = model.forward(zs, conds_rep)  # [B*k, H, W]
            outs = outs.reshape(B, k, *model.design_shape)
            avg = outs.mean(dim=1)  # [B, H, W]

            target = x_flat.reshape(B, *model.design_shape)
            mse = F.mse_loss(avg, target)

            # encourage diversity: mean pixelwise variance across k
            var = outs.var(dim=1).mean()
            loss = mse - args.beta_div * var

            opt.zero_grad()
            loss.backward()
            opt.step()

            if args.track and (bi % args.sample_interval == 0):
                try:
                    # raw condition columns for the grid logger -> stack as [B, n_conds]
                    conds_for_grid = conds.detach().cpu()
                    log_design_grid(model, conds_for_grid, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped: {exc}")

    # Save checkpoint
    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    # Final grid log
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
