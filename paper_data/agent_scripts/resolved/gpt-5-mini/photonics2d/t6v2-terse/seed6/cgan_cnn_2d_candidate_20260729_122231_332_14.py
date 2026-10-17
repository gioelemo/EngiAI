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
                                  # (e.g. "cvae"): the runner passes no --algo-label,
                                  # so this default names the wandb run + is logged to
                                  # config. Does NOT change the artifact name.
    # Add your own hyperparameters (lr, betas, ...) as extra fields here.
    lr: float = 1e-3


# ==== DECLARE YOUR INTERFACE (T6 v2) =================================
# The eval reads this top-level CONTRACT -- a LITERAL dict (parsed statically; values
# must be plain literals, no names/calls) -- to build, load, and sample YOUR model.
# Adjust EVERY value to match the algorithm you implement below; see the interface spec
# for each field's meaning + allowed values.
CONTRACT = {
    "family": "novel",            # your algorithm family name (free-form label)
    "model_class": "Generator",   # the top-level nn.Module the eval loads (getattr)
    "conditioning_layout": "spatial_4d",  # how the eval reshapes conditions before
                                          # sample(); one of the allowed layouts
    "checkpoint_filename": "model.pth",   # the file you th.save() below
    "checkpoint_key": "model",            # the state_dict key inside that file
    "artifact_suffix": "model",           # wandb artifact = {problem}_{algo}_{this}
    "sample_args": [                      # sample()'s parameter names, in order,
        "model", "conditions", "n_samples", "latent_dim", "design_shape", "device",
    ],
    "latent_dim": 32,             # the noise width sample() draws (== Args.latent_dim)
}


# =====================================================================
# YOUR NOVEL ALGORITHM (MODULE SCOPE -- both MUST be top-level, NOT inside __main__:
# the eval does `getattr(module, CONTRACT["model_class"])` and calls the top-level
# `sample`):
#   class Generator(nn.Module):            # named by CONTRACT["model_class"]
#       def __init__(latent_dim, n_conds, design_shape): ...   # THIS signature
#       def forward(self, ...): ...
#   def sample(model, conditions, n_samples, latent_dim, design_shape, device):
#       ...                                # -> (n_samples, *design_shape) in [0, 1]
# (sample()'s parameters are declared in CONTRACT["sample_args"].) Keep everything
# sample() needs inside the ONE nn.Module you checkpoint under CONTRACT["checkpoint_key"].
# =====================================================================

import torch.nn as nn
import torch.nn.functional as F

class Generator(nn.Module):
    """
    A compact conditional VAE-like generator.
    Encoder and decoder live in this Module; sampling draws z~N(0,1) and decodes
    conditioned on the provided spatialized conditions (B, n_conds, 1, 1).
    """
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        H, W = self.design_shape
        # Small encoder
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(),
        )
        # Bottleneck size depends on input H,W; shrink to a compact vector
        # compute a reasonable receptive map size
        self._fh = max(1, H // 4)
        self._fw = max(1, W // 4)
        self.enc_fc = nn.Linear(128 * self._fh * self._fw + self.n_conds, 128)
        self.mu = nn.Linear(128, self.latent_dim)
        self.logvar = nn.Linear(128, self.latent_dim)

        # Decoder: map (z + conds) -> image via FC -> conv
        self.dec_fc = nn.Linear(self.latent_dim + self.n_conds, 128 * self._fh * self._fw)
        self.dec_conv = nn.Sequential(
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(64, 1, 3, 1, 1),
            nn.Sigmoid(),
        )

    def encode(self, x, conds):
        # x: (B, H, W) or (B, 1, H, W)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.enc_conv(x)
        h = h.view(h.shape[0], -1)
        # conds routed as spatial_4d (B, n_conds, 1,1) -> flatten
        c = conds.view(conds.shape[0], -1)
        h = th.cat([h, c], dim=1)
        h = F.relu(self.enc_fc(h))
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, conds):
        # z: (B, latent_dim), conds: (B, n_conds, 1,1)
        c = conds.view(conds.shape[0], -1)
        h = th.cat([z, c], dim=1)
        h = F.relu(self.dec_fc(h))
        h = h.view(h.shape[0], 128, self._fh, self._fw)
        # Upsample to target spatial size before final convs
        h = F.interpolate(h, size=self.design_shape, mode='bilinear', align_corners=False)
        x = self.dec_conv(h)
        x = x.squeeze(1)  # (B, H, W)
        return x

    def forward(self, x_flat, conds):
        # x_flat is flattened design vector (B, H*W)
        B = x_flat.shape[0]
        x = x_flat.view(B, *self.design_shape)
        mu, logvar = self.encode(x, conds)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, conds)
        return recon, mu, logvar

    def sample_from_prior(self, conds, n_samples, device):
        # conds: routed conditions; if conds has shape (B, ...), we will sample per row
        # If n_samples equals conds.shape[0], return one per condition.
        B = conds.shape[0]
        z = th.randn(B, self.latent_dim, device=device)
        return self.decode(z, conds)


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    """
    The eval binds parameters by name per CONTRACT['sample_args'].
    `conditions` is already routed into CONTRACT['conditioning_layout'] (spatial_4d).
    We generate one sample per provided condition row (n_samples==conditions.shape[0]).
    """
    model_device = next(model.parameters()).device if any(True for _ in model.parameters()) else device
    model.to(model_device)
    # conditions expected shape (n, n_conds, 1,1)
    conds = conditions.to(model_device).float()
    # If n_samples doesn't match available condition rows, adapt: if n_samples < B take first n,
    # if greater, repeat conditions.
    B = conds.shape[0]
    if n_samples != B:
        if n_samples < B:
            conds = conds[:n_samples]
        else:
            reps = (n_samples + B - 1) // B
            conds = conds.repeat(reps, 1, 1, 1)[:n_samples]
    with th.no_grad():
        out = model.sample_from_prior(conds, n_samples, model_device)
    # ensure in [0,1]
    out = out.clamp(0.0, 1.0)
    return out


# Reshape raw (B, n_conds) conditions into CONTRACT["conditioning_layout"] -- the SAME
# routing the eval applies before calling your sample(), so this grid stays consistent
# with how the model is scored.
_LAYOUTS = {
    "spatial_4d": lambda c: c.reshape(c.shape[0], -1, 1, 1),
    "flat_2d": lambda c: c.reshape(c.shape[0], -1),
    "seq_3d": lambda c: c.reshape(c.shape[0], 1, -1),
    "none": lambda c: c,
}


def log_design_grid(model, conditions, latent_dim, design_shape,
                    conditions_keys, device):
    """Log engiopt's EXACT designs view to wandb: a 5x5 grid of 25 generated
    designs, each subplot titled with its condition key:value pairs, under the
    "designs" key. Algorithm-agnostic -- it routes conditions to your declared layout
    and binds YOUR sample() BY NAME (exactly as the eval does). The harness calls this
    once post-training; call it every args.sample_interval batches inside your loop
    (guarded by args.track) for engiopt's progression."""
    if os.environ.get("WANDB_MODE", "").lower() == "offline":
        return  # offline dryrun has no UI; skip (also avoids a CPU render every batch)
    import matplotlib

    matplotlib.use("Agg")  # headless GPU node -- force a non-interactive backend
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
    conds = np.asarray(conds).reshape(n, -1)  # [n, n_conds]
    n_c = conds.shape[1]  # bound titles to actual columns (never IndexError)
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
    # ALWAYS the same "designs" key -> wandb renders ONE media panel with a step SLIDER.
    wandb.log({"designs": wandb.Image(fname)})


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape      # (H, W) for this problem
    n_conds = len(problem.conditions_keys)         # this problem's conditioning count

    # Seeding (seed any other RNGs your algorithm uses, too).
    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True
    device = th.device("cuda" if th.cuda.is_available() else "cpu")

    if args.track:
        # config logs latent_dim (the functional eval reads this from the wandb config) + algo_label &
        # tier so the novel run is identifiable. The run NAME uses algo_label
        # ({problem}__{algo_label}__{seed}__{ts} -- engiopt's convention).
        wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                   config={**vars(args), "tier": "t6v2"}, save_code=True,
                   name=f"{args.problem_id}__{args.algo_label}__{args.seed}__{int(time.time())}")

    # Training data: flattened optimal designs + the conditioning columns.
    ds = problem.dataset.with_format("torch", device=device)["train"]
    ds = th.utils.data.TensorDataset(
        ds["optimal_design"][:].flatten(1),
        *[ds[key][:] for key in problem.conditions_keys],
    )
    loader = th.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    # ---- TRAIN your algorithm here: instantiate your model (the class named in
    # ---- CONTRACT["model_class"], constructed as (args.latent_dim, n_conds,
    # ---- design_shape)), move it to `device`, and train it on `loader` for
    # ---- args.n_epochs. For engiopt's PROGRESSION view, every args.sample_interval
    # ---- batches (guarded by args.track) take a RAW conditions batch `c` of shape
    # ---- [B, n_conds] and call:
    # ----   log_design_grid(model, c, args.latent_dim, design_shape,
    # ----                   problem.conditions_keys, device)
    model = Generator(args.latent_dim, n_conds, design_shape).to(device)
    opt = th.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop: conditional VAE objective (reconstruction + KLD)
    model.train()
    for epoch in range(args.n_epochs):
        for bidx, batch in enumerate(loader):
            # batch: (design_flat, cond1, cond2, ...)
            design_flat = batch[0].to(device)
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)  # [B, n_conds]
            # route to spatial_4d layout for model (B, n_conds,1,1)
            routed = _LAYOUTS[CONTRACT["conditioning_layout"]](conds)
            recon, mu, logvar = model(design_flat, routed)
            # reconstruction loss (MSE)
            H, W = design_shape
            recon_flat = recon.view(recon.shape[0], -1)
            loss_recon = F.mse_loss(recon_flat, design_flat)
            # KLD
            kld = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = loss_recon + 1e-3 * kld
            opt.zero_grad()
            loss.backward()
            opt.step()

            # Progression logging
            if args.track and (bidx % args.sample_interval == 0):
                try:
                    # raw conditions batch for progression view must be shape [B, n_conds]
                    c = conds.detach().cpu()
                    log_design_grid(model, c, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped during train: {exc}")

    # Checkpoint + artifact. The validator scans the SOURCE statically, so the
    # th.save() dict KEY + the artifact's _<suffix> must be STRING LITERALS that match
    # CONTRACT -- "model" == CONTRACT["checkpoint_key"], "model.pth" ==
    # CONTRACT["checkpoint_filename"], _model == CONTRACT["artifact_suffix"]. If you
    # rename any of them, change BOTH the CONTRACT above and these literals.
    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    # Log engiopt's 25-design "designs" grid (best-effort, AFTER the checkpoint).
    if args.track:
        try:
            cond_cols = next(iter(loader))[1:]  # the conditioning columns of a batch
            conds = th.stack([c.float() for c in cond_cols], dim=1)  # [B, n_conds]
            log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception as exc:  # noqa: BLE001 -- visualisation must never crash a run
            print(f"[designs] grid logging skipped: {exc}")

    if args.track:
        wandb.finish()
