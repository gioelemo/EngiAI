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
    sample_interval: int = 400    # log a 25-design grid every N batches (engiopt's
                                  # progression); the harness also logs one at the end
    latent_dim: int = 32          # the functional eval reads this from the wandb config;
                                  # keep it == CONTRACT["latent_dim"] below
    track: bool = False           # --track enables wandb logging
    save_model: bool = False      # --save-model writes + logs the checkpoint
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "cvae"      # set THIS default to a short name for YOUR algo
                                  # (e.g. "cvae"): the runner passes no --algo-label,
                                  # so this default names the wandb run + is logged to
                                  # config. Does NOT change the artifact name.
    lr: float = 1e-3


# ==== DECLARE YOUR INTERFACE (T6 v2) =================================
# The eval reads this top-level CONTRACT -- a LITERAL dict (parsed statically; values
# must be plain literals, no names/calls) -- to build, load, and sample YOUR model.
# Adjust EVERY value to match the algorithm you implement below; see the interface spec
# for each field's meaning + allowed values.
CONTRACT = {
    "family": "cvae",             # your algorithm family name (free-form label)
    "model_class": "CVAE",        # the top-level nn.Module the eval loads (getattr)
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
# =====================================================================

class CVAE(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        h, w = design_shape

        # Encoder
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1 + n_conds, 32, kernel_size=4, stride=2, padding=1), # 20x50
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1), # 10x25
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 5x12
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # Calculate flat size dynamically
        with th.no_grad():
            dummy_x = th.zeros(1, 1 + n_conds, h, w)
            dummy_h = self.enc_conv(dummy_x)
            self.flat_size = dummy_h.shape[1]

        self.fc_mu = nn.Linear(self.flat_size, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_size, latent_dim)

        # Decoder
        self.dec_fc = nn.Linear(latent_dim + n_conds, self.flat_size)
        self.dec_conv = nn.Sequential(
            nn.Unflatten(1, (128, h // 8, w // 8)),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x, c):
        # x: [B, 1, H, W], c: [B, n_conds, 1, 1]
        c_spatial = c.expand(-1, -1, x.size(2), x.size(3))
        inp = th.cat([x, c_spatial], dim=1)
        h = self.enc_conv(inp)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = th.exp(0.5 * logvar)
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, c):
        # z: [B, latent_dim], c: [B, n_conds, 1, 1]
        c_flat = c.view(c.size(0), -1)
        inp = th.cat([z, c_flat], dim=1)
        h = self.dec_fc(inp)
        out = self.dec_conv(h)
        # Resize to exact design_shape if needed (due to stride/padding rounding)
        if out.shape[-2:] != self.design_shape:
            out = F.interpolate(out, size=self.design_shape, mode='bilinear', align_corners=False)
        return out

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
    return samples.squeeze(1)


def loss_function(recon_x, x, mu, logvar):
    # Binary Cross Entropy for reconstruction
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    # KL Divergence
    KLD = -0.5 * th.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return BCE + KLD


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
        # config logs latent_dim (the functional eval reads it back) + algo_label &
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
    # ---- args.n_epochs.
    model = CVAE(args.latent_dim, n_conds, design_shape).to(device)
    optimizer = th.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(args.n_epochs):
        total_loss = 0
        for batch_idx, (designs_flat, *cond_cols) in enumerate(loader):
            # Reshape designs to [B, 1, H, W]
            x = designs_flat.view(-1, 1, *design_shape).float()
            # Stack conditions and route to spatial_4d
            c = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            c_routed = _LAYOUTS[CONTRACT["conditioning_layout"]](c)

            optimizer.zero_grad()
            recon_x, mu, logvar = model(x, c_routed)
            loss = loss_function(recon_x, x, mu, logvar)
            loss.backward()
            total_loss += loss.item()
            optimizer.step()

            if args.track and batch_idx % args.sample_interval == 0:
                log_design_grid(model, c, args.latent_dim, design_shape,
                                problem.conditions_keys, device)
                model.train()

        avg_loss = total_loss / len(loader.dataset)
        if args.track:
            wandb.log({"epoch": epoch, "loss": avg_loss})
        print(f"Epoch {epoch}: Loss {avg_loss:.4f}")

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
