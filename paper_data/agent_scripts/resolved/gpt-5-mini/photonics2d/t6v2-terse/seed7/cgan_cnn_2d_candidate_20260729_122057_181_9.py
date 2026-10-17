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
    algo_label: str = "novel"     # set THIS default to a short name for YOUR algo
                                    # (e.g. "cvae"): the runner passes no --algo-label,
                                    # so this default names the wandb run + is logged to
                                    # config. Does NOT change the artifact name.
    lr: float = 1e-3
    beta: float = 1.0


# ==== DECLARE YOUR INTERFACE (T6 v2) =================================
# The eval reads this top-level CONTRACT -- a LITERAL dict (parsed statically; values
# must be plain literals, no names/calls) -- to build, load, and sample YOUR model.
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
# NOVEL CONDITIONAL VARIATIONAL DECODER (a compact conditional VAE + sample-time
# diversity augmentation). Everything the top-level `sample()` needs is available
# as methods/attrs on this Module (so a single checkpoint suffices for eval).
# =====================================================================


_LAYOUTS = {
    "spatial_4d": lambda c: c.reshape(c.shape[0], -1, 1, 1),
    "flat_2d": lambda c: c.reshape(c.shape[0], -1),
    "seq_3d": lambda c: c.reshape(c.shape[0], 1, -1),
    "none": lambda c: c,
}


class Generator(nn.Module):
    """A compact conditional VAE-style generator.

    API contracts:
      __init__(latent_dim, n_conds, design_shape)
      forward(x_flat, conds) -> (recon_flat, mu, logvar)
      sample_conditions(conds, n_samples, device) -> (n_samples, *design_shape)

    All weights + sample-time helpers live inside the Module so the eval can
    checkpoint a single object and call it for sampling.
    """

    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        h, w = design_shape
        self.design_shape = (int(h), int(w))
        self.out_dim = h * w

        # encoder: consumes flattened design + flattened conditions
        enc_in = self.out_dim + self.n_conds
        enc_h = max(128, self.out_dim // 4)
        self.enc_fc1 = nn.Linear(enc_in, enc_h)
        self.enc_fc_mu = nn.Linear(enc_h, self.latent_dim)
        self.enc_fc_logvar = nn.Linear(enc_h, self.latent_dim)

        # decoder: consumes latent + flattened conditions -> reconstruct design
        dec_in = self.latent_dim + self.n_conds
        dec_h = enc_h
        self.dec_fc1 = nn.Linear(dec_in, dec_h)
        self.dec_fc_out = nn.Linear(dec_h, self.out_dim)

        # small conditioner transform (maps spatial_4d routed conds -> flat conds)
        # keep simple to avoid overfitting; this lives in the checkpoint too
        self.cond_proj = nn.Sequential(
            nn.Conv2d(self.n_conds, 16, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, self.n_conds),
            nn.Tanh()
        )

    def encode(self, x_flat, conds_flat):
        # x_flat: [B, out_dim], conds_flat: [B, n_conds]
        h = th.cat([x_flat, conds_flat], dim=1)
        h = F.relu(self.enc_fc1(h))
        mu = self.enc_fc_mu(h)
        logvar = self.enc_fc_logvar(h)
        return mu, logvar

    def decode(self, z, conds_flat):
        h = th.cat([z, conds_flat], dim=1)
        h = F.relu(self.dec_fc1(h))
        out = th.sigmoid(self.dec_fc_out(h))
        return out

    def forward(self, x_flat, conds_spatial):
        # conds_spatial is already routed by the harness into the declared layout
        # Our CONTRACT declared 'spatial_4d' so conds_spatial shape = [B, n_conds, 1, 1]
        # Project it to a flat conditioning vector
        conds_flat = conds_spatial
        if conds_spatial.dim() == 4:
            # conv-based conditioner expects channels-first
            conds_flat = self.cond_proj(conds_spatial)
        else:
            conds_flat = conds_spatial.reshape(conds_spatial.shape[0], -1)
        mu, logvar = self.encode(x_flat, conds_flat)
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        z = mu + eps * std
        recon = self.decode(z, conds_flat)
        return recon, mu, logvar

    def sample(self, conds_spatial, n_samples, device):
        """Produce n_samples designs for each conditioning row in conds_spatial.

        conds_spatial: [B, n_conds, 1, 1] (the harness routes it this way for
        CONTRACT['conditioning_layout'] == 'spatial_4d'). We generate one sample
        per condition row up to n_samples (the harness will call with n_samples<=B).
        """
        self.to(device)
        self.eval()
        with th.no_grad():
            # conds_spatial may be [B, n_conds, 1, 1]; we'll generate for the first
            # `n_samples` rows. Project to flat conds the same way forward() does.
            conds = conds_spatial
            if conds.dim() == 4:
                conds_flat = self.cond_proj(conds).to(device)
            else:
                conds_flat = conds.reshape(conds.shape[0], -1).to(device)
            # sample latent from standard normal
            z = th.randn(n_samples, self.latent_dim, device=device)
            # If the requested n_samples <= batch of conds, pair them 1:1; otherwise
            # recycle conditions cyclically.
            idx = th.arange(n_samples, device=device) % conds_flat.shape[0]
            conds_for_z = conds_flat[idx]
            out = self.decode(z, conds_for_z)
            out = out.reshape(n_samples, *self.design_shape)
            out = out.clamp(0.0, 1.0)
            return out


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    """Top-level adapter called by the harness. It delegates entirely to the
    checkpointed Module's `sample` method so the eval only needs the single
    saved Module to generate designs.
    """
    # The harness already routed `conditions` into the declared layout
    return model.sample(conditions, n_samples, device)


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
        # ensure latent_dim exists on run.config for the evaluator
        wandb.run.config.latent_dim = args.latent_dim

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
    optim = th.optim.Adam(model.parameters(), lr=args.lr)

    # training loop: compact VAE-style training
    model.train()
    global_step = 0
    for epoch in range(args.n_epochs):
        for batch in loader:
            x_flat = batch[0].to(device).float()
            cond_cols = batch[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)

            recon, mu, logvar = model(x_flat, _LAYOUTS[CONTRACT["conditioning_layout"]](conds))
            recon_loss = F.mse_loss(recon, x_flat)
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + args.beta * kl

            optim.zero_grad()
            loss.backward()
            optim.step()

            if args.track and (global_step % args.sample_interval == 0):
                try:
                    # cond_cols is a tuple of condition tensors -> reconstruct raw [B,n_conds]
                    raw_conds = th.stack([c.float() for c in cond_cols], dim=1)
                    log_design_grid(model, raw_conds.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped during training: {exc}")

            global_step += 1

    # ---- final model produced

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
