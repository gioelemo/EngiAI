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
    beta_kl: float = 1.0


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
# Novel conditional VAE-with-refinement: "CondRefineVAE"
# - Encoder: MLP that maps flattened design + flattened conditions -> (mu, logvar)
# - Decoder: MLP -> feature map -> small conv decoder to image
# - RefinementNet: small conv residual network that refines a coarse decode
# Sampling uses model.sample(z, cond) which draws z and decodes.
# Everything sample() needs comes from the `model` instance (class + weights).
# =====================================================================

import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(int(x) for x in design_shape)
        H, W = self.design_shape
        self.input_dim = H * W
        hidden = 512
        # Encoder: maps flattened design + flattened conds -> latent params
        self.enc_fc1 = nn.Linear(self.input_dim + self.n_conds, hidden)
        self.enc_fc2 = nn.Linear(hidden, hidden)
        self.enc_mu = nn.Linear(hidden, self.latent_dim)
        self.enc_logvar = nn.Linear(hidden, self.latent_dim)
        # Decoder: map latent + conds -> coarse image vector
        self.dec_fc1 = nn.Linear(self.latent_dim + self.n_conds, hidden)
        self.dec_fc2 = nn.Linear(hidden, hidden)
        # map to a small feature map (4x4 or appropriate)
        fmap_h = max(4, H // 8)
        fmap_w = max(4, W // 8)
        self.fmap_h = fmap_h
        self.fmap_w = fmap_w
        fmap_size = 128
        self.dec_to_fmap = nn.Linear(hidden, fmap_size * fmap_h * fmap_w)
        # Conv decoder that upsamples to design_shape
        self.decoder_conv = nn.Sequential(
            nn.Conv2d(fmap_size, 128, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Upsample(size=(H, W), mode='bilinear', align_corners=False),
            nn.Conv2d(32, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        # Refinement net: small residual conv stack that takes coarse image + conds
        # We'll inject condition by channel-wise projection
        self.cond_proj = nn.Linear(self.n_conds, 32)
        self.refine_conv = nn.Sequential(
            nn.Conv2d(1 + 32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x_flat, cond):
        # x_flat: [B, input_dim], cond: [B, n_conds]
        h = th.cat([x_flat, cond], dim=1)
        h = F.relu(self.enc_fc1(h))
        h = F.relu(self.enc_fc2(h))
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond):
        # z: [B, latent_dim], cond: [B, n_conds]
        h = th.cat([z, cond], dim=1)
        h = F.relu(self.dec_fc1(h))
        h = F.relu(self.dec_fc2(h))
        fmap = self.dec_to_fmap(h)
        B = fmap.shape[0]
        fmap = fmap.view(B, -1, self.fmap_h, self.fmap_w)
        coarse = self.decoder_conv(fmap)  # [B,1,H,W]
        # inject condition: project cond to spatial channels
        cond_chan = self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1)  # [B,32,1,1]
        cond_chan = cond_chan.expand(-1, -1, self.design_shape[0], self.design_shape[1])
        inp = th.cat([coarse, cond_chan], dim=1)
        refined = self.refine_conv(inp)
        # residual-style combine: coarse + small residual (we used sigmoid so combine gently)
        out = 0.5 * coarse + 0.5 * refined
        out = out.squeeze(1)
        return out

    def forward(self, x_flat, cond):
        mu, logvar = self.encode(x_flat, cond)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond)
        return recon, mu, logvar

    def sample_from_latent(self, z, cond):
        # z: [N, latent_dim], cond: [N, n_conds]
        return self.decode(z, cond)


# Top-level sample adapter declared by CONTRACT['sample_args'] order.
# The eval binds these by name. It passes `conditions` already routed according
# to CONTRACT['conditioning_layout'] (spatial_4d -> (B, n, 1, 1)).

def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    # model: the Generator instance (already on device by the harness)
    # conditions: routed tensor (B, n, 1, 1) -- flatten to (B, n)
    with th.no_grad():
        cond = conditions
        # flatten spatial layouts
        if cond.ndim > 2:
            cond = cond.reshape(cond.shape[0], -1)
        cond = cond.float().to(device)
        B = cond.shape[0]
        # decide how many outputs to produce
        N = int(n_samples)
        if B == N:
            use_cond = cond
        elif B == 1:
            use_cond = cond.repeat(N, 1)
        elif B >= N:
            use_cond = cond[:N]
        else:
            # tile to reach N
            reps = int(np.ceil(N / B))
            use_cond = cond.repeat(reps, 1)[:N]
        z = th.randn((use_cond.shape[0], int(latent_dim)), device=device)
        samples = model.sample_from_latent(z, use_cond)
        # samples: [N, H, W]
        # ensure in [0,1]
        samples = samples.clamp(0.0, 1.0)
        return samples


# Rest of the CLI boilerplate (unchanged) ==================================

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
    design_shape = problem.design_space.shape      # (H, W) for this problem
    n_conds = len(problem.conditions_keys)         # this problem's conditioning count

    # Seeding (seed any other RNGs your algorithm uses, too).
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

    # Simple training loop: VAE loss (MSE recon + KL). Use small beta schedule.
    total_steps = 0
    for epoch in range(args.n_epochs):
        model.train()
        for batch_idx, batch in enumerate(loader):
            total_steps += 1
            x_flat = batch[0].to(device)
            cond_cols = batch[1:]
            cond = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            recon, mu, logvar = model(x_flat, cond)
            # recon: [B, H, W] -> flatten
            recon_flat = recon.flatten(1)
            target = x_flat
            recon_loss = F.mse_loss(recon_flat, target)
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            # simple annealing for KL
            kl_weight = min(1.0, total_steps / 1000)
            loss = recon_loss + args.beta_kl * kl_weight * kl
            opt.zero_grad()
            loss.backward()
            opt.step()

            if args.track and (batch_idx % args.sample_interval == 0):
                # raw conditions batch for logging (shape [B, n_conds])
                conds = th.stack([c.float() for c in cond_cols], dim=1)
                try:
                    log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] progression logging skipped: {exc}")

        # end epoch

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
            cond_cols = next(iter(loader))[1:]
            conds = th.stack([c.float() for c in cond_cols], dim=1)
            log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception as exc:  # noqa: BLE001 -- visualisation must never crash a run
            print(f"[designs] grid logging skipped: {exc}")

    if args.track:
        wandb.finish()
