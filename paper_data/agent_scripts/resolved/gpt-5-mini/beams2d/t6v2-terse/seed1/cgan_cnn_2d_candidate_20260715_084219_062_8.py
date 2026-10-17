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
# Novel conditional VAE-like generator with FiLM-style conditioning
# This implementation keeps all sampling helpers inside the single
# checkpointed module under the key 'model'. The sample() adapter below
# calls model.decode(...) so evaluation can load the module and sample.
# =====================================================================

import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(design_shape)
        self.out_dim = int(np.prod(self.design_shape))

        # Conditioning embed: projects routed conditions (spatial_4d -> (B, n_conds,1,1))
        # to a compact vector used to FiLM-modulate decoder layers.
        self.cond_proj = nn.Sequential(
            nn.Conv2d(self.n_conds, 32, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=1),
            nn.ReLU(),
        )
        # Pool to vector
        self.cond_fc = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )

        # Encoder: maps (design_flat + cond_vec) -> mu, logvar
        self.encoder_fc = nn.Sequential(
            nn.Linear(self.out_dim + 128, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
        )
        self.enc_mu = nn.Linear(512, self.latent_dim)
        self.enc_logvar = nn.Linear(512, self.latent_dim)

        # Decoder: simple MLP that is FiLM-modulated by condition vector
        self.dec_fc1 = nn.Linear(self.latent_dim, 512)
        self.dec_fc2 = nn.Linear(512, 1024)
        self.dec_out = nn.Linear(1024, self.out_dim)

        # FiLM modulation parameters (maps cond_vec -> scale and shift for layers)
        self.film1 = nn.Linear(128, 512 * 2)  # scale and shift for dec_fc1
        self.film2 = nn.Linear(128, 1024 * 2)  # for dec_fc2

        # Initialize small weights for stability
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x_flat, cond_routed):
        # cond_routed: (B, n_conds, 1, 1)
        c = self.cond_proj(cond_routed)  # (B, 32, 1, 1)
        c = c.view(c.shape[0], -1)  # (B, 32)
        c = self.cond_fc(c)  # (B, 128)
        x = th.cat([x_flat, c], dim=1)
        h = self.encoder_fc(x)
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        return mu, logvar, c

    def reparam(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        return mu + eps * std

    def decode(self, z, cond_routed):
        # cond_routed: (B, n_conds, 1, 1)
        c = self.cond_proj(cond_routed)
        c = c.view(c.shape[0], -1)
        c = self.cond_fc(c)  # (B,128)
        # FiLM params
        film1 = self.film1(c).view(c.shape[0], 2, 512)
        film2 = self.film2(c).view(c.shape[0], 2, 1024)

        h1 = self.dec_fc1(z)  # (B,512)
        scale1, shift1 = film1[:, 0, :], film1[:, 1, :]
        h1 = F.relu(h1 * (1 + scale1) + shift1)

        h2 = self.dec_fc2(h1)
        scale2, shift2 = film2[:, 0, :], film2[:, 1, :]
        h2 = F.relu(h2 * (1 + scale2) + shift2)

        out = th.sigmoid(self.dec_out(h2))
        out = out.view(out.shape[0], *self.design_shape)
        return out

    def forward(self, x_flat, cond_routed):
        mu, logvar, _ = self.encode(x_flat, cond_routed)
        z = self.reparam(mu, logvar)
        recon = self.decode(z, cond_routed)
        return recon, mu, logvar


# sample MUST be top-level and match CONTRACT['sample_args'] order/names.
# It must only rely on objects stored inside the single checkpointed nn.Module
# (i.e., methods/attributes of `model`). The evaluator will load the model
# instance and call sample(model=..., conditions=..., n_samples=..., ...).

def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    """Generate n_samples designs corresponding to the provided routed conditions.
    `conditions` are already reshaped according to CONTRACT['conditioning_layout'].
    We produce one sample per condition (n_samples must equal conditions.shape[0]).
    """
    model_device = next(model.parameters()).device if sum(p.numel() for p in model.parameters())>0 else device
    model = model.to(model_device)
    # conditions shape may be (B, n_conds, 1, 1) because conditioning_layout=spatial_4d
    # Flatten to (B, n_conds,1,1) preserved; decoder expects routed shape.
    B = conditions.shape[0]
    if n_samples != B:
        # If requested n_samples is different, sample randomly from conditions.
        # We'll tile conditions to match n_samples by repeating.
        reps = int(np.ceil(n_samples / B))
        conds = conditions.repeat(reps, *([1] * (conditions.dim() - 1)))[:n_samples]
    else:
        conds = conditions
    # sample z ~ N(0,I)
    z = th.randn(n_samples, latent_dim, device=model_device)
    with th.no_grad():
        designs = model.decode(z, conds.to(model_device))
    # Ensure in [0,1]
    designs = designs.clamp(0.0, 1.0)
    return designs


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape      # e.g. (50, 100)
    n_conds = len(problem.conditions_keys)         # e.g. 4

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

    # optimizer + training hyperparams
    lr = 3e-4
    optimizer = th.optim.Adam(model.parameters(), lr=lr)
    beta = 1e-4  # KL weight

    model.train()
    step = 0
    for epoch in range(args.n_epochs):
        for batch in loader:
            # batch = (design_flat, cond1, cond2, ...)
            x_flat = batch[0].to(device)
            cond_cols = batch[1:]
            # stack conditions into shape [B, n_conds]
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            # route to spatial_4d as CONTRACT declares
            conds_routed = conds.reshape(conds.shape[0], -1, 1, 1)

            optimizer.zero_grad()
            recon, mu, logvar = model(x_flat, conds_routed)
            # recon: (B, *design_shape)
            recon_flat = recon.view(recon.shape[0], -1)
            # Reconstruction loss (MSE)
            rec_loss = F.mse_loss(recon_flat, x_flat)
            # KL divergence
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = rec_loss + beta * kl
            loss.backward()
            optimizer.step()

            if args.track and (step % args.sample_interval == 0):
                try:
                    cond_cols = next(iter(loader))[1:]
                    conds_vis = th.stack([c.float() for c in cond_cols], dim=1)
                    log_design_grid(model, conds_vis.to(device), args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped: {exc}")

            step += 1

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
            conds = th.stack([c.float() for c in cond_cols], dim=1)  # [B, n_conds]
            log_design_grid(model, conds.to(device), args.latent_dim, design_shape,
                            problem.conditions_keys, device)
        except Exception as exc:  # noqa: BLE001 -- visualisation must never crash a run
            print(f"[designs] grid logging skipped: {exc}")

    if args.track:
        wandb.finish()
