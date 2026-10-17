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
    algo_label: str = "novel_sculpt"
    lr: float = 1e-3
    beta: float = 1e-2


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
# Novel algorithm: Conditional Latent-Space Sculptor (a lightweight
# conditional VAE/decoder-with-shift). All sampling code lives inside the
# checkpointed Module (state_dict). The evaluator will load the Generator
# class, restore state_dict under the "model" key, and call sample(...)
# using the parameter names declared above.
# =====================================================================


class Generator(nn.Module):
    """A compact conditional decoder with a learned condition->latent shift
    (the "sculptor"). The model maps z ~ N(0,I) + shift(cond) through an MLP
    followed by ConvTranspose layers to produce a design image in [0,1].

    Signature must be: __init__(latent_dim, n_conds, design_shape)
    """

    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        # design_shape is a tuple like (H, W)
        self.design_shape = tuple(design_shape)
        H, W = self.design_shape
        self.H, self.W = H, W

        # Condition embedder: simple MLP that produces a shift vector in latent
        self.cond_emb = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.n_conds, 64),
            nn.ReLU(),
            nn.Linear(64, self.latent_dim),
        )

        # Decoder: map latent -> image via MLP then reshape -> conv refine
        self.fc = nn.Sequential(
            nn.Linear(self.latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 8 * 8 * 16),
            nn.ReLU(),
        )
        # Conv decoder blocks (kept small to be fast on CPU dryruns)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(16, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1),
        )

        # A tiny auxiliary network to predict a per-sample temperature for
        # stochasticity (encourages variety)
        self.temp_head = nn.Sequential(nn.Linear(self.n_conds, 32), nn.ReLU(), nn.Linear(32, 1))

        # Initialize weights modestly
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, z, cond_embed=None):
        """Decode a batch of latents z (B, latent_dim) into images (B, H, W).
        cond_embed is unused in forward but present to allow joint training.
        """
        B = z.shape[0]
        x = self.fc(z)  # (B, 8*8*16)
        x = x.view(B, 16, 8, 8)
        x = self.dec(x)  # (B, 1, H', W')
        # Resize to target design_shape if needed
        x = F.interpolate(x, size=(self.H, self.W), mode="bilinear", align_corners=False)
        x = torch_sigmoid(x)
        # squeeze channel dim
        x = x.squeeze(1)
        return x

    def cond_shift(self, conditions):
        """Map conditions (already routed per CONTRACT['conditioning_layout'])
        to a latent shift vector of shape (B, latent_dim). The eval will route
        the raw (B, n_conds) into spatial_4d before calling sample(), but our
        local training uses the raw columns stacked to shape (B, n_conds).
        """
        # Accept either flat (B, n_conds) or spatial (B, n_conds, 1, 1)
        if conditions.dim() == 4:
            # spatial_4d layout
            cond = conditions.reshape(conditions.shape[0], -1)
        else:
            cond = conditions.view(conditions.shape[0], -1)
        shift = self.cond_emb(cond)  # (B, latent_dim)
        return shift

    def sample_latent(self, conditions, n_samples, latent_dim):
        """Produce latents for sampling. We allow per-condition temperature
        to encourage diversity: z = eps * (1 + sigmoid(temp(cond))).
        """
        B = conditions.shape[0]
        device = next(self.parameters()).device
        # cond for temp head should be flat
        if conditions.dim() == 4:
            cond_flat = conditions.reshape(B, -1)
        else:
            cond_flat = conditions.reshape(B, -1)
        temp_logit = self.temp_head(cond_flat).clamp(-4, 4)  # (B,1)
        temp = (th.sigmoid(temp_logit) * 0.7 + 0.3).view(B, 1)  # in [0.3,1.0]

        # Draw n_samples per condition if requested (we support B == n_samples)
        if n_samples != B:
            # If caller asked for a different n_samples, tile or sample randomconds
            if B == 1:
                # expand the single condition to n_samples
                conds = conditions.repeat(n_samples, 1, 1, 1) if conditions.dim() == 4 else conditions.repeat(n_samples, 1)
                B_eff = n_samples
                temp = temp.repeat(n_samples, 1)
            else:
                # If mismatch and B>1, sample first n_samples rows (caller should match)
                take = list(range(min(B, n_samples)))
                conds = conditions[take]
                B_eff = conds.shape[0]
                temp = temp[:B_eff]
        else:
            conds = conditions
            B_eff = B

        # Compute shift and draw noise
        shift = self.cond_shift(conds).to(device)
        eps = th.randn(B_eff, int(latent_dim), device=device)
        z = eps * temp + shift
        return z


def torch_sigmoid(x):
    return th.sigmoid(x)


# sample() declared as in CONTRACT['sample_args']
def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    """Produce n_samples designs in [0,1] given routed `conditions`.

    - `conditions` is already reshaped per CONTRACT['conditioning_layout'] by
      the harness (spatial_4d -> (B, n_conds, 1, 1)).
    - `model` is an instance of Generator (loaded with checkpoint state_dict).
    """
    model_device = next(model.parameters()).device
    model.to(device)
    model.eval()
    with th.no_grad():
        B = conditions.shape[0]
        # If harness provided fewer/more rows than n_samples, our model handles
        # tiling internally in sample_latent.
        z = model.sample_latent(conditions.to(device), n_samples, latent_dim)
        out = model(z, cond_embed=None)
        # If out has different batch size than requested, adjust/truncate
        if out.shape[0] != n_samples:
            if out.shape[0] > n_samples:
                out = out[:n_samples]
            else:
                # tile
                reps = int((n_samples + out.shape[0] - 1) / out.shape[0])
                out = out.repeat(reps, *[1 for _ in out.shape[1:]])[:n_samples]
        # ensure in [0,1]
        out = out.clamp(0.0, 1.0)
        return out


# ===== Training script main =====
if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)
    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    # Seeding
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

    # Instantiate model per required signature
    model = Generator(args.latent_dim, n_conds, design_shape).to(device)

    # Optimizer
    opt = th.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop: simple reconstruction objective with a small sculptor
    # regularizer that keeps the condition->shift small (novelty: sculpting
    # the latent means conditioned on problem columns).
    n_steps = 0
    for epoch in range(args.n_epochs):
        model.train()
        for batch in loader:
            n_steps += 1
            flat_design = batch[0].to(device)  # flattened design
            cond_cols = batch[1:]
            # stack conditions into (B, n_conds)
            conds = th.stack([c.float() for c in cond_cols], dim=1).to(device)
            B = conds.shape[0]
            # route to spatial_4d layout for internal methods that expect it
            routed = conds.reshape(B, -1, 1, 1)

            # sample latents
            z = model.sample_latent(routed, B, args.latent_dim)
            recon = model(z, cond_embed=None)  # (B, H, W)
            target = flat_design.view(B, *design_shape)

            # losses: pixel-wise MSE + sculptor regularizer
            recon_loss = F.mse_loss(recon, target)
            # sculptor penalty: magnitude of shift vectors
            shift = model.cond_shift(routed)
            sculpt_pen = args.beta * (shift ** 2).mean()

            loss = recon_loss + sculpt_pen
            opt.zero_grad()
            loss.backward()
            opt.step()

            # logging
            if args.track and (n_steps % args.sample_interval == 0):
                try:
                    # replicate the harness's call: take a raw conditions batch
                    conds_raw = conds.detach().cpu()
                    log_design_grid(model, conds_raw, args.latent_dim, design_shape,
                                    problem.conditions_keys, device)
                except Exception as exc:
                    print(f"[designs] grid logging skipped: {exc}")

        # end epoch
        if args.track:
            wandb.log({"epoch": epoch, "recon_loss": float(recon_loss), "sculpt_pen": float(sculpt_pen)})

    # finished training
    # Save checkpoint exactly as required by the CONTRACT + supervisor
    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])

    # Final design grid log (best-effort)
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
