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
    sample_interval: int = 400
    latent_dim: int = 32
    track: bool = False
    save_model: bool = False
    wandb_project: str = "engiopt"
    wandb_entity: str | None = None
    algo_label: str = "novel_cvae"
    lr: float = 1e-3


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


_LAYOUTS = {
    "spatial_4d": lambda c: c.reshape(c.shape[0], -1, 1, 1),
    "flat_2d": lambda c: c.reshape(c.shape[0], -1),
    "seq_3d": lambda c: c.reshape(c.shape[0], 1, -1),
    "none": lambda c: c,
}


class Generator(nn.Module):
    """
    A lightweight Conditional Variational Autoencoder with a small "mixture-promoting"
    diversity term: during training we encourage the decoder to produce diverse
    outputs for different latents conditioned on the same condition by maximizing
    the sample variance across multiple latents per condition.

    All components needed by sample() live inside this module.
    """

    def __init__(self, latent_dim, n_conds, design_shape):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_conds = int(n_conds)
        self.design_shape = tuple(design_shape)
        self.design_dim = int(self.design_shape[0] * self.design_shape[1])

        # Encoder: maps design + conds -> (mu, logvar)
        h = 256
        self.enc_fc1 = nn.Linear(self.design_dim + self.n_conds, h)
        self.enc_fc2 = nn.Linear(h, h // 2)
        self.enc_mu = nn.Linear(h // 2, self.latent_dim)
        self.enc_logvar = nn.Linear(h // 2, self.latent_dim)

        # Decoder: maps latent + conds -> design
        self.dec_fc1 = nn.Linear(self.latent_dim + self.n_conds, h // 2)
        self.dec_fc2 = nn.Linear(h // 2, h)
        self.dec_out = nn.Linear(h, self.design_dim)

        # Small conditioning projection used both in encoder & decoder
        self.cond_proj = nn.Linear(self.n_conds, self.n_conds)

    def forward(self, x_flat, conditions):
        """
        x_flat: [B, design_dim]
        conditions: either [B, n_conds] or routed shape with extra dims; we flatten.
        Returns: recon [B, design_dim], mu [B, latent_dim], logvar [B, latent_dim]
        """
        if conditions.ndim > 2:
            conds = conditions.reshape(conditions.shape[0], -1)
        else:
            conds = conditions
        conds = conds.float()
        x_flat = x_flat.float()
        enc_in = th.cat([x_flat, conds], dim=1)
        h = F.relu(self.enc_fc1(enc_in))
        h = F.relu(self.enc_fc2(h))
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        # Reparameterize
        std = (0.5 * logvar).exp()
        eps = th.randn_like(std)
        z = mu + eps * std
        # Decode
        dec_in = th.cat([z, conds], dim=1)
        d = F.relu(self.dec_fc1(dec_in))
        d = F.relu(self.dec_fc2(d))
        recon = th.sigmoid(self.dec_out(d))
        return recon, mu, logvar

    def decode(self, z, conditions):
        """Decode latent z with broadcasting across conditions."""
        if conditions.ndim > 2:
            conds = conditions.reshape(conditions.shape[0], -1)
        else:
            conds = conditions
        conds = conds.float()
        # z: [Bz, latent_dim]; conds: [Bc, n_conds]
        if conds.shape[0] == z.shape[0]:
            dec_in = th.cat([z, conds], dim=1)
            d = F.relu(self.dec_fc1(dec_in))
            d = F.relu(self.dec_fc2(d))
            recon = th.sigmoid(self.dec_out(d))
            return recon
        else:
            # If number of conditions differs, tile/truncate as needed
            if conds.shape[0] < z.shape[0]:
                # repeat last condition
                repeats = z.shape[0] - conds.shape[0]
                pad = conds[-1:].repeat(repeats, 1)
                conds_sel = th.cat([conds, pad], dim=0)
            else:
                conds_sel = conds[: z.shape[0]]
            dec_in = th.cat([z, conds_sel], dim=1)
            d = F.relu(self.dec_fc1(dec_in))
            d = F.relu(self.dec_fc2(d))
            recon = th.sigmoid(self.dec_out(d))
            return recon

    def sample_latent_prior(self, n_samples, device):
        return th.randn(n_samples, self.latent_dim, device=device)

    def sample(self, conditions, n_samples, device):
        """Generate n_samples designs conditioned on the provided conditions.
        conditions are routed according to CONTRACT['conditioning_layout'] by the
        harness; here we accept that shape and flatten to [B, n_conds]. We then
        pair the first n_samples conditions with n_samples latents.
        """
        if isinstance(conditions, th.Tensor):
            if conditions.ndim > 2:
                conds = conditions.reshape(conditions.shape[0], -1)
            else:
                conds = conditions
        else:
            conds = th.tensor(conditions, device=device, dtype=th.float32)
        Bc = conds.shape[0]
        if Bc == 0:
            # fallback: unconditional random designs
            z = self.sample_latent_prior(n_samples, device)
            conds_sel = th.zeros(n_samples, self.n_conds, device=device)
        else:
            # ensure we have at least n_samples condition vectors
            if Bc >= n_samples:
                conds_sel = conds[:n_samples].to(device)
            else:
                # repeat last condition
                repeats = n_samples - Bc
                pad = conds[-1:].unsqueeze(0).repeat(repeats, 1).to(device)
                conds_sel = th.cat([conds.to(device), pad], dim=0)
            z = self.sample_latent_prior(n_samples, device)
        with th.no_grad():
            recon = self.decode(z, conds_sel)
            recon = recon.reshape(n_samples, *self.design_shape)
        return recon


def sample(model, conditions, n_samples, latent_dim, design_shape, device):
    # adapter bound by the harness: call the model.sample() method which uses
    # the checkpointed internals. Ensure returned tensor in [0,1] and shape
    # (n_samples, *design_shape).
    return model.sample(conditions, n_samples, device)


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
    opt = th.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop: small CVAE training with a tiny diversity bonus.
    global_step = 0
    for epoch in range(args.n_epochs):
        model.train()
        for batch in loader:
            x_flat = batch[0].to(device)
            conds = th.stack([c.float() for c in batch[1:]], dim=1).to(device)
            recon, mu, logvar = model(x_flat, conds)
            # reconstruction (MSE) + KL
            recon_loss = F.mse_loss(recon, x_flat, reduction='mean')
            kl = -0.5 * th.mean(1 + logvar - mu.pow(2) - logvar.exp())
            # diversity: sample a few latents for the same conds and encourage
            # the decoder outputs to have non-zero variance (maximize variance)
            K = 2
            z = th.randn(K, x_flat.shape[0], model.latent_dim, device=device)  # [K,B,L]
            # reshape to (K*B, L) and replicate conds accordingly
            z_flat = z.reshape(K * x_flat.shape[0], model.latent_dim)
            conds_rep = conds.unsqueeze(0).repeat(K, 1, 1).reshape(K * x_flat.shape[0], -1)
            decs = model.decode(z_flat, conds_rep)  # [K*B, design_dim]
            decs = decs.reshape(K, x_flat.shape[0], -1)
            var_across = decs.var(dim=0).mean()
            diversity_bonus = -0.01 * var_across  # negative to maximize variance
            loss = recon_loss + 1e-3 * kl + diversity_bonus
            opt.zero_grad()
            loss.backward()
            opt.step()

            global_step += 1
            if args.track and (global_step % args.sample_interval == 0):
                try:
                    cond_cols = next(iter(loader))[1:]
                    conds_v = th.stack([c.float() for c in cond_cols], dim=1)
                    # Use harness log_design_grid if available
                    from_engi = globals().get('log_design_grid')
                    if from_engi is not None:
                        from_engi(model, conds_v.to(device), args.latent_dim, design_shape, problem.conditions_keys, device)
                except Exception:
                    pass

    # Checkpoint + artifact
    if args.save_model:
        th.save({"model": model.state_dict()}, "model.pth")
        if args.track:
            art = wandb.Artifact(f"{args.problem_id}_{args.algo}_model", type="model")
            art.add_file("model.pth")
            wandb.log_artifact(art, aliases=[f"seed_{args.seed}"])
