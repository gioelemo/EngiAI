# Starting from the last validated script but adding a top-level `sample` adapter
# placed before the final Generator alias. This helper will be used by evaluate_model
# in functional mode to load the trained checkpoint and generate samples.

"""Conditional GAN for the Beams2D topology-optimization problem.

The generator maps a latent vector plus conditioning to a design; the
discriminator scores (design, condition) pairs. In the blanked tier variants the
regions to complete are marked by ``# BLANK`` comments with a fill placeholder.
Keep all preserved code verbatim,
including the ``Generator = NetG`` alias and the checkpoint block -- the
``"generator"`` checkpoint key and the ``..._generator`` wandb artifact name are
contracts the evaluation relies on.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import random
import time

from engibench.utils.all_problems import BUILTIN_PROBLEMS
import matplotlib.pyplot as plt
import numpy as np
import torch as th
from torch import nn
from torchvision import transforms
import tqdm
import tyro

import wandb


@dataclass
class Args:
    """Command-line arguments."""

    problem_id: str = "beams2d"
    """Problem identifier."""
    algo: str = os.path.basename(__file__)[: -len(".py")]
    """The name of this algorithm."""

    # Tracking
    track: bool = True
    """Track the experiment with wandb."""
    wandb_project: str = "engiopt"
    """Wandb project name."""
    wandb_entity: str | None = None
    """Wandb entity name."""
    seed: int = 1
    """Random seed."""
    save_model: bool = False
    """Saves the model to disk."""

    # Algorithm specific
    n_epochs: int = 100
    """number of epochs of training"""
    batch_size: int = 32
    """size of the batches"""
    lr_gen: float = 0.0001
    """learning rate for the generator"""
    lr_disc: float = 0.0004
    """learning rate for the discriminator"""
    b1: float = 0.5
    """decay of first order momentum of gradient"""
    b2: float = 0.999
    """decay of first order momentum of gradient"""
    n_cpu: int = 8
    """number of cpu threads to use during batch generation"""
    latent_dim: int = 32
    """dimensionality of the latent space"""
    sample_interval: int = 400
    """interval between image samples"""


class NetG(nn.Module):
    """Conditional GAN generator that outputs 100 x 100 images.

    From noise + condition.

    Args:
        latent_dim (int): Dimensionality of the noise (latent) vector.
        n_conds (int): Number of conditional features (channels)
                             that will be given as (B, cond_features, 1, 1).
        num_filters: Number of filters in each upsampling stage.
        out_channels (int): Number of output channels in the final image (e.g. 3 for RGB).
    """

    def __init__(
        self,
        latent_dim: int,
        n_conds: int,
        design_shape: tuple[int, int],
        num_filters: list[int] = [256, 128, 64, 32],  # noqa: B006
        out_channels: int = 1,
    ):
        super().__init__()
        # ========================================================
        # BLANK B3.G.init
        # ========================================================
        # Implement names matching canonical cgan_cnn_2d ('z_path', 'c_path', 'up_blocks', 'final_conv')
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.design_shape = design_shape
        self.out_channels = out_channels

        # Process z: expand from (B, z_dim,1,1) to spatial map using ConvTranspose
        self.z_path = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, num_filters[0], kernel_size=7, stride=1),
            nn.BatchNorm2d(num_filters[0]),
            nn.ReLU(True),
        )

        # Process condition vector c (B, n_conds,1,1) -> project to feature map and expand
        self.c_path = nn.Sequential(
            nn.Conv2d(n_conds, num_filters[0], kernel_size=1),
            nn.BatchNorm2d(num_filters[0]),
            nn.ReLU(True),
        )

        # Upsampling blocks: alternate conv transpose to double spatial dims
        blocks = []
        prev = num_filters[0]
        for f in num_filters[1:]:
            blocks.append(nn.ConvTranspose2d(prev, f, kernel_size=4, stride=2, padding=1))
            blocks.append(nn.BatchNorm2d(f))
            blocks.append(nn.ReLU(True))
            prev = f
        self.up_blocks = nn.Sequential(*blocks)

        # Final conv to get desired output channels
        self.final_conv = nn.Sequential(
            nn.Conv2d(prev, out_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Generator.

        Inputs:
            z: (B, z_dim, 1, 1).
            c: (B, cond_features, 1, 1).
        Output:
            out: (B, out_channels, 100, 100).
        """
        # ========================================================
        # BLANK B3.G.forward
        # ========================================================
        # Ensure z is (B, latent_dim,1,1) and c is (B, n_conds,1,1)
        zf = self.z_path(z)  # -> (B, F, 7,7)
        cf = self.c_path(c)
        if cf.ndim == 4 and cf.shape[2] == 1 and cf.shape[3] == 1:
            cf = nn.functional.interpolate(cf, size=(zf.shape[2], zf.shape[3]), mode='nearest')
        else:
            cf = nn.functional.interpolate(cf, size=(zf.shape[2], zf.shape[3]), mode='nearest')

        x = zf + cf
        x = self.up_blocks(x)
        x = self.final_conv(x)
        out = nn.functional.interpolate(x, size=self.design_shape, mode='bilinear', align_corners=False)
        return out


class NetD(nn.Module):
    """Conditional GAN discriminator that takes 100 x 100 images.

    Plus a condition (as another 'image' of shape (B, cond_features, 100, 100))
    and outputs a real/fake score in [0, 1].

    Args:
        n_conds (int): Number of conditional channels to pass in parallel.
        in_channels (int): Number of channels in real images (e.g. 3 for RGB).
        num_filters (list of int): Number of filters in each downsampling stage.
                                   E.g., [32, 64, 128, 256].
        out_channels (int): Typically 1 for final real/fake score (sigmoid).
    """

    def __init__(
        self,
        n_conds: int,
        in_channels: int = 1,
        num_filters: list[int] = [32, 64, 128, 256],  # noqa: B006
        out_channels: int = 1,
    ):
        super().__init__()
        # ========================================================
        # BLANK B3.D.init
        # ========================================================
        inc = in_channels + n_conds
        layers = []
        prev = inc
        for f in num_filters:
            layers.append(nn.Conv2d(prev, f, kernel_size=4, stride=2, padding=1))
            layers.append(nn.BatchNorm2d(f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            prev = f
        self.encoder = nn.Sequential(*layers)
        # After several strided convs spatial size will be small; use adaptive pool to 1x1
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        # Final conv to out_channels
        self.classifier = nn.Sequential(
            nn.Conv2d(prev, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Discriminator.

        Inputs:
            x: (B, in_channels, 100, 100) - e.g. real or generated image
            c: (B, cond_features, 100, 100) - condition image
        Output:
            out: (B, out_channels, 1, 1).
        """
        # ========================================================
        # BLANK B3.D.forward
        # ========================================================
        # Ensure condition has spatial dims matching x
        if c.ndim == 4 and c.shape[2] == 1 and c.shape[3] == 1:
            c = nn.functional.interpolate(c, size=(x.shape[2], x.shape[3]), mode='nearest')
        elif c.ndim == 3:
            c = c.unsqueeze(-1)
            c = nn.functional.interpolate(c, size=(x.shape[2], x.shape[3]), mode='nearest')
        else:
            if c.shape[2] != x.shape[2] or c.shape[3] != x.shape[3]:
                c = nn.functional.interpolate(c, size=(x.shape[2], x.shape[3]), mode='nearest')

        xc = th.cat([x, c], dim=1)
        h = self.encoder(xc)
        h = self.pool(h)
        out = self.classifier(h)
        return out


# Add functional evaluator adapter expected by evaluate_model when eval_mode='functional'
# Signature expected: sample(model, conditions_tensor, n_samples, latent_dim, design_shape, device)

def sample(model, conditions_tensor: th.Tensor, n_samples: int, latent_dim: int, design_shape: tuple[int, int], device: th.device) -> th.Tensor:
    """Loads local `generator.pth` checkpoint (saved by the training run) into the
    provided model instance (or class), generates n_samples per condition and
    returns a tensor of shape (num_conditions * n_samples, *design_shape).

    This adapter is used by the evaluation harness in functional mode.
    """
    # Instantiate model if a class was passed
    ModelClass = None
    if isinstance(model, type):
        ModelClass = model
        # infer n_conds from conditions_tensor shape
        n_conds = int(conditions_tensor.shape[-1])
        model = ModelClass(latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape)
    # Load checkpoint (expect 'generator' key)
    ckpt_path = os.path.join(os.getcwd(), "generator.pth")
    if not os.path.exists(ckpt_path):
        # sometimes the evaluator places files in parent directory; try that
        alt = os.path.join(os.getcwd(), "outputs", "generator.pth")
        if os.path.exists(alt):
            ckpt_path = alt
    ckpt = th.load(ckpt_path, map_location=device)
    if "generator" in ckpt:
        state = ckpt["generator"]
    else:
        state = ckpt
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # Prepare conditions: expect (num_conditions, n_conds)
    conds = conditions_tensor
    if conds.ndim == 1:
        conds = conds.unsqueeze(0)
    num_conditions = conds.shape[0]

    # Repeat conditions for n_samples and sample z
    conds_rep = conds.unsqueeze(1).repeat(1, n_samples, 1).reshape(-1, conds.shape[1])
    # reshape to (B, n_conds, 1,1)
    conds_rep = conds_rep.reshape(-1, conds.shape[1], 1, 1).to(device=device, dtype=th.float)

    z = th.randn((conds_rep.shape[0], latent_dim, 1, 1), device=device, dtype=th.float)
    with th.no_grad():
        gen = model(z, conds_rep)  # (B, out_ch, H, W)
    # Return designs as (B, H, W) or (B, out_ch, H, W) depending on evaluator
    # The eval harness expects (n, *design_shape)
    if gen.shape[1] == 1:
        gen = gen.squeeze(1)
    return gen


if __name__ == "__main__":
    args = tyro.cli(Args)

    problem = BUILTIN_PROBLEMS[args.problem_id]()
    problem.reset(seed=args.seed)

    design_shape = problem.design_space.shape
    n_conds = len(problem.conditions_keys)

    # Logging
    run_name = f"{args.problem_id}__{args.algo}__{args.seed}__{int(time.time())}"
    if args.track:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=vars(args), save_code=True, name=run_name)

    # Seeding
    th.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    th.backends.cudnn.deterministic = True

    os.makedirs("images", exist_ok=True)

    if th.backends.mps.is_available():
        device = th.device("mps")
    elif th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")

    # Loss function
    crit_adv = th.nn.BCELoss()

    # Initialize generator and discriminator
    net_g = NetG(latent_dim=args.latent_dim, n_conds=n_conds, design_shape=design_shape)
    net_d = NetD(n_conds)

    net_g.to(device)
    net_d.to(device)
    crit_adv.to(device)

    # Configure data loader
    training_ds = problem.dataset.with_format("torch", device=device)["train"]
    training_ds = th.utils.data.TensorDataset(
        training_ds["optimal_design"][:].flatten(1), *[training_ds[key][:] for key in problem.conditions_keys]
    )
    loader = th.utils.data.DataLoader(
        training_ds,
        batch_size=args.batch_size,
        shuffle=True,
    )

    # Optimizers
    opt_g = th.optim.Adam(net_g.parameters(), lr=args.lr_gen, betas=(args.b1, args.b2))
    opt_d = th.optim.Adam(net_d.parameters(), lr=args.lr_disc, betas=(args.b1, args.b2))

    @th.no_grad()
    def draw_batch(n_designs: int) -> tuple[th.Tensor, th.Tensor]:
        """Samples n_designs from the generator."""
        # Sample noise
        z = th.randn((n_designs, args.latent_dim, 1, 1), device=device, dtype=th.float)

        linspaces = [
            th.linspace(conds[:, i].min(), conds[:, i].max(), n_designs, device=device) for i in range(conds.shape[1])
        ]

        desired_conds = th.stack(linspaces, dim=1)
        gen_imgs = net_g(z, desired_conds.reshape(-1, conds.shape[1], 1, 1))
        return desired_conds, gen_imgs

    # ----------
    #  Training
    # ----------
    for epoch in tqdm.trange(args.n_epochs):
        for i, data in enumerate(loader):
            # THIS IS PROBLEM DEPENDENT
            designs = data[0]

            conds = th.stack((data[1:]), dim=1).reshape(-1, n_conds, 1, 1)

            # Adversarial ground truths
            valid = th.ones((designs.size(0), 1), requires_grad=False, device=device)
            fake = th.zeros((designs.size(0), 1), requires_grad=False, device=device)

            # -----------------
            #  Train Generator
            # min log(1 - D(G(z))) <==> max log(D(G(z)))
            # -----------------
            opt_g.zero_grad()

            # Sample noise as generator input
            z = th.randn((designs.size(0), args.latent_dim, 1, 1), device=device, dtype=th.float)

            # Generate a batch of images
            gen_designs = net_g(z, conds)

            # Loss measures generator's ability to fool the discriminator
            g_loss = crit_adv(net_d(gen_designs, conds)[:, 0, 0], valid)

            g_loss.backward()
            opt_g.step()

            # ---------------------
            #  Train Discriminator
            # max log(D(real)) + log(1 - D(G(z)))
            # ---------------------
            opt_d.zero_grad()

            # Measure discriminator's ability to classify real from generated samples
            real_loss = crit_adv(
                net_d(designs.reshape(-1, 1, design_shape[0], design_shape[1]), conds)[:, 0, 0], valid
            )
            fake_loss = crit_adv(net_d(gen_designs.detach(), conds)[:, 0, 0], fake)
            d_loss = (real_loss + fake_loss) / 2

            d_loss.backward()
            opt_d.step()

            # ----------
            #  Logging
            # ----------
            if args.track:
                batches_done = epoch * len(loader) + i
                wandb.log(
                    {
                        "d_loss": d_loss.item(),
                        "g_loss": g_loss.item(),
                        "epoch": epoch,
                        "batch": batches_done,
                    }
                )
                print(
                    f"[Epoch {epoch}/{args.n_epochs}] [Batch {i}/{len(loader)}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]"
                )

                # This saves a grid image of 25 generated designs every sample_interval
                if batches_done % args.sample_interval == 0:
                    # Extract 25 designs
                    desired_conds, designs = draw_batch(25)
                    fig, axes = plt.subplots(5, 5, figsize=(12, 12))

                    # Flatten axes for easy indexing
                    axes = axes.flatten()

                    # Plot each tensor as a scatter plot
                    for j, tensor in enumerate(designs):
                        img = tensor.cpu().numpy().reshape(design_shape[0], design_shape[1])  # Extract x and y coordinates
                        dc = desired_conds[j].cpu()
                        axes[j].imshow(img)  # Scatter plot
                        title = [(problem.conditions_keys[i], f"{dc[i]:.2f}") for i in range(n_conds)]
                        title_string = "\n ".join(f"{condition}: {value}" for condition, value in title)
                        axes[j].title.set_text(title_string)  # Set title
                        axes[j].set_xticks([])  # Hide x ticks
                        axes[j].set_yticks([])  # Hide y ticks

                    plt.tight_layout()
                    img_fname = f"images/{batches_done}.png"
                    plt.savefig(img_fname)
                    plt.close()
                    wandb.log({"designs": wandb.Image(img_fname)})

    # --------------
    #  Save models (B8 -- always preserved; the "generator" key and the
    #  ..._generator artifact name are cross-file contracts the eval relies on)
    # --------------
    if args.save_model:
        ckpt_gen = {
            "generator": net_g.state_dict(),
            "loss": g_loss.item(),
        }
        ckpt_disc = {
            "discriminator": net_d.state_dict(),
            "loss": d_loss.item(),
        }

        th.save(ckpt_gen, "generator.pth")
        th.save(ckpt_disc, "discriminator.pth")
        if args.track:
            artifact_gen = wandb.Artifact(f"{args.problem_id}_{args.algo}_generator", type="model")
            artifact_gen.add_file("generator.pth")
            artifact_disc = wandb.Artifact(f"{args.problem_id}_{args.algo}_discriminator", type="model")
            artifact_disc.add_file("discriminator.pth")

            wandb.log_artifact(artifact_gen, aliases=[f"seed_{args.seed}"])
            wandb.log_artifact(artifact_disc, aliases=[f"seed_{args.seed}"])

    if args.track:
        wandb.finish()


# Eval companions import ``Generator`` by name; keep this alias at module top level.
Generator = NetG
