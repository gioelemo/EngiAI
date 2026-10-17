"""Conditional GAN for the target problem.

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

    problem_id: str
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
    """Conditional GAN generator that outputs design_shape images.

    From noise + condition.

    Args:
        latent_dim (int): Dimensionality of the noise (latent) vector.
        n_conds (int): Number of conditional features (channels)
                             that will be given as (B, cond_features, 1, 1).
        num_filters (list of int): Number of filters in each upsampling stage.
                                   E.g., [256, 128, 64, 32].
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
        # Implement a ConvTranspose-based generator that starts from (latent_dim + n_conds, 1, 1)
        # and upsamples to the target design_shape. We'll build a stack of ConvTranspose2d
        # blocks and finally interpolate/crop to exactly design_shape.
        self.latent_dim = latent_dim
        self.n_conds = n_conds
        self.out_channels = out_channels
        self.design_shape = design_shape

        in_ch = latent_dim + n_conds
        f0, f1, f2, f3 = num_filters

        # Build a sequence of ConvTranspose2d blocks. Start from 1x1 and progressively upsample
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_ch, f0, kernel_size=4, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(f0),
            nn.ReLU(True),

            nn.ConvTranspose2d(f0, f1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f1),
            nn.ReLU(True),

            nn.ConvTranspose2d(f1, f2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ReLU(True),

            nn.ConvTranspose2d(f2, f3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(f3),
            nn.ReLU(True),

            # extra upsamples to reach a spatial size >= most design shapes
            nn.ConvTranspose2d(f3, max(f3 // 2, 8), kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(max(f3 // 2, 8)),
            nn.ReLU(True),

            nn.ConvTranspose2d(max(f3 // 2, 8), max(f3 // 4, 4), kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(max(f3 // 4, 4)),
            nn.ReLU(True),

            # project to out_channels
            nn.Conv2d(max(f3 // 4, 4), out_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Generator.

        Inputs:
            z: (B, z_dim, 1, 1).
            c: (B, cond_features, 1, 1).
        Output:
            out: (B, out_channels, H, W) where (H,W) == design_shape.
        """
        # ========================================================
        # BLANK B3.G.forward
        # ========================================================
        # Concatenate latent and condition along channel dim, then run through convtranspose blocks.
        x = th.cat([z, c], dim=1)
        out = self.net(x)
        # Resize to the requested design_shape exactly
        target_h, target_w = self.design_shape
        out = nn.functional.interpolate(out, size=(target_h, target_w), mode='bilinear', align_corners=False)
        # Ensure shape
        out = out.reshape(out.shape[0], self.out_channels, target_h, target_w)
        return out


class NetD(nn.Module):
    """Conditional GAN discriminator that takes design_shape images.

    Plus a condition (as another 'image' of shape (B, cond_features, H, W))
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
        self.n_conds = n_conds
        self.in_channels = in_channels
        self.out_channels = out_channels
        base_ch = in_channels + n_conds
        f0, f1, f2, f3 = num_filters

        # Build a sequence of Conv2d downsampling blocks.
        layers = []
        layers.append(nn.Conv2d(base_ch, f0, kernel_size=4, stride=2, padding=1, bias=False))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        layers.append(nn.Conv2d(f0, f1, kernel_size=4, stride=2, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(f1))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        layers.append(nn.Conv2d(f1, f2, kernel_size=4, stride=2, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(f2))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        layers.append(nn.Conv2d(f2, f3, kernel_size=4, stride=2, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(f3))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        # additional reductions
        layers.append(nn.Conv2d(f3, f3 * 2, kernel_size=4, stride=2, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(f3 * 2))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        layers.append(nn.Conv2d(f3 * 2, f3 * 4, kernel_size=4, stride=2, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(f3 * 4))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.features = nn.Sequential(*layers)
        # global pool to guarantee 1x1 spatial size, then classifier
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Conv2d(f3 * 4, out_channels, kernel_size=1, bias=True), nn.Sigmoid())

    def forward(self, x: th.Tensor, c: th.Tensor) -> th.Tensor:
        """Forward pass for the Discriminator.

        Inputs:
            x: (B, in_channels, H, W) - e.g. real or generated image
            c: (B, cond_features, H, W) - condition image
        Output:
            out: (B, out_channels, 1, 1).
        """
        # ========================================================
        # BLANK B3.D.forward
        # ========================================================
        # Accept c either as (B, n_conds, 1, 1) or (B, n_conds, H, W). If spatial is 1x1 expand.
        if c.ndim == 4 and c.shape[2] == 1 and c.shape[3] == 1:
            # expand to match x spatial dims
            c_img = c.expand(-1, -1, x.shape[2], x.shape[3])
        else:
            c_img = c
        xc = th.cat([x, c_img], dim=1)
        h = self.features(xc)
        h = self.global_pool(h)
        out = self.classifier(h)
        return out


# Functional evaluation adapter required by evaluate_model when eval_mode='functional'
def sample(model, conditions_tensor: th.Tensor, n_samples: int, latent_dim: int, design_shape: tuple[int,int], device: th.device) -> th.Tensor:
    """Generate designs for given conditions using the candidate NetG implementation.

    The evaluate_model functional track will import this function. It should return a
    tensor of shape (n_samples, *design_shape) (no channel dim for single-channel designs).
    """
    # Ensure conditions_tensor is (n_samples, n_conds)
    if conditions_tensor.ndim == 1:
        conditions = conditions_tensor.unsqueeze(0).repeat(n_samples, 1)
    elif conditions_tensor.shape[0] != n_samples:
        # If provided fewer/more condition rows, trim or repeat to match n_samples
        if conditions_tensor.shape[0] < n_samples:
            repetitions = (n_samples + conditions_tensor.shape[0] - 1) // conditions_tensor.shape[0]
            conditions = conditions_tensor.repeat(repetitions, 1)[:n_samples]
        else:
            conditions = conditions_tensor[:n_samples]
    else:
        conditions = conditions_tensor

    n_conds = conditions.shape[1]

    net = NetG(latent_dim=latent_dim, n_conds=n_conds, design_shape=design_shape)
    net.to(device)

    # Try to load checkpoint from local file 'generator.pth' if present
    if os.path.exists("generator.pth"):
        ckpt = th.load("generator.pth", map_location=device)
        if isinstance(ckpt, dict) and "generator" in ckpt:
            state = ckpt["generator"]
        else:
            state = ckpt
        # Attempt to load, allowing missing keys if naming differs
        try:
            net.load_state_dict(state)
        except Exception:
            # try stripping a leading 'net.' prefix from keys
            state2 = {k.replace("net.", ""): v for k, v in state.items()}
            net.load_state_dict(state2, strict=False)

    net.eval()
    with th.no_grad():
        z = th.randn((n_samples, latent_dim, 1, 1), device=device, dtype=th.float)
        conds = conditions.to(device=device, dtype=th.float).reshape(n_samples, n_conds, 1, 1)
        out = net(z, conds)
        # If single-channel output, squeeze channel dimension for evaluate_model's expected shape
        if out.ndim == 4 and out.shape[1] == 1:
            out = out.squeeze(1)
    return out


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
