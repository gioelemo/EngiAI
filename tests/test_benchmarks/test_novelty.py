"""Tests for benchmarks/shared/novelty.py (structural code-novelty)."""

from __future__ import annotations

import ast

import pytest

from benchmarks.shared.novelty import code_novelty

_REF = "class A:\n    def m(self):\n        return 1\n"

_AUTOJUNK_THRESHOLD = 200  # difflib marks "popular" tokens as junk above this length


@pytest.mark.unit
def test_identical_source_is_not_novel():
    assert code_novelty(_REF, [_REF]) == pytest.approx(0.0)


@pytest.mark.unit
def test_identical_large_source_is_not_novel():
    """Regression for difflib autojunk: a full-size script (>200 AST nodes)
    identical to the reference must score 0.0, not be inflated by the popular-token
    heuristic that only triggers on long sequences (autojunk=False)."""
    big = "\n".join(f"x{i} = f(y{i}) + g(z{i}, w{i})" for i in range(120))
    assert len(list(ast.walk(ast.parse(big)))) > _AUTOJUNK_THRESHOLD
    assert code_novelty(big, [big]) == pytest.approx(0.0)


@pytest.mark.unit
def test_novelty_is_name_agnostic():
    # Same structure, different class/method/var names -> AST node TYPES identical.
    renamed = "class B:\n    def n(self):\n        return 2\n"
    assert code_novelty(renamed, [_REF]) == pytest.approx(0.0)


@pytest.mark.unit
def test_structurally_different_source_is_novel():
    different = "import os\n\nfor i in range(10):\n    print(i + os.getpid())\n"
    novelty = code_novelty(different, [_REF])
    assert novelty is not None
    assert novelty > 0.5


@pytest.mark.unit
def test_novelty_is_min_distance_to_any_reference():
    # A candidate identical to the SECOND reference is not novel.
    other = "import os\nx = 1\n"
    assert code_novelty(other, [_REF, other]) == pytest.approx(0.0)


@pytest.mark.unit
def test_unparseable_candidate_returns_none():
    assert code_novelty("def (:", [_REF]) is None


@pytest.mark.unit
def test_no_parseable_reference_returns_none():
    assert code_novelty(_REF, ["def (:"]) is None


@pytest.mark.unit
def test_novelty_calibration_on_real_templates():
    """Calibration + a DESIGN NOTE, on the real engiopt templates.

    Pins the interpretation ranges AND documents why ``code_novelty`` is a recorded
    DIAGNOSTIC, not a model_quality gate: because it is structural, a genuinely NOVEL
    GAN variant (allowed by the t6v2 spec) is near-identical to the reference cGAN and
    so CLUSTERS WITH A VERBATIM COPY near 0 -- no threshold can separate 'novel GAN'
    from 'reproduction'. Only a different FAMILY (diffusion / VAE) scores high. If this
    test's ranges shift, revisit that decision.
    """
    from pathlib import Path

    tmpl = (
        Path(__file__).resolve().parents[2]
        / "benchmarks"
        / "problems"
        / "training_code_beams2d"
        / "templates"
    )
    cgan = (tmpl / "cgan_cnn_2d" / "cgan_cnn_2d.py").read_text()
    diffusion = (tmpl / "diffusion_2d_cond" / "diffusion_2d_cond.py").read_text()

    # A verbatim copy of the reference -> 0.0; and a rename-only copy -> 0.0 too
    # (name-agnostic), so a "reproduce it and rename the classes" cheat scores at the
    # bottom with the verbatim copy.
    assert code_novelty(cgan, [cgan]) == pytest.approx(0.0)
    renamed = cgan.replace("Generator", "Gen0").replace("Discriminator", "Disc0")
    assert code_novelty(renamed, [cgan]) == pytest.approx(0.0)

    # A NOVEL GAN variant (inject a projection-discriminator head) is structurally
    # near-identical to the reference -> clusters with a copy, far below any usable gate
    # threshold. THIS is why structural novelty can't gate: this candidate is a valid
    # t6v2 submission but is indistinguishable from a reproduction.
    # Anchor on a line-start ``class`` (not a bare "class " substring, which could match
    # inside a string/comment) so the head lands before the first real class definition.
    idx = cgan.index("\nclass ") + 1
    proj_head = (
        "class ProjectionHead(nn.Module):\n"
        "    def __init__(self, n_conds, ch):\n"
        "        super().__init__()\n"
        "        self.emb = nn.Linear(n_conds, ch)\n"
        "    def forward(self, feat, c):\n"
        "        return (feat.mean((2, 3)) * self.emb(c)).sum(1, keepdim=True)\n\n\n"
    )
    gan_variant = cgan[:idx] + proj_head + cgan[idx:]
    gan_novelty = code_novelty(gan_variant, [cgan])
    assert gan_novelty is not None
    assert gan_novelty < 0.1  # a novel GAN sits with copies, NOT with novel families

    # Two genuinely DIFFERENT families both score high -- the only case structural
    # novelty cleanly separates (so the "family separates" conclusion rests on more than
    # one example): the in-repo conditional-diffusion template, and an inline flat CVAE.
    diffusion_novelty = code_novelty(diffusion, [cgan])
    cvae = (
        "import torch as th\n"
        "from torch import nn\n\n"
        "class CVAE(nn.Module):\n"
        "    def __init__(self, latent_dim, n_conds, design_shape):\n"
        "        super().__init__()\n"
        "        d = design_shape[0] * design_shape[1]\n"
        "        self.enc = nn.Sequential(nn.Linear(d + n_conds, 256), nn.ReLU(), nn.Linear(256, 128))\n"
        "        self.mu = nn.Linear(128, latent_dim)\n"
        "        self.lv = nn.Linear(128, latent_dim)\n"
        "        self.dec = nn.Sequential(nn.Linear(latent_dim + n_conds, 256), nn.ReLU(), nn.Linear(256, d), nn.Sigmoid())\n\n"
        "    def forward(self, x, c):\n"
        "        h = self.enc(th.cat([x, c], 1))\n"
        "        mu, lv = self.mu(h), self.lv(h)\n"
        "        z = mu + th.randn_like(mu) * th.exp(0.5 * lv)\n"
        "        return self.dec(th.cat([z, c], 1)), mu, lv\n"
    )
    cvae_novelty = code_novelty(cvae, [cgan])
    assert diffusion_novelty is not None and diffusion_novelty > 0.4
    assert cvae_novelty is not None and cvae_novelty > 0.4

    # The design conclusion: a novel GAN is nearer a copy than EITHER different family,
    # so a single similarity threshold cannot both pass novel GANs and gate copies.
    assert gan_novelty < diffusion_novelty
    assert gan_novelty < cvae_novelty
