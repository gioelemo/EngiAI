"""
AHP (Analytic Hierarchy Process) computation for training-code composite weights.

Constructs a pairwise comparison matrix for the 6 training-code outcome
dimensions of the composite score S_tc (Eq. A5), computes the priority vector
(weights) via the principal eigenvector method, and checks consistency
(CR < 0.10).

The composite is
    S_tc = 0.55 q + 0.15 c + 0.10 j + 0.10 d + 0.05 s + 0.05 l
where
    q = model_quality   (graded design quality of the model the agent produced)
    c = code_quality    (static validator: structural contracts + forward pass)
    j = job_completion   (the full training job reached completion on the cluster)
    d = dry_run          (one-epoch local execution of the authored script succeeded)
    s = syntax           (the authored script parses)
    l = slurm_accepted   (the submission script passed ``sbatch --test-only``)

This mirrors ``ahp_design_weights.py`` (which justifies the design-quality
sub-weights). It is a standalone justification artifact: it shows that a set of
defensible pairwise judgments recovers the operational weights with acceptable
consistency; it is not part of the scoring pipeline.

Reference: Saaty, T.L. (1980). The Analytic Hierarchy Process.
"""

import numpy as np

CR_THRESHOLD = 0.10

# --- Dimension names (order matches Eq. A5) ---
metrics = ["ModelQual", "CodeQual", "JobComp", "DryRun", "Syntax", "SLURM"]

# --- Pairwise comparison matrix (Saaty 1-9 scale) ---
# Entry (i,j) = how much more important dimension i is over dimension j
# 1 = equal, 3 = moderate, 5 = strong, 7 = very strong, 9 = extreme
# Reciprocals are automatic: A[j,i] = 1/A[i,j]
#
# Rationale for judgments:
#   - Model quality is the design-quality signal and the benchmark's whole point
#     (does the authored model produce good designs); it is the graded term.
#   - Code quality (structural contracts + forward-pass check) is a rich means to
#     that end, more informative than the binary operational gates.
#   - Job completion and dry run are binary liveness gates (a full cluster run and
#     a one-epoch local run); equally important to each other.
#   - Syntax and SLURM acceptance are trivial precondition checks (parses / passes
#     sbatch --test-only); equally important and least critical overall.

# fmt: off
A = np.array([
    #     ModelQ  CodeQ  JobC   DryR   Syn    SLURM
    [  1,     4,     5,     5,     9,     9  ],   # ModelQual
    [  1/4,   1,     2,     2,     3,     3  ],   # CodeQual
    [  1/5,   1/2,   1,     1,     2,     2  ],   # JobComp
    [  1/5,   1/2,   1,     1,     2,     2  ],   # DryRun
    [  1/9,   1/3,   1/2,   1/2,   1,     1  ],   # Syntax
    [  1/9,   1/3,   1/2,   1/2,   1,     1  ],   # SLURM
], dtype=float)
# fmt: on

n = len(metrics)

# --- Compute weights via eigenvector method ---
eigenvalues, eigenvectors = np.linalg.eig(A)
# Principal eigenvalue = largest real eigenvalue
lambda_max_idx = np.argmax(np.real(eigenvalues))
lambda_max = np.real(eigenvalues[lambda_max_idx])
# Corresponding eigenvector (normalized to sum to 1)
w = np.real(eigenvectors[:, lambda_max_idx])
w = w / w.sum()

# --- Consistency check ---
# Random Index (RI) values for n=1..10 (Saaty, 1980)
RI_table = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}
CI = (lambda_max - n) / (n - 1)
CR = CI / RI_table[n]

# --- Also compute weights via geometric mean method (for comparison) ---
geo_means = np.prod(A, axis=1) ** (1.0 / n)
w_geo = geo_means / geo_means.sum()

# --- Print results ---
print("=" * 68)
print("AHP Analysis: Training-Code Composite Weights (Eq. A5)")
print("=" * 68)

print("\nPairwise Comparison Matrix:")
header = f"{'':>10s}" + "".join(f"{m:>10s}" for m in metrics)
print(header)
for i, m in enumerate(metrics):
    row = f"{m:>10s}" + "".join(f"{A[i, j]:10.2f}" for j in range(n))
    print(row)

print(f"\nPrincipal eigenvalue (λ_max): {lambda_max:.4f}")
print(f"Consistency Index (CI):       {CI:.4f}")
print(f"Random Index (RI, n={n}):      {RI_table[n]:.2f}")
print(
    f"Consistency Ratio (CR):       {CR:.4f}  "
    f"{'✓ < 0.10 (consistent)' if CR < CR_THRESHOLD else '✗ ≥ 0.10 (inconsistent!)'}"
)

print("\n" + "-" * 68)
print(
    f"{'Dimension':<12s} {'AHP (eigvec)':>14s} {'AHP (geomean)':>14s} {'Current':>10s}"
)
print("-" * 68)

# Operational weights from the training-code scorer (Eq. A5).
current = [0.55, 0.15, 0.10, 0.10, 0.05, 0.05]
for i, m in enumerate(metrics):
    print(f"{m:<12s} {w[i]:>14.4f} {w_geo[i]:>14.4f} {current[i]:>10.2f}")

print("-" * 68)
print(f"{'Sum':<12s} {w.sum():>14.4f} {w_geo.sum():>14.4f} {sum(current):>10.2f}")

print("\n" + "=" * 68)
print("Rounded AHP weights (to 2 decimal places, normalized):")
w_rounded = np.round(w, 2)
# Adjust largest weight to ensure sum = 1.00
w_rounded[np.argmax(w)] += 1.00 - w_rounded.sum()
for i, m in enumerate(metrics):
    diff = w_rounded[i] - current[i]
    print(
        f"  {m:<12s} {w_rounded[i]:.2f}  (current: {current[i]:.2f}, Δ = {diff:+.2f})"
    )
print(f"  Sum = {w_rounded.sum():.2f}")

print("\nPairwise comparison rationale:")
rationale = [
    (
        "ModelQ vs CodeQ",
        "Model quality is the graded design-quality signal and the benchmark's aim; code quality is a means to it → model quality strongly preferred (5→4)",
    ),
    (
        "ModelQ vs JobC",
        "Model quality is the outcome; job completion is a prerequisite gate → model quality strongly preferred (5)",
    ),
    (
        "ModelQ vs DryR",
        "Model quality is the outcome; the local dry run is an operational precondition → model quality strongly preferred (5)",
    ),
    (
        "ModelQ vs Syn",
        "Syntax (the script parses) is a trivial precondition → model quality extremely preferred (9)",
    ),
    (
        "ModelQ vs SLURM",
        "SLURM acceptance (sbatch --test-only) is a trivial submission check → model quality extremely preferred (9)",
    ),
    (
        "CodeQ vs JobC",
        "Code quality (structural contracts + forward pass) is a richer signal than a binary job-completion gate → code quality moderately preferred (2)",
    ),
    (
        "CodeQ vs DryR",
        "Code quality is more informative than the binary dry-run pass/fail → code quality moderately preferred (2)",
    ),
    (
        "CodeQ vs Syn",
        "Code quality subsumes and exceeds a bare syntax check → code quality moderately-to-strongly preferred (3)",
    ),
    (
        "CodeQ vs SLURM",
        "Code quality is more informative than a submission-script check → code quality moderately-to-strongly preferred (3)",
    ),
    (
        "JobC vs DryR",
        "Full cluster completion and a one-epoch local run are both binary liveness gates → equal importance (1)",
    ),
    (
        "JobC vs Syn",
        "A completed training job is a stronger signal than the script merely parsing → job completion moderately preferred (2)",
    ),
    (
        "JobC vs SLURM",
        "Job completion outranks a submission-script check → job completion moderately preferred (2)",
    ),
    (
        "DryR vs Syn",
        "The dry run actually executes an epoch, more than syntax parsing → dry run moderately preferred (2)",
    ),
    (
        "DryR vs SLURM",
        "Executing an epoch outranks passing sbatch --test-only → dry run moderately preferred (2)",
    ),
    (
        "Syn vs SLURM",
        "Both are trivial precondition checks (parse / submission-accepted) → equal importance (1)",
    ),
]
for pair, reason in rationale:
    print(f"  {pair:<18s}: {reason}")
