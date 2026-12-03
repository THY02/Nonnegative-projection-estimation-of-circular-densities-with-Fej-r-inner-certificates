# Adaptive Fejér Approximation for Nonnegative Circular Density Projection

Code, recorded simulation summaries, and table verification scripts accompanying:

> Hongyu Tang and Xinru Wang, *"Adaptive Fejér approximation for nonnegative circular density projection"*, submitted to *Statistics & Probability Letters*.

## Overview

In nonparametric circular density estimation, orthogonal $L^2$ projection onto nonnegative degree-$r$ trigonometric densities avoids both negative excursions of truncated Fourier estimators and the $O(D^{-1})$ shrinkage bias of direct Fejér smoothing, but solving the corresponding semidefinite programme (SDP) can be slow at higher degrees and does not link solver tolerance to statistical sampling variance.

This repository implements an **adaptive Fejér inner–outer projection** procedure:

1. **Fejér inner–outer bracketing:** For truncation degree $r$ and auxiliary grid degree $D \ge r$ on $L = 2D + 1$ equally spaced nodes, the nonnegative density cone is bracketed between a linear inner polytope $C_{r,D}$ of Fejér kernel mixtures and a linear outer node-constraint polytope $O_{r,D}$.
2. **Computable optimisation error bound and adaptive stopping:** Pairing inner and outer quadratic programmes with an outer dual lower bound and grid repair (shrinkage towards the uniform density) yields a computable upper bound $E_D$ on the squared $L^2$ optimisation error from exact projection. Doubling $D$ until $E_D \le \eta r / (\pi n)$ calibrates optimisation accuracy to the $O(r/n)$ statistical variance scale.

## Quick Verification

All seven quantitative tables reported in the main manuscript (Tables 1–2) and Supplementary Material (Tables S1–S5) are snapshotted in [`manuscript/spl_tables.tex`](manuscript/spl_tables.tex) and can be checked directly against the saved outputs in `results/` using only the Python 3 standard library:

```bash
python3 code/check_spl_tables.py
```

To verify file integrity across the repository:

```bash
shasum -a 256 -c SHA256SUMS.txt
# On Linux:
# sha256sum -c SHA256SUMS.txt
```

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── SHA256SUMS.txt
├── code/
│   ├── circular.py                      # Circular Fourier moments, Fejér multipliers, L2 CV score
│   ├── separated_degree.py              # Inner Fejér constraint matrix A_I
│   ├── certified_projection.py          # Inner–outer bracketing, dual bound, grid repair, adaptive doubling
│   ├── certified_experiment.py          # Circular density scenarios and exact analytical Fourier truth
│   ├── simulation.py                    # Core circular scenario definitions
│   ├── check_spl_tables.py              # Standard-library verifier for Main Tables 1–2 and Supp Tables S1–S5
│   ├── benchmark_spl_30rep.py           # 30-rep single-threaded timing benchmark (Table 2 & Table S5)
│   ├── spl_matched_fejer_40rep.py       # Matched 40-rep Direct Fejér evaluation across 6 scenarios (Table 1 & Table S2)
│   ├── fair_baselines.py                # 40-rep 6-scenario CV simulation: Adaptive Fejér, Grid repair, Numerical SDP
│   ├── v7_envelope_expansion.py         # 1,200-sample penalised K-fold CV with fold averaging (Table S1)
│   ├── v8_targeted_experiment.py        # 60-rep pooled comparison for Bimodal and Narrow (Table S3)
│   ├── diagnose_certificate_bounds.py   # D/r stopping ratio and direct-vs-dual-ball diagnostics (Table S4)
│   ├── precision_tradeoff.py            # Stopping tolerance sensitivity (eta in {0.02, 0.1, 0.5, 2})
│   ├── rational_boundary_check.py       # Exact rational-arithmetic verification on 12 boundary instances
│   ├── narrow_fair_sensitivity.py       # Expanded degree cap (r <= 24) sensitivity on Narrow
│   ├── weakness_independent_narrow.py   # Independent 20-rep narrow sensitivity check (r <= 24)
│   ├── pfister_cv_comparison.py         # Fixed-grid linear constraints comparison (D/r <= 16)
│   ├── pfister_narrow_extension.py      # Fixed-grid linear constraints extension on Narrow (D/r <= 64)
│   ├── verify_certified.py              # Independent numerical SDP cross-check of E_D
│   └── requirements.txt                 # Python package dependencies
├── manuscript/
│   └── spl_tables.tex                   # Verbatim LaTeX snapshot of Main Tables 1–2 and Supp Tables S1–S5
└── results/
    ├── spl_matched_40rep/               # Summary, trials, and manifest for Main Table 1 & Table S2
    ├── benchmark_spl_30rep/             # Summary, 360 runs, and manifest for Main Table 2 & Table S5
    ├── fair_baselines_20261104/         # 40-rep base trials and SDP diagnostic manifest
    ├── v7_envelope_expansion/           # Summary and manifest for Table S1
    ├── v8_targeted/                     # Summary, trials, and manifest for Table S3
    ├── certificate_bound_diagnostics/   # Summary, 480 cases, and manifest for Table S4
    ├── precision_tradeoff/              # Tolerance sensitivity outputs (Section S3 & S5)
    ├── narrow_fair_sensitivity/         # Expanded r <= 24 summary (Section S5)
    ├── weakness_independent_narrow/     # Independent narrow sensitivity summary (Section S5)
    ├── pfister_cv_comparison_v2/        # Fixed-grid comparison summary (Section S5)
    ├── pfister_narrow_extension/        # Fixed-grid narrow extension summary (Section S5)
    └── rational_boundary_check.json     # Exact rational verification output on 12 boundary cases (Section S3)
```

## Mapping from Manuscript Tables to Scripts and Saved Outputs

| Manuscript Table | Description | Script | Saved Output |
| :--- | :--- | :--- | :--- |
| **Table 1** (`tab:mise`) | 4-scenario 40-rep paired MISE comparison | `code/fair_baselines.py` + `code/spl_matched_fejer_40rep.py` | `results/spl_matched_40rep/summary.csv` |
| **Table 2** (`tab:time`) | 30-rep single-threaded timing benchmark (Adaptive Fejér vs cold/warm SDP) | `code/benchmark_spl_30rep.py` | `results/benchmark_spl_30rep/summary.csv`, `runs.csv` |
| **Table S1** (`tab:s1`) | 1,200-sample penalised CV fold-averaging MISE | `code/v7_envelope_expansion.py` | `results/v7_envelope_expansion/summary.csv` |
| **Table S2** (`tab:s2`) | Complete 6-scenario 40-rep paired MISE comparison | `code/fair_baselines.py` + `code/spl_matched_fejer_40rep.py` | `results/spl_matched_40rep/summary.csv` |
| **Table S3** (`tab:s3`) | 60-rep pooled comparison (Bimodal & Narrow) | `code/v8_targeted_experiment.py` | `results/v8_targeted/summary.csv` |
| **Table S4** (`tab:s4`) | Stopping degree ratio $D/r$ and direct vs dual-ball bound diagnostics | `code/diagnose_certificate_bounds.py` | `results/certificate_bound_diagnostics/summary.csv` |
| **Table S5** (`tab:s5`) | Detailed 30-rep build/overhead vs solver decomposition and residuals | `code/benchmark_spl_30rep.py` | `results/benchmark_spl_30rep/summary.csv`, `runs.csv` |

## Reproducing Experiments

Install dependencies in a clean virtual environment (Python 3.12+ recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

Run the standalone SPL benchmark and matched-sample scripts directly:

```bash
# 30-replication single-threaded timing benchmark (writes results/benchmark_spl_30rep/)
python3 code/benchmark_spl_30rep.py

# Matched 40-replication Direct Fejér evaluation and cross-check (writes results/spl_matched_40rep/)
python3 code/spl_matched_fejer_40rep.py

# Exact rational-arithmetic check on 12 boundary instances (writes results/rational_boundary_check.json)
python3 code/rational_boundary_check.py
```

*Notes on archival experiment scripts:* Larger legacy batch scripts (`fair_baselines.py`, `v7_envelope_expansion.py`, `v8_targeted_experiment.py`, `diagnose_certificate_bounds.py`, and sensitivity runners) are preserved verbatim from the original runs. By design, they refuse to overwrite existing directories in `results/` and record SHA-256 hashes of internal protocol notes in `started.json`; remove or rename the corresponding `results/` output folder (and omit protocol-hash lookups if running standalone) before re-executing them from scratch.

## Environment and Scope Notes

- **Timing environment:** Recorded timings in `results/benchmark_spl_30rep/manifest.json` were measured single-threaded (`threads=1`) on macOS ARM64 with Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1, CVXPY 1.9.4, and SCS 3.3.2 (`eps=5e-8`, `max_iters=30000`). Absolute timings will vary across hardware and solver versions.
- **Numerical verification scope:** Proposition 2 holds as an exact mathematical inequality. In `code/certified_projection.py`, quadratic subproblems are solved in IEEE double precision via SciPy's SLSQP with conservative $10^{-12}$ padding on $U_I, U_R, g, \delta$, rather than verified interval arithmetic; exact rational-arithmetic verification on 12 regenerated boundary instances is recorded in `results/rational_boundary_check.json`.

## License

This repository is released under the [MIT License](LICENSE).
