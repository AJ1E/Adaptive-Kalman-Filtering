# Adaptive-Kalman-Filtering

A PyTorch implementation of an adaptive Kalman filter whose noise covariances $`(Q_k, R_k)`$ are produced by a small neural network trained only on the innovation likelihood (no ground-truth states), with reproducible comparisons against classical adaptive filters on the Lorenz-63 system and 21-state GNSS/INS navigation.

[![CI](https://github.com/AJ1E/Adaptive-Kalman-Filtering/actions/workflows/ci.yml/badge.svg)](https://github.com/AJ1E/Adaptive-Kalman-Filtering/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**English** | [简体中文](README_CN.md)

<p align="center">
  <img src="assets/figures/fig2_hero_overview.png" alt="Four-panel summary: (a) 3D Lorenz-63 tracking, (b) unit-noise ARMSE across online and offline methods, (c) online diagonal covariance ALE convergence, and (d) 3D position error on i2Nav-WHU D3 during a 56 s GNSS outage" width="100%">
</p>

*Overview Figure (`fig2_hero_overview`): (a) Lorenz-63 tracking by online M4; (b) unit-noise Euclidean ARMSE (mean ± 95% CI, 5 seeds) separated into online ($`T=2000`$) and offline ($`T=100`$) regimes; (c) online diagonal covariance identification error (ALE); (d) 3D position error on i2Nav-WHU D3 during a 56 s GNSS outage (5 m receiver uncertainty gate).*

## Overview

Standard Kalman filters [1] require known process and measurement noise covariances $`(Q, R)`$. In nonlinear state estimation and sensor fusion, these noise statistics are often unknown, time-varying, or miscalibrated.

**Adaptive-Kalman-Filtering (`akf`)** implements unsupervised noise-covariance estimation via differentiable Kalman filtering alongside classical adaptive baselines. **Neural-MLE AKF** is the unsupervised covariance-learning implementation developed in this repository; classical adaptive baselines are re-implementations of VBAKF [7] and exploratory coordinate-descent MLE [10], plus documented approximations of SHAKF [3], IAKF [5], and VBRAKF. Training, validation checkpointing, and online adaptation use **no ground-truth state labels $`x_k`$**, optimizing only a Gaussian innovation negative log-likelihood surrogate across two domains:

1. **3D Chaotic Lorenz-63 Attractor [2]** — unit-noise benchmark across 14 distinct methods (16 online/offline configurations, 5 seeds), a 5×5 multi-decade noise grid ($`r^2, q^2 \in [10^{-3}, 10]`$), NEES/NIS consistency diagnostics, and architecture/compute scaling studies.
2. **21-State Loosely-Coupled GNSS/INS Navigation [11]** — WGS-84 strapdown mechanization, closed-loop Error-State Kalman Filter (ESKF), causal zero-truth coarse alignment, a zero-download synthetic outage benchmark, and evaluation on public i2Nav-WHU vehicle datasets.

### Results at a Glance

- **Lorenz-63 unit noise ($`q^2 = r^2 = 1`$)**: Online M4 variants stay within **0.4%** of the Oracle IEKF and **0.8%** of the Oracle UKF [6] (1.3537 vs. 1.3547 / 1.3490 Euclidean ARMSE), reducing covariance error from $`\mathrm{ALE}_0 = 0.60`$ to $`\mathrm{ALE}(Q) = 0.038`$ and $`\mathrm{ALE}(R) = 0.0085`$.
- **5×5 multi-decade noise grid ($`10^{-3}`$ to $`10`$)**: M4 Stabilized (`LogDiag+Adam`, Joseph) completes all 25 cells × 5 seeds with **0/125 failures** and a **1.09× median ARMSE ratio** to the Joseph-form Oracle IEKF (mean 1.68×; worst high-$`q^2`$/low-$`r^2`$ corner: 3.4–10.2×).
- **21-state GNSS/INS outages**: On public i2Nav-WHU D2 and D3 (56 s outage), Neural-AKF M4 (21d) reaches **1.07 m** and **5.14 m** 3D position RMSE, close to nominal `KF(Ref)` (**1.02 m** / **4.52 m**) while mis-specified `KF(Mis)` diverges to **69.1 m** / **3641 m**.

### Key Scope & Evaluation Caveats

- The stabilized multi-decade variant (`log_diag`) restricts $`(Q_k, R_k)`$ to diagonal matrices; full-matrix estimation is provided by `cholesky`.
- In the unit-noise benchmark, offline M1–M3 and M4 Stabilized start at $`Q_0 = R_0 = I`$ (which coincides with the true covariances); only M4 Canonical ($`0.25 I`$ start) and the 5×5 grid test identification from mis-specified starts.
- The 21-state navigation classical baselines (`PICDAKF`, `VBAKF`, `SHAKF`) are direct ports of the Lorenz algorithms using default hyperparameters rather than navigation-tuned implementations (see [docs/limitations.md](docs/limitations.md)).

## Key Features

- **Unified M1–M4 Unsupervised Engine (`akf.training.NeuralAKFTrainer`)**: Supports offline sequence-level (M1), offline step-level (M2), offline windowed TBPTT (M3), and single-pass causal online adaptation (M4) without ground-truth states.
- **Positive-Definite Covariance Parameterizations (`akf.models.CovarianceActor`)**: Full Cholesky ($`L L^\top`$ with Softplus diagonal), squared/direct diagonal ablations, and bounded log-diagonal ($`\exp(L_{\max}\tanh(u/L_{\max}))`$) heads.
- **Differentiable Kalman Primitives (`akf.filters.kalman`)**: Single-Cholesky gain and likelihood reuse, standard vs. Joseph covariance updates, consistent right-solve diagnostics, and strict non-SPD innovation rejection (`NaN` guard).
- **Classical Adaptive Baselines**: Oracle IEKF/UKF [6], VBAKF [7], exploratory coordinate-descent MLE (`SCDAKF`, `PSCDAKF`, `ICDAKF`, `PICDAKF`) [10], and transparently labelled approximations (`SHAKF` [3], `IAKF` [5], `VBRAKF`).
- **21-State GNSS/INS Suite (`akf.systems.navigation`)**: Strapdown INS + ESKF supporting `driving_18d` IMU noise mapping and `direct_21d` state-space adaptation, plus a self-contained synthetic 20 s outage benchmark.
- **Standalone Reproducibility**: `scripts/generate_figures.py` regenerates the quantitative figures (Figs. 2–8) directly from `results/metrics/` on standard CPU hardware; `assets/figures/fig1_architecture.typ` provides the editable Typst schematic source.

## Methodology

<p align="center">
  <img src="assets/figures/fig1_architecture.png" alt="Vector architecture diagram showing three stages: (1) Neural Covariance Actor outputting Q_k and R_k, (2) Differentiable Kalman Recursion computing innovation e_k and covariance S_k, and (3) Unsupervised Gaussian NLL Surrogate updating actor weights via TBPTT without ground-truth states" width="100%">
</p>

A lightweight MLP covariance actor $`\mathcal{F}_\theta : z_k \mapsto (Q_k, R_k)`$` (or `$`z_{1:T} \mapsto (Q, R)`$` in M1) outputs positive-definite noise covariances into a differentiable Kalman recursion. Parameters `$\theta$` are updated by minimizing the Gaussian innovation negative log-likelihood surrogate over a window `$\mathcal{W}$:

$$\mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\sum_{k \in \mathcal{W}} \frac{1}{2}\left(m\ln(2\pi) + \ln|S_k^{(i)}| + (e_k^{(i)})^\top (S_k^{(i)})^{-1} e_k^{(i)}\right),$$

where $`e_k = z_k - H_k \hat{x}_k^-`$ and $`S_k = H_k P_k^- H_k^\top + R_k`$. Full derivations, exact parameter-count formulas, and 21-state GNSS/INS equations are provided in [docs/methodology.md](docs/methodology.md).

## Experimental Results

### 1. Lorenz-63 Unit-Noise Benchmark ($`q^2 = r^2 = 1.0`$, 5 Seeds, `float64`)

Selected key configurations (one method per row; full 16-configuration table including offline M1–M3 and SCDAKF/ICDAKF/VBRAKF is in [docs/results.md](docs/results.md)):

| Regime | Method | Euclidean ARMSE (Mean ± SD) | 95% CI (Student-$`t`$) | Comp. ARMSE | Final $`\mathrm{ALE}(Q)`$ | Final $`\mathrm{ALE}(R)`$ |
|---|---|---:|---:|---:|---:|---:|
| Online ($`T=2000`$) | Oracle UKF [6] | 1.3490 ± 0.0013 | [1.3473, 1.3507] | 0.7788 | 0.0000 | 0.0000 |
| Online ($`T=2000`$) | Oracle IEKF | 1.3547 ± 0.0011 | [1.3534, 1.3560] | 0.7821 | 0.0000 | 0.0000 |
| Online ($`T=2000`$) | M4 Canonical (Cholesky+SGD) † | **1.3537 ± 0.0015** | [1.3518, 1.3556] | **0.7816** | **0.0380** | **0.0085** |
| Online ($`T=2000`$) | M4 Stabilized (LogDiag+Adam) † | 1.3591 ± 0.0063 | [1.3513, 1.3669] | 0.7847 | 0.0391 | 0.0292 |
| Online ($`T=2000`$) | PSCDAKF [10] | 1.4450 ± 0.0065 | [1.4370, 1.4530] | 0.8343 | 0.1271 | 0.1250 |
| Online ($`T=2000`$) | PICDAKF [10] | 1.5881 ± 0.0087 | [1.5774, 1.5989] | 0.9169 | 0.3981 | 0.4279 |
| Online ($`T=2000`$) | VBAKF [7] | 1.6581 ± 0.0012 | [1.6566, 1.6596] | 0.9573 | — | 1.3097 |
| Online ($`T=2000`$) | SHAKF (approx.) [3] | 3.3466 ± 0.1040 | [3.2175, 3.4757] | 1.9322 | 0.7593 | 0.6102 |

*Bold = best non-oracle result per column; † = Neural-MLE AKF method in this repo. `Oracle IEKF` denotes the known-noise pseudo-linearized Kalman reference (`linearization="pseudo"`, matching the transition matrix of the learned filter without an iterative measurement loop; full analytic Jacobian propagation is also available in `akf.systems.lorenz`). ARMSE is the time-averaged RMSE; ALE is the diagonal base-10 average log variance error (definitions in [docs/implementation_notes.md](docs/implementation_notes.md)).*
*Initialization note: Offline M1–M3 and online M4 Stabilized are initialized at $`Q_0 = R_0 = I`$, which coincides with the true covariances here. Only M4 Canonical (initialized at $`0.25 I`$, $`\mathrm{ALE}_0 = 0.60`$) tests identification from a mis-specified start in this table; the 5×5 grid (§2) evaluates mis-specified starts across all variants.*

### 2. 5×5 Multi-Decade Noise Grid & Statistical Consistency

<p align="center">
  <img src="assets/figures/fig5_noise_grid_heatmaps.png" alt="Four-panel 5x5 noise grid heatmaps comparing Oracle IEKF reference ARMSE against relative ratios for M4 Canonical, M4 Stabilized, and PICDAKF with a shared log colorbar" width="100%">
</p>

Across 25 cells × 5 seeds (0/125 failures per method), M4 Stabilized (`LogDiag+Adam`, Joseph) reaches a median ARMSE ratio of **1.09×** (mean 1.68×) relative to the Joseph-form Oracle IEKF, versus **1.39×** for M4 Canonical, **1.54×** for PICDAKF [10], and **1.70×** for VBAKF [7] (full table in [docs/results.md](docs/results.md)). The high-$`q^2`$/low-$`r^2`$ corner remains difficult for all adaptive methods (M4 Stabilized: 3.4–10.2×).

After an initial ~10 s adaptation transient at unit noise, M4 NEES and NIS trajectories settle inside the nominal 95% $`\chi^2`$ diagnostic band (overall step coverage **78.1% NEES / 77.6% NIS** for M4 vs. **94.2% NEES / 94.5% NIS** for Oracle IEKF; see `fig4_nees_nis_consistency` below).

<details>
<summary>View State Tracking, NEES/NIS Consistency, Training Convergence & Architecture/Compute Figures</summary>

<p align="center">
  <img src="assets/figures/fig3_lorenz_states_and_error.png" alt="Lorenz-63 state tracking for x1, x2, x3 and x1 error versus model 2-sigma and Monte Carlo empirical spread" width="96%">
</p>
<p align="center">
  <img src="assets/figures/fig4_nees_nis_consistency.png" alt="Average NEES, average NIS, innovation whiteness ACF, and 2D trajectory with 95% covariance error ellipses" width="96%">
</p>
<p align="center">
  <img src="assets/figures/fig6_m1_m4_and_training.png" alt="Offline validation NLL for M1-M3, online M4 Q and R variance convergence from 0.25I, and cumulative ARMSE" width="96%">
</p>
<p align="center">
  <img src="assets/figures/fig7_architecture_and_efficiency.png" alt="Hidden-layer architecture sensitivity across 8 MLP sizes and CPU multi-process vs RTX 5080 GPU throughput for T=500" width="96%">
</p>

</details>

### 3. 21-State Loosely-Coupled GNSS/INS Navigation

<p align="center">
  <img src="assets/figures/fig8_gnss_ins_navigation.png" alt="Three-panel GNSS/INS navigation evaluation: (a) i2Nav-WHU D3 3D position error across a 56 s outage, (b) synthetic 120 s benchmark Cleveland dot plot, and (c) paired D2 and D3 RMSE comparison" width="100%">
</p>

| Benchmark (3D Position RMSE) | INS-only | KF(Ref) | KF(Mis) | Neural-AKF M4 (21d) † | Neural-AKF M4 (18d) † | PICDAKF (port) | VBAKF (port) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Synthetic (120 s, 20 s outage) | 93.02 m | 0.48 m | 487.12 m | **0.39 m** | 0.51 m | 8.54 m | 11.91 m |
| i2Nav-WHU D2 (353 s, multi-outage) [11] | — | 1.02 m | 69.12 m | **1.07 m** | 1.57 m | 28.21 m | 32.86 m |
| i2Nav-WHU D3 (736 s, 56 s outage, 5 m gate) [11] | — | 4.52 m | 3641.05 m | **5.14 m** | 12.76 m | 92.05 m | 185.32 m |

*Bold = best adaptive result per row (excluding `KF(Ref)`); † = Neural-MLE AKF. `KF(Ref)` is the ESKF with nominal IMU/GNSS noise specifications; `KF(Mis)` uses mis-specified noise covariances. Each navigation benchmark is a single deterministic run. On D3, post-outage fixes exceeding the 5 m receiver uncertainty gate are rejected for ~20 s after signal recapture. Per-axis position, velocity, and yaw errors (including SHAKF) are reported in [docs/results.md](docs/results.md).*

## Quick Start

Run the self-contained CPU Lorenz-63 demo (~5 seconds, no external data):

```bash
git clone https://github.com/AJ1E/Adaptive-Kalman-Filtering.git
cd Adaptive-Kalman-Filtering
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
python examples/quickstart_lorenz.py
```

Or run the zero-download 21-state synthetic GNSS/INS outage benchmark (~8 seconds on CPU):

```bash
python experiments/navigation/run_synthetic_gins.py
```

## Installation

- **Requirements**: Python 3.10+, PyTorch 2.1+, NumPy 1.24+, SciPy 1.11+, PyYAML, Matplotlib, Pandas.
- **CPU-first recommendation**: For $`3\times 3`$ sequential Kalman recursions, multi-process CPU execution (`torch.set_num_threads(1)`) avoids per-step CUDA kernel launch latency and reaches **6.04×** higher throughput than single-stream GPU execution (`12.39 s` vs. `74.81 s` on 12 tasks, $`T=500`$; batched multi-trajectory GPU execution was not evaluated — see [docs/implementation_notes.md](docs/implementation_notes.md)).
- **Editable install with test/lint tools**:
  ```bash
  pip install -e ".[dev]"
  pytest -v
  ```
- **Conda environment**: `conda env create -f environment.yml && conda activate akf`

## Reproducing Experiments

```bash
# 1. Lorenz-63 unit-noise 5-seed benchmark (16 configs: offline M1-M3 + online M4 + classical baselines)
python experiments/lorenz/run_unit_noise.py --workers 5 --out-dir results/metrics

# 2. Lorenz-63 5x5 multi-decade noise grid (25 cells x 5 seeds)
python experiments/lorenz/run_noise_grid.py --workers 8 --out-dir results/metrics

# 3. Architecture sensitivity ablation & CPU vs. GPU compute benchmark (T=500)
python experiments/lorenz/run_arch_and_bench.py --workers 6 --out-dir results/metrics

# 4. Public i2Nav-WHU GNSS/INS vehicle datasets (D2 & D3, ~45 MB download with SHA-256 check)
python scripts/download_i2nav_data.py --out-dir data/raw/i2nav --subset d2_d3
python experiments/navigation/run_i2nav_gins.py --data-dir data/raw/i2nav --datasets D2 D3

# 5. Regenerate quantitative figures (Figs. 2-8) directly from results/metrics/
python scripts/generate_figures.py --metrics-dir results/metrics --out-dir outputs/figures
```

## Documentation Index

| Document | Contents |
|---|---|
| [docs/methodology.md](docs/methodology.md) | State-space formulation, Gaussian NLL surrogate, SPD heads, M1–M4 modes, 21-state ESKF |
| [docs/experiments.md](docs/experiments.md) | Exact seeds, horizons, discretization choices, and reproduction CLI commands |
| [docs/results.md](docs/results.md) | Full 16-config Lorenz table, 5×5 grid stats, architecture ablation, per-axis GNSS/INS, compute scaling |
| [docs/implementation_notes.md](docs/implementation_notes.md) | RMSE/ARMSE/ALE definitions, low-noise stability analysis, CPU vs. GPU scaling, baseline provenance |
| [docs/data_preparation.md](docs/data_preparation.md) | Self-contained generators and public i2Nav-WHU dataset download/schemas |
| [docs/limitations.md](docs/limitations.md) | Low-noise corners, 0-hidden instability, pseudo-likelihood, shared-actor NEES, untuned nav ports |

## Repository Structure

```text
Adaptive-Kalman-Filtering/
├── configs/                # YAML experiment & dataset configurations
├── src/akf/
│   ├── models/             # CovarianceActor & SPD parameterizations (Cholesky, log_diag, diag)
│   ├── filters/            # Differentiable Kalman recursion & classical adaptive baselines
│   ├── systems/            # 3D Lorenz-63 attractor & 21-state GNSS/INS strapdown ESKF
│   ├── training/           # Unified M1–M4 unsupervised trainer (TBPTT, best_val, cosine LR)
│   ├── evaluation/         # Dual-convention RMSE, ALE, chi2 NEES/NIS, ACF, Student-t CIs
│   └── utils/              # Seeding, synchronized timers, I/O, standalone IEEE plotting style
├── experiments/            # Reproducible experiment scripts (lorenz/ & navigation/)
├── examples/               # Fast CPU Quick Start script
├── scripts/                # i2Nav-WHU SHA-256 downloader & standalone figure generator
├── tests/                  # 43 unit, numerical, and smoke tests (verified in CI)
├── docs/                   # Methodology, protocols, results, implementation notes, limitations
├── assets/figures/         # Figures (PNG, SVG, PDF) + editable Typst schematic source
└── results/metrics/        # Verified benchmark CSV/JSON/NPZ artifacts
```

## Reproducibility

- Fixed seeds (`{42, 1024, 2025, 3407, 7777}`), `float64` default precision, and deterministic PyTorch/NumPy/Python RNG setup (`akf.utils.seed.set_seed`).
- Cross-platform GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs `ruff`, 43 pytest checks, `examples/quickstart_lorenz.py`, and `scripts/generate_figures.py` on both Ubuntu and Windows.

## Limitations

See [docs/limitations.md](docs/limitations.md) for an explicit discussion of low-noise curvature boundaries, zero-hidden-layer instability, current-observation pseudo-likelihood properties, shared-actor NEES diagnostics, detached navigation feedback gradients, and untuned navigation baseline ports.

## References

1. R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," *ASME Journal of Basic Engineering*, vol. 82, no. 1, pp. 35–45, 1960. DOI: [10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
2. E. N. Lorenz, "Deterministic Nonperiodic Flow," *Journal of the Atmospheric Sciences*, vol. 20, no. 2, pp. 130–141, 1963. DOI: [10.1175/1520-0469(1963)020<0130:DNF>2.0.CO;2](https://doi.org/10.1175/1520-0469(1963)020%3C0130:DNF%3E2.0.CO;2)
3. A. P. Sage and G. W. Husa, "Adaptive Filtering with Unknown Prior Statistics," *Proc. Joint Automatic Control Conference (JACC)*, pp. 760–769, 1969.
4. R. K. Mehra, "On the Identification of Variances and Adaptive Kalman Filtering," *IEEE Trans. Automatic Control*, vol. 15, no. 2, pp. 175–184, 1970. DOI: [10.1109/TAC.1970.1099422](https://doi.org/10.1109/TAC.1970.1099422)
5. A. H. Mohamed and K. P. Schwarz, "Adaptive Kalman Filtering for INS/GPS," *Journal of Geodesy*, vol. 73, no. 4, pp. 193–203, 1999. DOI: [10.1007/s001900050236](https://doi.org/10.1007/s001900050236)
6. E. A. Wan and R. Van Der Merwe, "The Unscented Kalman Filter for Nonlinear Estimation," *IEEE AS-SPCC*, pp. 153–158, 2000. DOI: [10.1109/ASSPCC.2000.882463](https://doi.org/10.1109/ASSPCC.2000.882463)
7. Y. Huang, Y. Zhang, Z. Wu, N. Li, and J. Chambers, "A Novel Adaptive Kalman Filter With Inaccurate Process and Measurement Noise Covariance Matrices," *IEEE Trans. Automatic Control*, vol. 63, no. 2, pp. 594–601, 2018. DOI: [10.1109/TAC.2017.2730480](https://doi.org/10.1109/TAC.2017.2730480)
8. G. Revach et al., "KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics," *IEEE Trans. Signal Processing*, vol. 70, pp. 1532–1547, 2022. DOI: [10.1109/TSP.2022.3158588](https://doi.org/10.1109/TSP.2022.3158588)
9. A. Ghosh, A. Honoré, and S. Chatterjee, "DANSE: Data-Driven Non-Linear State Estimation of Model-Free Process in Unsupervised Learning Setup," *IEEE Trans. Signal Processing*, vol. 72, pp. 1859–1871, 2024. DOI: [10.1109/TSP.2024.3383277](https://doi.org/10.1109/TSP.2024.3383277)
10. Y. Cheng et al., "An Online Exploratory Maximum Likelihood Estimation Approach to Adaptive Kalman Filtering," *IEEE/CAA Journal of Automatica Sinica*, early access, 2025. DOI: [10.1109/JAS.2024.125001](https://doi.org/10.1109/JAS.2024.125001)
11. i2Nav Group, Wuhan University, *KF-GINS: An EKF-Based GNSS/INS Integrated Navigation System*. Public datasets & mechanization reference: [github.com/i2Nav-WHU/KF-GINS](https://github.com/i2Nav-WHU/KF-GINS).

## Acknowledgements

We thank the i2Nav group (Wuhan University) for releasing the public [KF-GINS](https://github.com/i2Nav-WHU/KF-GINS) and [KF-GINS-Matlab](https://github.com/i2Nav-WHU/KF-GINS-Matlab) vehicle navigation datasets and strapdown conventions. Software citation metadata is provided in [CITATION.cff](CITATION.cff).

## License

All code, documentation, and original benchmark artifacts in this repository are released under the [MIT License](LICENSE). External public navigation datasets (i2Nav-WHU) are not redistributed here and remain subject to the terms of their upstream repositories.
