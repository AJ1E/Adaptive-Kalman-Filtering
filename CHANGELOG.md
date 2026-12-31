# Changelog

All notable changes to this project will be documented in this file.

## [1.1.0] - 2026-12-31

### Added

- Added a 30-seed paired Lorenz benchmark with independent single-stream M4 runs, matched ten-trajectory references, BCa confidence intervals, Holm–Bonferroni adjustments and standardized paired effects. The five-seed pilot remains available for comparison.
- Added a 5×5 initialization study with matched covariance starts, failure counts, first sustained attainment, final-window satisfaction and persistence diagnostics.
- Added a separate synthetic validation search for four navigation baselines, frozen block-scaled parameters, three fixed noise controls, outage and recovery metrics, and a D3 receiver-gate sensitivity study.
- Added an offline reproducibility verifier and four reproduction levels covering the quick start, smoke tests, standard experiments and full benchmarks.

### Changed

- Isolated invalid innovation covariance solves by trajectory and added explicit failure reporting in the differentiable Kalman update.
- Documented the information available to pooled and single-stream actors, the scope of known-noise references and the limits of single-trajectory navigation comparisons.

## [1.0.0] - 2026-12-31

### Added
- **Core Neural-MLE AKF Package (`akf`)**:
  - `CovarianceActor` with strictly positive-definite covariance parameterizations: full Cholesky (`L @ L^T` with Softplus diagonal), squared diagonal (`diagonal_sq`), direct diagonal (`diagonal`), and bounded log-scale diagonal (`log_diag`).
  - Batched differentiable Kalman filter (`batched_kf_step`, `kalman_predict`, `kalman_update`, `consistent_kf_step`) with standard `(I - KH)P^-` and Joseph-form covariance updates, single-Cholesky Gaussian innovation NLL evaluation, and non-SPD rejection guards.
  - Unified `NeuralAKFTrainer` implementing M1 (offline sequence), M2 (offline step), M3 (offline sliding-window TBPTT), and M4 (online single-pass sliding-window) unsupervised pseudo-likelihood optimization, with SGD/Adam/AdamW optimizers, optional cosine learning-rate scheduling, and unsupervised validation-NLL checkpoint selection (`best_val`).
- **Benchmark Systems & Baselines**:
  - 3D chaotic Lorenz-63 attractor (`akf.systems.lorenz`) with state-dependent matrix-exponential and 5th-order Taylor discretization, full analytic Jacobian, and Oracle IEKF / UKF filters.
  - Classical online adaptive baselines (`akf.filters.classical_lorenz`): SHAKF, VBAKF (Huang et al., 2018), VBRAKF, and exploratory coordinate-descent MLE filters (SCDAKF, PSCDAKF, ICDAKF, PICDAKF; Cheng et al., 2025).
  - 21-state loosely-coupled GNSS/INS Error-State Kalman Filter (`akf.systems.navigation`) with WGS-84 strapdown INS mechanization, causal zero-truth coarse alignment, neural covariance adaptation (`direct_21d` and `driving_18d`), classical adaptive baseline ports, public i2Nav-WHU dataset downloader, and a zero-download synthetic GNSS/INS benchmark generator.
- **Diagnostics, Verification & Figures**:
  - Dual-convention RMSE (`euclidean` vs. `component`), ARMSE, median RMSE, diagonal covariance ALE, exact two-sided $`\chi^2`$ NEES/NIS statistical consistency tests, and innovation autocorrelation diagnostics.
  - Standalone figure reproduction script (`scripts/generate_figures.py`), Quick Start example (`examples/quickstart_lorenz.py`), 43-test pytest suite, and GitHub Actions CI.

[1.1.0]: https://github.com/AJ1E/Adaptive-Kalman-Filtering/releases/tag/v1.1.0
[1.0.0]: https://github.com/AJ1E/Adaptive-Kalman-Filtering/releases/tag/v1.0.0
