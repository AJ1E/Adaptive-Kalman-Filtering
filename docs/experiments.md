# Experimental Protocols & Reproducibility Guide

Every quantitative benchmark in this repository is reproducible from fixed random seeds and tracked scripts under `experiments/`.

## 1. Experiment 1: 3D Chaotic Lorenz Attractor

- **System**: Continuous Lorenz-63 dynamics $`(\sigma, \rho, \beta) = (10, 28, 8/3)`$, discretized with a state-dependent matrix exponential $`\exp(A(x_{k-1})\Delta t)`$ for trajectory generation and a 5th-order Taylor expansion ($`\Delta t = 0.02\text{ s}`$) inside the filters (introducing a controlled plant–filter model mismatch).
- **Initial Condition**: $`x_0 = (1, 1, 1)^\top`$, $`P_0 = 100 I_3`$, $`H = I_3`$.
- **Random Seeds**: Five fixed seeds `{42, 1024, 2025, 3407, 7777}`.
- **Precision**: IEEE 754 `float64` across all experiments.

### 1A. Unit-Noise Benchmark ($`q^2 = 1.0, r^2 = 1.0`$)
- **Offline (M1–M3)**: $`N = 100`$ trajectories ($`T = 100`$), disjoint 70/15/15 train/validation/test split, 500 epochs, SGD ($`\eta = 0.01`$), full Cholesky actor `[32, 32]`, checkpoint selection strictly via unsupervised validation NLL (`best_val`).
- **Online (M4 + Baselines)**: $`N = 100`$ trajectories ($`T = 2000`$), sliding window $`w = 5`$, comparing Oracle IEKF/UKF, M4 Canonical (`Cholesky+SGD`), M4 Stabilized (`LogDiag+Adam`, Joseph), and 7 classical online adaptive baselines (SHAKF, VBAKF, VBRAKF, SCDAKF, PSCDAKF, ICDAKF, PICDAKF).
- **Command**:
  ```bash
  python experiments/lorenz/run_unit_noise.py --workers 5 --out-dir results/metrics
  ```

### 1B. 5×5 Multi-Decade Noise Regime Grid
- **Grid**: $`(r^2, q^2) \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}^2`$ (25 cells × 5 seeds = 125 tasks, $`N = 50, T = 1000`$).
- **Methods**: Oracle IEKF (Joseph-stabilized), Oracle UKF, M4 Canonical (`Cholesky+SGD`), M4 Stabilized (`LogDiag+Adam`), VBAKF, and PICDAKF.
- **Command**:
  ```bash
  python experiments/lorenz/run_noise_grid.py --workers 8 --out-dir results/metrics
  ```

### 1C. Architecture Sensitivity & Compute Scaling
- **Architectures**: `[]` (0-hidden-layer), `[16]`, `[32]`, `[16, 16]`, `[32, 32]`, `[64, 32]`, `[64, 64]`, `[64, 128]` across 5 seeds for both `cholesky_sgd` and `log_diag_adam`.
- **Compute Benchmark**: 12 independent M4 tasks ($`N = 100, T = 500`$, `float64`) timed across CPU (1, 4, 8, 12 workers, `torch.set_num_threads(1)`) vs. CUDA GPU.
- **Command**:
  ```bash
  python experiments/lorenz/run_arch_and_bench.py --workers 6 --out-dir results/metrics
  ```

## 2. Experiment 2: 21-State Loosely-Coupled GNSS/INS Navigation

### 2A. Zero-Download Synthetic Benchmark
- **Trajectory**: 120 s curved ground-vehicle motion (50 Hz IMU, 1 Hz GNSS, 20 s GNSS outage from 50 s to 70 s, known initial PVA with prior uncertainty).
- **Command**:
  ```bash
  python experiments/navigation/run_synthetic_gins.py --out-dir results/metrics
  ```

### 2B. Public i2Nav-WHU Real-World Vehicle Benchmarks (D2 & D3)
- **Datasets**: ADIS16465 MEMS IMU (200 Hz) + GNSS position (1 Hz) from [i2Nav-WHU/KF-GINS-Matlab](https://github.com/i2Nav-WHU/KF-GINS-Matlab):
  - **D2** (353 s): 19 GNSS outages up to 28 s.
  - **D3** (736 s): 56 s continuous GNSS outage, evaluated with the 5 m receiver uncertainty gate.
- **Commands**:
  ```bash
  python scripts/download_i2nav_data.py --out-dir data/raw/i2nav --subset d2_d3
  python experiments/navigation/run_i2nav_gins.py --data-dir data/raw/i2nav --datasets D2 D3 --out-dir results/metrics
  ```
