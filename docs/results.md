# Experimental Results & Quantitative Analysis

All numbers below are generated directly from verified CSV artifacts in `results/metrics/` using fixed seeds `{42, 1024, 2025, 3407, 7777}`. Throughout all tables, **bold** denotes the best non-oracle / non-reference value per regime or dataset, and `†` marks the Neural-MLE AKF methods implemented in this repository.

## 1. Lorenz-63 Unit-Noise Benchmark ($`q^2 = 1.0, r^2 = 1.0`$, 5 Seeds)

Source: [`results/metrics/lorenz_unit_noise_summary.csv`](../results/metrics/lorenz_unit_noise_summary.csv)

| Regime | Method | Failed | Euclidean ARMSE (Mean ± SD) | 95% CI (Student-$`t`$) | Comp. ARMSE | Final $`\mathrm{ALE}(Q)`$ | Final $`\mathrm{ALE}(R)`$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Offline ($`T=100`$) | Oracle UKF (offline test) | 0/5 | 1.3523 ± 0.0164 | [1.3319, 1.3727] | 0.7808 | 0.0000 | 0.0000 |
| Offline ($`T=100`$) | Oracle IEKF (offline test) | 0/5 | 1.3599 ± 0.0163 | [1.3396, 1.3802] | 0.7851 | 0.0000 | 0.0000 |
| Offline ($`T=100`$) | M1 (Cholesky+SGD, `best_val`) † | 0/5 | **1.3563 ± 0.0163** | [1.3361, 1.3766] | **0.7831** | 0.0324 | 0.0166 |
| Offline ($`T=100`$) | M2 (Cholesky+SGD, `best_val`) † | 0/5 | 1.3565 ± 0.0165 | [1.3360, 1.3770] | 0.7832 | **0.0292** | **0.0142** |
| Offline ($`T=100`$) | M3 (Cholesky+SGD, `best_val`) † | 0/5 | 1.3565 ± 0.0169 | [1.3356, 1.3775] | 0.7832 | 0.0303 | 0.0151 |
| Online ($`T=2000`$) | Oracle UKF | 0/5 | 1.3490 ± 0.0013 | [1.3473, 1.3507] | 0.7788 | 0.0000 | 0.0000 |
| Online ($`T=2000`$) | Oracle IEKF | 0/5 | 1.3547 ± 0.0011 | [1.3534, 1.3560] | 0.7821 | 0.0000 | 0.0000 |
| Online ($`T=2000`$) | M4 Canonical (Cholesky+SGD) † | 0/5 | **1.3537 ± 0.0015** | [1.3518, 1.3556] | **0.7816** | **0.0380** | **0.0085** |
| Online ($`T=2000`$) | M4 Stabilized (LogDiag+Adam) † | 0/5 | 1.3591 ± 0.0063 | [1.3513, 1.3669] | 0.7847 | 0.0391 | 0.0292 |
| Online ($`T=2000`$) | PSCDAKF (Cheng et al., 2025) | 0/5 | 1.4450 ± 0.0065 | [1.4370, 1.4530] | 0.8343 | 0.1271 | 0.1250 |
| Online ($`T=2000`$) | SCDAKF (Cheng et al., 2025) | 0/5 | 1.4600 ± 0.0041 | [1.4549, 1.4650] | 0.8429 | 0.1515 | 0.1628 |
| Online ($`T=2000`$) | ICDAKF (Cheng et al., 2025) | 0/5 | 1.5263 ± 0.0030 | [1.5226, 1.5301] | 0.8812 | 0.3055 | 0.3642 |
| Online ($`T=2000`$) | PICDAKF (Cheng et al., 2025) | 0/5 | 1.5881 ± 0.0087 | [1.5774, 1.5989] | 0.9169 | 0.3981 | 0.4279 |
| Online ($`T=2000`$) | VBAKF (Huang et al., 2018) | 0/5 | 1.6581 ± 0.0012 | [1.6566, 1.6596] | 0.9573 | — | 1.3097 |
| Online ($`T=2000`$) | VBRAKF (approx.) | 0/5 | 1.6585 ± 0.0013 | [1.6569, 1.6601] | 0.9575 | — | 1.2983 |
| Online ($`T=2000`$) | SHAKF (approx.) | 0/5 | 3.3466 ± 0.1040 | [3.2175, 3.4757] | 1.9322 | 0.7593 | 0.6102 |

> *Initialization note*: M1–M3 and M4 Stabilized are initialized at $`Q_0 = R_0 = I`$, which coincides with the true covariances in this unit-noise benchmark. Only **M4 Canonical** (initialized at $`0.25 I`$, initial $`\mathrm{ALE}_0 = \log_{10} 4 \approx 0.60`$) tests identification from a mis-specified start here; the 5×5 multi-decade grid (§2) evaluates identification from mis-specified starts for all variants.

**Summary**: Online M4 variants stay within 0.4% of Oracle IEKF and 0.8% of Oracle UKF; offline M1–M3 differ from the oracles by less than one seed standard deviation. From a $`4\times`$ mis-specified start ($`0.25 I`$), M4 Canonical reduces diagonal $`\mathrm{ALE}(Q)`$ and $`\mathrm{ALE}(R)`$ from $`0.60`$ to $`0.038`$ and $`0.0085`$, respectively.

## 2. 5×5 Multi-Decade Noise Regime Grid (25 Cells × 5 Seeds)

Source: [`results/metrics/lorenz_noise_grid_5x5.csv`](../results/metrics/lorenz_noise_grid_5x5.csv)

| Method | Completed Cells | Failed Runs | Median Ratio to Oracle IEKF | Mean Ratio to Oracle IEKF |
|---|---:|---:|---:|---:|
| Oracle UKF | 25/25 | 0/125 | 0.996× | 0.924× |
| Oracle IEKF (Joseph) | 25/25 | 0/125 | 1.000× | 1.000× |
| M4 Stabilized (`LogDiag+Adam`, Joseph) † | 25/25 | 0/125 | **1.090×** | **1.681×** |
| M4 Canonical (`Cholesky+SGD`) † | 25/25 | 0/125 | 1.394× | 2.675× |
| PICDAKF (Cheng et al., 2025) | 25/25 | 0/125 | 1.535× | 3.848× |
| VBAKF (Huang et al., 2018) | 25/25 | 0/125 | 1.702× | 2.299× |

Note: The high-$`q^2`$/low-$`r^2`$ corner remains difficult for all adaptive methods (M4 Stabilized: 3.4–10.2× above Oracle IEKF). Using the non-Joseph standard covariance update `(I - KH)P^-` on Oracle IEKF fails on 6/25 extreme low-$`r^2`$/high-$`q^2`$ cells (30/125 runs), showing why Joseph stabilization is essential in ill-conditioned corners.

## 3. Architecture Sensitivity Ablation (5 Seeds, Online M4)

Source: [`results/metrics/lorenz_arch_ablation.csv`](../results/metrics/lorenz_arch_ablation.csv)

| Architecture | Cholesky+SGD Params | Cholesky+SGD ARMSE (Failed) | LogDiag+Adam Params | LogDiag+Adam ARMSE (Failed) |
|---|---:|---:|---:|---:|
| `[]` (0-hidden) | 48 | 7.4289 ± 4.3566 (3/5 failed) | 24 | 1.3675 ± 0.0017 (0/5) |
| `[16]` | 268 | 1.3513 ± 0.0014 (0/5) | 166 | 1.3625 ± 0.0043 (0/5) |
| `[32]` | 524 | **1.3512 ± 0.0014** (0/5) | 326 | 1.3638 ± 0.0046 (0/5) |
| `[16, 16]` | 540 | 1.3537 ± 0.0015 (0/5) | 438 | 1.3602 ± 0.0079 (0/5) |
| `[32, 32]` | 1,580 | 1.3537 ± 0.0015 (0/5) | 1,382 | 1.3591 ± 0.0063 (0/5) |
| `[64, 32]` | 2,732 | 1.3537 ± 0.0015 (0/5) | 2,534 | **1.3563 ± 0.0020** (0/5) |
| `[64, 64]` | 5,196 | 1.3537 ± 0.0015 (0/5) | 4,806 | 1.3668 ± 0.0095 (0/5) |
| `[64, 128]` | 10,124 | 1.3537 ± 0.0015 (0/5) | 9,350 | 1.3659 ± 0.0074 (0/5) |

## 4. 21-State Loosely-Coupled GNSS/INS Navigation Results

Sources: [`results/metrics/gins_synthetic_summary.csv`](../results/metrics/gins_synthetic_summary.csv) and [`results/metrics/gins_i2nav_summary.csv`](../results/metrics/gins_i2nav_summary.csv). Each navigation benchmark is a single deterministic run. `KF(Ref)` is the ESKF configured with nominal IMU/GNSS noise specifications; `KF(Mis)` is the same filter with mis-specified noise covariances.

| Dataset | Method | Pos N (m) | Pos E (m) | Pos D (m) | 3D Pos RMSE (m) | Vel N / E / D (m/s) | Yaw (deg) |
|---|---|---:|---:|---:|---:|---:|---:|
| Synthetic (120 s, 20 s outage) | INS-only | 2.18 | 93.00 | 0.32 | 93.02 | 0.15 / 2.67 / 0.02 | 0.36 |
| Synthetic (120 s, 20 s outage) | KF(Ref) | 0.35 | 0.23 | 0.24 | 0.48 | 0.06 / 0.04 / 0.02 | 0.21 |
| Synthetic (120 s, 20 s outage) | KF(Mis) | 3.53 | 7.48 | 487.05 | 487.12 | 8.28 / 14.29 / 57.63 | 94.26 |
| Synthetic (120 s, 20 s outage) | Neural-AKF M4 (21d) † | **0.24** | **0.19** | 0.24 | **0.39** | 0.05 / 0.03 / 0.02 | 0.20 |
| Synthetic (120 s, 20 s outage) | Neural-AKF M4 (18d) † | 0.39 | 0.23 | **0.23** | 0.51 | 0.06 / 0.04 / 0.02 | **0.20** |
| Synthetic (120 s, 20 s outage) | PICDAKF (port) | 6.77 | 3.16 | 4.13 | 8.54 | 1.07 / 0.48 / 0.43 | 24.23 |
| Synthetic (120 s, 20 s outage) | VBAKF (port) | 10.68 | 3.98 | 3.45 | 11.91 | 1.73 / 0.68 / 0.40 | 57.35 |
| Synthetic (120 s, 20 s outage) | SHAKF (port) | 28.99 | 32.66 | 1.74 | 43.71 | 4.25 / 4.41 / 0.53 | 18.79 |
| i2Nav-WHU D2 (353 s, multi-outage) | KF(Ref) | 0.66 | 0.56 | 0.53 | 1.02 | 0.08 / 0.07 / 0.04 | 0.94 |
| i2Nav-WHU D2 (353 s, multi-outage) | KF(Mis) | 31.67 | 45.42 | 41.38 | 69.12 | 6.36 / 8.57 / 6.65 | 79.30 |
| i2Nav-WHU D2 (353 s, multi-outage) | Neural-AKF M4 (21d) † | **0.59** | **0.64** | **0.62** | **1.07** | 0.09 / 0.11 / 0.05 | **2.56** |
| i2Nav-WHU D2 (353 s, multi-outage) | Neural-AKF M4 (18d) † | 0.85 | 1.16 | 0.63 | 1.57 | 0.14 / 0.20 / 0.05 | 3.05 |
| i2Nav-WHU D2 (353 s, multi-outage) | PICDAKF (port) | 18.90 | 20.66 | 3.46 | 28.21 | 3.44 / 3.88 / 0.67 | 73.19 |
| i2Nav-WHU D2 (353 s, multi-outage) | VBAKF (port) | 16.44 | 27.98 | 5.18 | 32.86 | 2.76 / 5.24 / 0.98 | 74.50 |
| i2Nav-WHU D3 (736 s, 56 s outage, 5 m gate) | KF(Ref) | 2.13 | 3.53 | 1.86 | 4.52 | 0.07 / 0.12 / 0.06 | 0.53 |
| i2Nav-WHU D3 (736 s, 56 s outage, 5 m gate) | KF(Mis) | 1731.01 | 2078.17 | 2437.64 | 3641.05 | 63.93 / 78.69 / 124.65 | 91.53 |
| i2Nav-WHU D3 (736 s, 56 s outage, 5 m gate) | Neural-AKF M4 (21d) † | **4.60** | **1.27** | 1.90 | **5.14** | 0.15 / 0.06 / 0.10 | **1.27** |
| i2Nav-WHU D3 (736 s, 56 s outage, 5 m gate) | Neural-AKF M4 (18d) † | 11.41 | 5.38 | **1.88** | 12.76 | 0.45 / 0.17 / 0.10 | 1.81 |
| i2Nav-WHU D3 (736 s, 56 s outage, 5 m gate) | PICDAKF (port) | 15.87 | 90.46 | 6.14 | 92.05 | 1.24 / 3.56 / 0.26 | 9.99 |
| i2Nav-WHU D3 (736 s, 56 s outage, 5 m gate) | VBAKF (port) | 45.97 | 179.29 | 9.29 | 185.32 | 3.33 / 6.99 / 0.49 | 21.19 |

## 5. Compute Scaling Benchmark (12 Online M4 Tasks, $`N=100, T=500`$, `float64`)

Source: [`results/metrics/lorenz_compute_benchmark.csv`](../results/metrics/lorenz_compute_benchmark.csv)

Measured on an idle local workstation (Intel Core Ultra 9 275HX, 32 GB RAM, NVIDIA GeForce RTX 5080 Laptop GPU 16 GB):

| Backend | Workers | Tasks | Wall Time (s) | Throughput (tasks/s) | Speedup vs. GPU |
|---|---:|---:|---:|---:|---:|
| CPU (1 worker, single-threaded BLAS) | 1 | 12 | 23.70 | 0.51 | 3.16× |
| **CPU (4 workers)** | **4** | **12** | **12.39** | **0.97** | **6.04×** |
| CPU (8 workers) | 8 | 12 | 13.42 | 0.89 | 5.58× |
| CPU (12 workers) | 12 | 12 | 13.91 | 0.86 | 5.38× |
| GPU (RTX 5080 Laptop GPU, 1 stream) | 1 | 12 | 74.81 | 0.16 | 1.00× |

Because sequential $`3\times 3`$ Kalman recursions launch thousands of tiny dependent kernels per trajectory, 4-worker CPU parallelism outperforms single-stream GPU execution by **6.04×** (`12.39 s` vs. `74.81 s`, measured end-to-end including per-task Lorenz trajectory synthesis). Batched multi-trajectory GPU execution across independent runs was not evaluated.
