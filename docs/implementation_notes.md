# Implementation Notes & Numerical Stability Engineering

## 1. Metric Definitions: RMSE, ARMSE, and Diagonal ALE

A frequent source of discrepancy in multi-dimensional state estimation benchmarks is a factor of $`\sqrt{n}`$ in RMSE definitions:

- **Euclidean RMSE** (`compute_rmse_euclidean`):
  $$\mathrm{RMSE}_{\text{eucl}}(k) = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \|\hat{x}_{i,k} - x_{i,k}\|_2^2}$$
- **Per-component RMSE** (`compute_rmse_component`):
  $$\mathrm{RMSE}_{\text{comp}}(k) = \sqrt{\frac{1}{nN}\sum_{i=1}^{N}\sum_{j=1}^{n} (\hat{x}_{i,k,j} - x_{i,k,j})^2} = \frac{\mathrm{RMSE}_{\text{eucl}}(k)}{\sqrt{n}}$$
- **Average RMSE (ARMSE)**:
  $$\mathrm{ARMSE} = \frac{1}{T}\sum_{k=1}^{T}\mathrm{RMSE}(k)$$
- **Diagonal Average Log Error (ALE, `compute_ale`)**:
  $$\mathrm{ALE}_k = \frac{1}{Nn}\sum_{i=1}^{N}\sum_{p=1}^{n} \left|\log_{10}[\hat{\Sigma}_{i,k}]_{pp} - \log_{10}[\Sigma_{i,k}]_{pp}\right|$$
  Note that ALE evaluates diagonal variance entries only (in base-10 log units, so $`\mathrm{ALE} = 1.0`$ corresponds to one order-of-magnitude variance error); off-diagonal entries of full Cholesky estimates are not scored by ALE.

For the 3D Lorenz-63 system, $`\mathrm{RMSE}_{\text{eucl}} = \sqrt{3}\,\mathrm{RMSE}_{\text{comp}} \approx 1.732\,\mathrm{RMSE}_{\text{comp}}`$. This repository explicitly separates both functions and CSV column names (`armse_eucl_*` and `armse_comp_*`) so conventions are never mixed.

## 2. Numerical Stability in Low-Noise Regimes

Under strict standard updates (`P^+ = (I - KH)P^-`, `float64`, `eps = 0.0`, full Cholesky, fixed SGD `lr = 0.01`):
1. **Curvature amplification**: When $`r^2 = 10^{-3}`$, innovation covariance entries can shrink to $`S \sim 10^{-3}`$, so the curvature of the Gaussian NLL with respect to $`S`$ scales as $`O(1/S^2)`$. Fixed-step SGD with unnormalized window sums can overshoot on extreme noise corners ($`r^2 = 10^{-3}, q^2 = 10`$).
2. **Large-$`P_0`$ cancellation**: With $`P_0 = 100 I_3`$ and small $`R`$, subtracting $`K H P^-`$ in finite precision can lose symmetry or positive definiteness unless the Joseph stabilized form `(I - KH)P^-(I - KH)^T + K R K^T` is used.
3. **Log-variance parameterization (`log_diag`)**: Parameterizing variances in bounded log space ($`\exp(L_{\max}\tanh(u/L_{\max}))`$) equalizes relative gradient sensitivity across four orders of magnitude ($`10^{-3}`$ to $`10^1`$), improving stability across the 5×5 noise grid when paired with Adam and Joseph updates. Both the canonical (`cholesky` + SGD) and stabilized (`log_diag` + Adam + Joseph) variants are preserved side by side.

## 3. CPU vs. GPU Compute Scaling for 3×3 Kalman Recursions

Sequential Kalman filtering on $`3\times 3`$ matrices executes thousands of tiny dependent BLAS operations per trajectory. On an Intel Core Ultra 9 275HX + NVIDIA GeForce RTX 5080 Laptop GPU, per-step CUDA kernel launch latency dominates compute time for single-stream $`3\times 3`$ batches: across 12 online M4 tasks ($`N=100, T=500`$, `float64`, end-to-end including per-task Lorenz trajectory synthesis), 4-worker single-threaded CPU execution completes in **12.39 s (0.97 tasks/s)** versus **74.81 s (0.16 tasks/s)** on GPU (**6.04× speedup**). Batched multi-trajectory GPU execution across independent runs was not evaluated. See [`results/metrics/lorenz_compute_benchmark.csv`](../results/metrics/lorenz_compute_benchmark.csv) and [`docs/results.md`](results.md) for the full scaling table.

## 4. Baseline Provenance & Implementation Status

Every classical adaptive filter records an explicit `implementation_status` attribute:
- `verified_literature`: Verified equation-by-equation against published algorithms — **VBAKF** (Huang et al., *IEEE TAC* 2018, Alg. 1) and **SCDAKF / PSCDAKF / ICDAKF / PICDAKF** (Cheng et al., *IEEE/CAA JAS* 2025, Algs. 1–5).
- `literature_approximation` / `literature_inspired_adaptation`: Reproducible innovation-matching or hierarchical approximations with assumptions documented in code — **SHAKF**, **IAKF**, **VBRAKF** (`literature_approximation`), and the grouped navigation port **NavPICDAKF** (`literature_inspired_adaptation`).
