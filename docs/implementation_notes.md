# Implementation notes

## 1. State error and covariance diagnostics

The [metric functions](../src/akf/evaluation/metrics.py) use $`N`$ trajectories, $`T`$ time steps and state dimension $`n`$. Write $`e_{ik}=\hat x_{ik}-x_{ik}`$ for state error.

- `compute_rmse_euclidean` computes $`\mathrm{RMSE}_{\mathrm{eucl}}(k)=\sqrt{N^{-1}\sum_i\lVert e_{ik}\rVert_2^2}`$.
- `compute_rmse_component` divides this value by $`\sqrt n`$. For Lorenz-63 the conversion factor is $`\sqrt 3`$.
- `compute_armse` averages the stepwise RMSE over time, $`\mathrm{ARMSE}=T^{-1}\sum_k\mathrm{RMSE}(k)`$. The CSV prefixes `armse_eucl` and `armse_comp` identify the convention.
- `compute_ale` averages $`\lvert\log_{10}\hat\Sigma_{ik,pp}-\log_{10}\Sigma_{ik,pp}\rvert`$ over trajectories and diagonal entries at each step. The default lower clamp before taking logs is $`10^{-12}`$. An ALE of one represents an average absolute error of one decade. Off-diagonal terms do not enter the score.

## 2. Per-trajectory SPD checks and failure handling

In [kalman.py](../src/akf/filters/kalman.py), `torch.linalg.cholesky_ex` returns a factor and a status for each innovation covariance $`S_k`$. The standard path requires finite inputs and factors, positive Cholesky diagonals, a successful factorization and agreement between both triangles (`atol=1e-6`, `rtol=1e-5`). A lower-triangle factorization alone can miss asymmetric input.

With `fail_on_invalid=False`, the solver evaluates the gain and likelihood only for valid rows. Failed rows receive `NaN` gains and likelihoods, which propagate to their own posterior states and covariances. Valid trajectories retain their own results. The aggregate `cholesky_ok` flag is false if any row fails. With `fail_on_invalid=True`, an invalid factorization raises `FloatingPointError` with the trajectory index, pivot status and asymmetry.

The standard gain and log likelihood reuse one Cholesky factor. The diagnostic `consistent_kf_step` instead solves $`K S=P^-H^\top`$ using the full matrix through `solve_ex`. It skips the symmetry tolerance to accommodate drift, retains the factor checks for likelihood evaluation and checks the linear solve for singular or non-finite results.

**Stop-gradient state linearization (`detach_state=True`).** In the Lorenz-63 experiments, `make_lorenz_dynamics_fn(detach_state=True)` detaches the posterior state estimate (`x.detach()`) before constructing $`A(\hat{x}_{k-1}^+)`$ and the Taylor transition matrix $`F_k`$. Gradients therefore flow through the linear Kalman recursion with respect to $`(Q_k, R_k)`$ while treating $`F_k`$ as locally constant at each step, rather than differentiating through the state dependence of $`F_k(\hat{x}_{k-1}^+)`$.

**Failure accounting.** Row isolation applies to the forward update. The [trainer](../src/akf/training/trainer.py) averages window losses over the whole batch, checks for non-finite losses and gradients before updating, and stops by default on a non-finite result. It never silently drops failed rows to obtain a better pooled score.

## 3. Covariance parameterization and matched starts

Small innovation variances can amplify gradients through the log determinant and quadratic term. With $`P_0=100I_3`$ and small $`R`$, the standard update $`P^+=(I-KH)P^-`$ is also sensitive to cancellation. The stabilized variant uses the Joseph form $`P^+=(I-KH)P^-(I-KH)^\top+KRK^\top`$ followed by symmetrization.

The [unit-noise runner](../experiments/lorenz/run_unit_noise.py) combines full Cholesky output with SGD at 0.01 or bounded diagonal log variance with Adam at 0.02. The latter maps a head output $`u`$ to $`\exp(L\tanh(u/L))+\varepsilon`$, with $`L=12`$ by default. Both variants sum losses over five steps before averaging across the batch.

The [initialization experiment](../experiments/lorenz/run_init_robustness.py) sets the covariance head weights to zero and constructs scaled biases in double precision. It checks the first outputs against $`\alpha I_3`$ and $`\beta I_3`$ for every trajectory. The classical methods receive the same scales. VBAKF uses a nominal process covariance and reports only its measurement covariance history.

`compute_convergence_step` treats missing or non-finite ALE as a violation. The [raw CSV](../results/metrics/lorenz_init_robustness_raw.csv) distinguishes three events.

| Event | How to count successful runs |
| --- | --- |
| First sustained attainment | `converged=True` means 100 consecutive steps with each scored ALE at most 0.10. `convergence_step` is the one-based end of that first window. |
| Final-window satisfaction | `final_window_sustained=True` means all of the last 100 steps qualify, regardless of earlier violations. |
| Persistence after attainment | Require both `converged=True` and `late_violations=0`. Before any attainment the counter records all violations. |

The test only records events. It never freezes the actor or optimizer. Continuing Adam updates can move the estimated covariance outside the threshold after an initially successful window.

## 4. Independent streams and paired inference

In the [30-seed experiment](../experiments/lorenz/run_multiseed_stats.py), $`B`$ is the number of trajectories contributing to one actor update and $`N`$ is the number scored together. At $`B=100`$, a single M4 actor learns from the mean gradient over 100 trajectories. At $`B=1`$, each of the first ten streams starts from the same actor seed with its own fresh parameters and optimizer state. No gradients pass between streams.

The runner concatenates the ten posterior and covariance histories before computing RMSE and ALE. Averaging ten individual error norms would change the estimator. It sums the ten runtimes and counts any failed stream as a failed seed. Matched IEKF and PSCDAKF use the same first ten streams. Each configuration contributes **one ARMSE per seed** to paired inference.

The statistics code retains finite pairs, reports missing pairs, bootstraps the differences and adjusts the paired Student-$`t`$ and Wilcoxon tests separately within each family. In the forest plots (`Fig. 2b` and `Fig. 10a`), relative mean differences use $`100\bar{d}/\bar{B}`$, and the percentage BCa 95% confidence bounds are obtained by normalizing the absolute difference BCa interval endpoints (`bca_ci_low`, `bca_ci_high`) by the same fixed reference mean $`\bar{B}`$ (`100 / mean_b`) rather than re-bootstrapping the ratio across resamples. See [results](results.md) for the raw and adjusted Wilcoxon probabilities and the descriptive practical margin.

## 5. GNSS/INS covariance models and evaluation

The [navigation runner](../src/akf/systems/navigation/gins_runner.py) initializes $`P_0`$ from the dataset configuration. `KF(Ref)` propagates physical IMU spectral density $`Q_c`$ and uses the receiver covariance $`R`$. `FilterAdapter` supplies the following controls.

| Control | Process noise | Measurement noise | Interpretation |
| --- | --- | --- | --- |
| `KF(Mis-100x)` | $`100Q_c`$ | $`100R`$ | Common scaling preserves relative weighting. |
| `KF(Mis-Asym)` | $`100Q_c`$ | $`0.01R`$ | Relative process-to-measurement scaling increases by $`10^4`$. |
| `KF(Mis-I)` | $`Q_d=I_{21}`$ at each propagation | $`I_3`$ | Legacy unphysical identity control. |

For fixed dynamics, scaling $`P^-`$ and $`R`$ together by a positive constant cancels in $`K=P^-H^\top(HP^-H^\top+R)^{-1}`$. Scaling $`P_0,Q_c,R`$ together maintains this invariance recursively. The common-scale run leaves $`P_0`$ unchanged, so initial gains and subsequent closed-loop trajectories may differ from the reference.

[NeuralGINSFilter](../src/akf/systems/navigation/neural_gins.py) propagates a segment transition between accepted GNSS updates. With `init_q_scale=None`, `direct_21d` uses seven physical variance blocks and `driving_18d` uses six driving-noise blocks mapped through $`G`$. The reported runs apply the process contribution once per segment, scaled by its duration, with endpoint mapping for 18d. The filter detaches the error-state correction before NumPy mechanization. Covariance gradients continue within each ten-update window.

[Validation tuning](../experiments/navigation/tune_nav_baselines.py) scales the shared seven-block process prior by `q_mult`. Validation and test use the same synthetic motion equations with separate seeds and outage schedules. Each test dataset produces one deterministic trajectory. The tuning code ranks validation candidates by full 3D RMSE and then outage RMSE, and both test runners load the [frozen parameters](../configs/navigation/tuned_baselines.yaml).

The D3 gate rejects a fix if any receiver position standard deviation exceeds the chosen threshold. Segment scoring derives gaps from the raw GNSS epochs before gating. Each outage includes both bounding epochs, and the next 20 seconds count as recovery after removing all outage samples. Disabling the 5 m gate admits 19 more fixes and changes the ranking in the [D3 sweep](../results/metrics/gins_d3_gate_ablation.csv).

## 6. Baseline provenance and timing

All classical baselines (VBAKF, VBRAKF, SHAKF, IAKF, SCDAKF, PSCDAKF, ICDAKF, and PICDAKF) are **independent literature-based implementations** written in this repository rather than third-party reference binaries. In code metadata, the [Lorenz baselines](../src/akf/filters/classical_lorenz.py) distinguish standard-form literature implementations (`verified_literature`: VBAKF and the four coordinate-descent methods) from approximate variants (`literature_approximation`: SHAKF and VBRAKF). Similarly, the [navigation ports](../src/akf/filters/navigation_baselines.py) comprise an independent VBAKF port, approximate SHAKF/IAKF ports, and two PICDAKF schedules: the legacy `cheng_algorithm1` schedule (`literature_inspired_adaptation`) and the validation-selected `grouped_backtrack` schedule (`repository_adaptation`).

The [compute benchmark](../results/metrics/lorenz_compute_benchmark.csv) includes data generation for 12 M4 tasks with $`N=100,T=500`$. Four CPU workers completed them in 12.39 s, versus 74.81 s on one CUDA stream. Small sequential matrix operations can incur substantial launch overhead. The 6.04× ratio applies to this hardware and scheduling policy.
