# Experimental results

The tables round the [archived metrics](../results/metrics/) for display. Lower errors are better. See the [reproduction guide](experiments.md) for commands and [implementation notes](implementation_notes.md) for metric definitions. A dash indicates an unreported estimate. The historical tables mark neural methods with †.

## 1. Lorenz-63 unit noise ($`q^2=r^2=1`$)

### 1.1 Confirmatory paired benchmark with 30 seeds

The [confirmatory protocol](../configs/lorenz/multiseed_30.yaml) uses seeds **101–130**, disjoint from the pilot. All 18 configurations and two matched references completed 30/30 seeds each. Each row reports a mean across seeds, with sample SD and a Student-$`t`$ 95% interval for mean Euclidean ARMSE. The [summary](../results/metrics/lorenz_unit_noise_30seed_summary.csv) comes from [600 seed-level records](../results/metrics/lorenz_unit_noise_30seed_raw.csv).

- **Online** uses 100 trajectories of 2,000 steps. M4 SGD uses Cholesky+SGD and M4 Adam uses LogDiag+Adam with Joseph updates. Each shares one actor across the batch ($`B=100`$).
- **Matched** uses the first ten of those trajectories per seed. Each M4 stream starts with a fresh actor and optimizer ($`B=1`$). Posteriors are stacked for scoring against Oracle IEKF and PSCDAKF on exactly the same $`N=10`$ streams.
- **Offline** uses the 15 held-out trajectories of length 100 from each 70/15/15 split. M1–M3 use Cholesky+SGD and validation-NLL checkpoint selection.

Oracle IEKF and UKF use known noise covariances. Both approximate nonlinear filtering, so neither provides a theoretical optimality upper bound. Differences between the matched and 100-trajectory rows also reflect the evaluation sample size (the smaller $`N=10`$ batch shifts sample RMSE downward by ~0.8% via `sqrt` concavity: Oracle IEKF `1.3436` vs. `1.3546`).

| Set | Method | Euclidean ARMSE ± SD | 95% CI | Component ARMSE | Final ALE(Q) | Final ALE(R) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Online | Oracle IEKF | 1.354559 ± 0.001477 | [1.354007, 1.355110] | 0.7821 | 0.0000 | 0.0000 |
| Online | Oracle UKF | 1.348844 ± 0.001511 | [1.348280, 1.349409] | 0.7788 | 0.0000 | 0.0000 |
| Online | M4 SGD | 1.353356 ± 0.001623 | [1.352750, 1.353962] | 0.7814 | 0.0393 | 0.0064 |
| Online | M4 Adam | 1.361637 ± 0.007858 | [1.358703, 1.364571] | 0.7861 | 0.0486 | 0.0392 |
| Online | SHAKF | 3.316682 ± 0.058998 | [3.294651, 3.338712] | 1.9149 | 0.7657 | 0.5929 |
| Online | VBAKF | 1.657662 ± 0.001501 | [1.657101, 1.658223] | 0.9571 | — | 1.3096 |
| Online | VBRAKF | 1.658052 ± 0.001525 | [1.657482, 1.658621] | 0.9573 | — | 1.2983 |
| Online | SCDAKF | 1.462070 ± 0.003083 | [1.460919, 1.463221] | 0.8441 | 0.1585 | 0.1580 |
| Online | PSCDAKF | 1.445777 ± 0.003447 | [1.444490, 1.447064] | 0.8347 | 0.1367 | 0.1257 |
| Online | ICDAKF | 1.528070 ± 0.010837 | [1.524024, 1.532117] | 0.8822 | 0.3094 | 0.3576 |
| Online | PICDAKF | 1.579513 ± 0.011526 | [1.575209, 1.583817] | 0.9119 | 0.3761 | 0.4194 |
| Matched | M4 SGD (B=1) | 1.358346 ± 0.005523 | [1.356283, 1.360408] | 0.7842 | 0.0532 | 0.0354 |
| Matched | M4 Adam (B=1) | 1.348041 ± 0.003617 | [1.346690, 1.349391] | 0.7783 | 0.0442 | 0.0411 |
| Matched | Oracle IEKF (N=10) | 1.343574 ± 0.003435 | [1.342291, 1.344856] | 0.7757 | 0.0000 | 0.0000 |
| Matched | PSCDAKF (N=10) | 1.435333 ± 0.009380 | [1.431831, 1.438836] | 0.8287 | 0.1383 | 0.1278 |
| Offline | Oracle IEKF | 1.355730 ± 0.019454 | [1.348466, 1.362994] | 0.7827 | 0.0000 | 0.0000 |
| Offline | Oracle UKF | 1.350144 ± 0.018664 | [1.343175, 1.357114] | 0.7795 | 0.0000 | 0.0000 |
| Offline | M1 | 1.353765 ± 0.019700 | [1.346409, 1.361121] | 0.7816 | 0.0350 | 0.0150 |
| Offline | M2 | 1.353225 ± 0.019061 | [1.346107, 1.360342] | 0.7813 | 0.0363 | 0.0143 |
| Offline | M3 | 1.353145 ± 0.018923 | [1.346079, 1.360211] | 0.7812 | 0.0376 | 0.0137 |

#### Propagator & linearization control (30 seeds, online)

To isolate whether the `0.42%` gap between `Oracle UKF` (`1.348844`) and `Oracle IEKF` (`1.354559`) arises from discrete-time propagation (`expm` vs `taylor5`) or linearization (`pseudo` vs full Jacobian/sigma-point propagation), [lorenz_propagator_controls_30seed.csv](../results/metrics/lorenz_propagator_controls_30seed.csv) evaluates two matched 30-seed controls:

| Online Reference / Control | Propagator / Linearization | Euclidean ARMSE ± SD | Note |
| --- | --- | ---: | --- |
| Oracle UKF (default) | `expm` / sigma-point | 1.348844 ± 0.001511 | Baseline UKF |
| Oracle UKF (Taylor-5) | `taylor5` / sigma-point | 1.348844 ± 0.001511 | Identical to 6 decimals (max $`\lvert \Delta \rvert < 10^{-7}`$) — zero propagator advantage |
| Oracle EKF (Full Jacobian) | `taylor5` / full analytic Jacobian | 1.348845 ± 0.001511 | Matches UKF; shows the 0.42% gap vs `Oracle IEKF` (`1.354559`) is linearization, not `expm` |

### 1.2 Paired statistical inference

Each [comparison](../results/metrics/lorenz_unit_noise_paired_stats.csv) has 30 valid seed pairs and zero discordant failures. For paired differences $`d_i=A_i-B_i`$, negative values favor A. The percentage column uses $`100\bar d/\bar B`$ (CSV `pct_diff`), and Cohen’s $`d_z=\bar d/s_d`$. The bias-corrected and accelerated (BCa) 95% interval is for the **mean difference in ARMSE units**, using 20,000 paired bootstrap resamples with seed 42.

Both tests are two-sided. Holm–Bonferroni adjustment is applied separately to each test within each family (5 online, 6 offline, 7 secondary). The Wilcoxon signed-rank columns show both raw and adjusted probabilities. The final column checks whether the percentage **point estimate** falls within ±0.5%. This descriptive margin does not establish equivalence.

| Family | A | B | Paired Δ (%) | Mean Δ | BCa 95% CI | Paired t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) | Cohen’s $`d_z`$ | Within ±0.5%? |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Online | M4 SGD | Oracle IEKF | -0.0888% | -0.001203 | [-0.001421, -0.001004] | 2.07e-11 | 1.86e-09 | 9.31e-09 | -2.037 | Yes |
| Online | M4 SGD | Oracle UKF | +0.3345% | 0.004511 | [0.004309, 0.004712] | 3.68e-27 | 1.86e-09 | 9.31e-09 | 7.876 | Yes |
| Online | M4 Adam | Oracle IEKF | +0.5226% | 0.007078 | [0.004780, 0.010181] | 1.88e-05 | 1.86e-09 | 9.31e-09 | 0.932 | No |
| Online | M4 Adam | Oracle UKF | +0.9484% | 0.012793 | [0.010508, 0.015873] | 1.03e-09 | 1.86e-09 | 9.31e-09 | 1.696 | No |
| Online | M4 Adam | M4 SGD | +0.6119% | 0.008282 | [0.005983, 0.011317] | 2.85e-06 | 1.86e-09 | 9.31e-09 | 1.103 | No |
| Offline | M1 | Oracle IEKF | -0.1449% | -0.001965 | [-0.002754, -0.001198] | 3.69e-05 | 0.000111 | 0.000111 | -0.888 | Yes |
| Offline | M1 | Oracle UKF | +0.2682% | 0.003621 | [0.002741, 0.004654] | 1.37e-07 | 3.54e-08 | 1.77e-07 | 1.357 | Yes |
| Offline | M2 | Oracle IEKF | -0.1848% | -0.002505 | [-0.003382, -0.001657] | 1.54e-05 | 7.99e-06 | 2.4e-05 | -1.012 | Yes |
| Offline | M2 | Oracle UKF | +0.2281% | 0.003080 | [0.002414, 0.003649] | 7.39e-10 | 1.86e-08 | 1.12e-07 | 1.776 | Yes |
| Offline | M3 | Oracle IEKF | -0.1907% | -0.002585 | [-0.003445, -0.001676] | 1.54e-05 | 1.22e-05 | 2.44e-05 | -1.018 | Yes |
| Offline | M3 | Oracle UKF | +0.2222% | 0.003000 | [0.002312, 0.003599] | 3.62e-09 | 8.01e-08 | 3.2e-07 | 1.639 | Yes |
| Secondary | M4 SGD | PSCDAKF | -6.3925% | -0.092421 | [-0.093530, -0.091292] | 1.63e-43 | 1.86e-09 | 1.3e-08 | -29.052 | No |
| Secondary | M4 SGD | PICDAKF | -14.3181% | -0.226157 | [-0.230606, -0.222247] | 1.64e-38 | 1.86e-09 | 1.3e-08 | -19.366 | No |
| Secondary | M4 SGD | VBAKF | -18.3576% | -0.304306 | [-0.304760, -0.303857] | 8.95e-70 | 1.86e-09 | 1.3e-08 | -236.609 | No |
| Secondary | M4 SGD | SHAKF | -59.1955% | -1.963326 | [-1.985605, -1.944084] | 3.66e-45 | 1.86e-09 | 1.3e-08 | -33.331 | No |
| Secondary | M4 Adam (B=1) | Oracle IEKF (N=10) | +0.3325% | 0.004467 | [0.004173, 0.005029] | 1.5e-19 | 1.86e-09 | 1.3e-08 | 3.987 | Yes |
| Secondary | M4 Adam (B=1) | PSCDAKF (N=10) | -6.0817% | -0.087293 | [-0.090472, -0.084437] | 1.34e-30 | 1.86e-09 | 1.3e-08 | -10.197 | No |
| Secondary | M4 SGD (B=1) | Oracle IEKF (N=10) | +1.0994% | 0.014772 | [0.013686, 0.015994] | 1.03e-20 | 1.86e-09 | 1.3e-08 | 4.505 | No |

Both adjusted tests detect differences at the 5% level in all 18 comparisons, yet **9 of 18** point estimates lie inside the practical margin. For example, pooled M4 SGD is 0.0888% below IEKF and 0.3345% above UKF. The small between-seed spread of paired differences can produce a large standardized effect even for a small ARMSE change. On the matched streams, M4 Adam is 0.3325% above IEKF and 6.0817% below PSCDAKF.

![Paired 30-seed Lorenz ARMSE differences vs Oracle IEKF and D3 GNSS quality-gate sensitivity](../assets/figures/fig10_multiseed_and_gate.png)
*Fig. 10. (a) Paired 30-seed ARMSE percentage differences with normalized BCa 95% CIs relative to Oracle IEKF; (b) i2Nav-WHU D3 receiver quality-gate sensitivity (detailed in Section 6). `SHAKF (tuned)` (`53.6–232.6 m`) is omitted from panel (b) for y-axis legibility.*

### 1.3 Historical v1.0.0 five-seed pilot

The [pilot summary](../results/metrics/lorenz_unit_noise_summary.csv) retains the original seeds `42, 1024, 2025, 3407, 7777` for traceability. These results are separate from the confirmatory sample. In the unit-noise protocols, M4 SGD targets $`0.25I_3`$ at initialization, while M4 Adam and M1–M3 target $`I_3`$. Small random head weights can perturb the initial outputs. Section 2 tests exact matched starts.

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

![Lorenz-63 state tracking and x1 uncertainty bands](../assets/figures/fig3_lorenz_states_and_error.png)
*Fig. 3. Seed-42 Lorenz-63 state tracking over 400 steps and $`x_1`$ estimation error comparing model $`\pm 2\text{ SD}`$ against empirical $`\pm 2\text{ SD}`$.*

![Lorenz-63 NEES, NIS, innovation ACF, and 95% covariance ellipses](../assets/figures/fig4_nees_nis_consistency.png)
*Fig. 4. Seed-42 consistency diagnostics: (a) NEES and (b) NIS 95% $`\chi^2`$ coverage, (c) $`x_1`$ innovation autocorrelation, and (d) 2D posterior 95% covariance ellipses.*

![Offline M1-M3 validation loss and online M4 covariance and ARMSE convergence](../assets/figures/fig6_m1_m4_and_training.png)
*Fig. 6. Single-seed results (`seed 42`): (a) Offline M1–M3 validation NLL trajectories, (b) online M4 Canonical diagonal $`Q/R`$ variance estimates from $`0.25I_3`$, and (c) cumulative online ARMSE.*

## 2. Mis-specified initialization robustness (5×5 $`(\alpha,\beta)`$ grid, fixed $`q^2=r^2=1`$, matched starts)

The [initialization grid](../configs/lorenz/init_robustness.yaml) varies $`Q_0=\alpha I_3`$ and $`R_0=\beta I_3`$ independently over $`\{0.01,0.1,1,10,100\}`$. Every adaptive method receives the same starting scales. Each cell reuses the five pilot seeds with 100 trajectories of 2,000 steps per seed. The known-noise IEKF is repeated as a reference. The 125 cell–seed runs per method share data across starts.

The [raw records](../results/metrics/lorenz_init_robustness_raw.csv) and [cell summaries](../results/metrics/lorenz_init_robustness_summary.csv) count failures against all 125 attempts. ARMSE, ratios and final diagonal ALE summarize **successful runs only**. Each ratio divides a run’s ARMSE by its matched IEKF ARMSE before aggregation.

| Method | Success | Failed | Mean ARMSE | Mean ratio | Median ratio | Mean final ALE(Q) | Mean final ALE(R) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle IEKF | 125/125 | 0/125 | 1.3547 | 1.0000× | 1.0000× | 0.0000 | 0.0000 |
| M4 (Cholesky+SGD) | 95/125 | 30/125 | 1.9774 | 1.4596× | 1.2083× | 0.6162 | 0.6689 |
| M4 (LogDiag+Adam) | 125/125 | 0/125 | 1.4479 | 1.0688× | 1.0478× | 0.0667 | 0.0803 |
| PSCDAKF | 125/125 | 0/125 | 1.4877 | 1.0982× | 1.0845× | 0.1278 | 0.1247 |
| PICDAKF | 125/125 | 0/125 | 1.7975 | 1.3269× | 1.2387× | 0.4590 | 0.6079 |
| VBAKF | 125/125 | 0/125 | 2.0716 | 1.5292× | 1.2759× | — | 0.9508 |
| SHAKF | 125/125 | 0/125 | 2.6981 | 1.9917× | 1.9761× | 0.5917 | 0.9590 |

M4 Cholesky+SGD failed **30/125** runs with `FloatingPointError`. All five seeds failed in each of six high-$`\alpha`$/low-$`\beta`$ cells, $`(1,0.01)`$, $`(10,0.01)`$, $`(10,0.1)`$, $`(100,0.01)`$, $`(100,0.1)`$ and $`(100,1)`$. Its **1.4596×** mean ratio covers **95/125** runs and excludes those six difficult cells.

### Attainment and persistence

A step qualifies when both diagonal ALE values are at most 0.10. VBAKF reports only the measurement covariance, so its criterion uses R alone. The IEKF satisfies the criterion by construction. The three columns count runs that complete any 100 consecutive qualifying steps, qualify throughout the final 100 steps, or incur zero violations after their first qualifying window, respectively.

| Method | First 100-step attainment | Final 100 steps satisfied | No subsequent violation |
| --- | ---: | ---: | ---: |
| Oracle IEKF | 125/125 | 125/125 | 125/125 |
| M4 (Cholesky+SGD) | 17/125 | 15/125 | 15/125 |
| M4 (LogDiag+Adam) | 104/125 | 46/125 | 16/125 |
| PSCDAKF | 0/125 | 0/125 | 0/125 |
| PICDAKF | 0/125 | 0/125 | 0/125 |
| VBAKF (R only) | 25/125 | 0/125 | 0/125 |
| SHAKF | 0/125 | 0/125 | 0/125 |

For M4 LogDiag+Adam, **104/125** runs reached the threshold for 100 steps, **46/125** satisfied it throughout the final window, and **16/125** stayed within it from first confirmation through step 2,000. Online Adam continues updating after attainment. The first count measures potentially transient reachability, and even the strictest count establishes persistence only through the observed horizon.

![Mis-specified initialization robustness heatmaps, corner ALE traces, and convergence counts](../assets/figures/fig9_init_robustness.png)
*Fig. 9. 5×5 mis-specified initialization grid: (a–c) ARMSE ratios vs Oracle IEKF, (d–e) corner diagonal ALE traces for M4 LogDiag+Adam, and (f) attainment/failure counts across 125 runs.*

## 3. 5×5 Multi-Decade Noise Regime Grid (25 Cells × 5 Seeds)

Data from [`results/metrics/lorenz_noise_grid_5x5.csv`](../results/metrics/lorenz_noise_grid_5x5.csv)

| Method | Completed Cells | Failed Runs | Median Ratio to Oracle IEKF | Mean Ratio to Oracle IEKF |
|---|---:|---:|---:|---:|
| Oracle UKF | 25/25 | 0/125 | 0.996× | 0.924× |
| Oracle IEKF (Joseph) | 25/25 | 0/125 | 1.000× | 1.000× |
| M4 Stabilized (`LogDiag+Adam`, Joseph) † | 25/25 | 0/125 | **1.090×** | **1.681×** |
| M4 Canonical (`Cholesky+SGD`) † | 25/25 | 0/125 | 1.394× | 2.675× |
| PICDAKF (Cheng et al., 2025) | 25/25 | 0/125 | 1.535× | 3.848× |
| VBAKF (Huang et al., 2018) | 25/25 | 0/125 | 1.702× | 2.299× |

Here the true variances vary over $`\{0.001,0.01,0.1,1,10\}`$ with 50 trajectories of 1,000 steps per seed. Ratios compare cell means to the Joseph IEKF in that cell. All six methods completed every cell, though M4 LogDiag+Adam reached 10.18× the reference in the worst cell.

![5x5 multi-decade true-noise grid heatmaps relative to Oracle IEKF](../assets/figures/fig5_noise_grid_heatmaps.png)
*Fig. 5. 5×5 true-noise grid ($`q^2, r^2 \in \{0.001, \dots, 10\}`$): (a) Oracle IEKF ARMSE and (b–d) ARMSE ratios for M4 Canonical, M4 Stabilized, and PICDAKF.*

## 4. Architecture Sensitivity Ablation (5 Seeds, Online M4)

Data from [`results/metrics/lorenz_arch_ablation.csv`](../results/metrics/lorenz_arch_ablation.csv)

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

The zero-hidden-layer Cholesky+SGD mean and SD use the two successful seeds.

## 5. Compute Scaling Benchmark (12 Online M4 Tasks, $`N=100, T=500`$, `float64`)

Data from [`results/metrics/lorenz_compute_benchmark.csv`](../results/metrics/lorenz_compute_benchmark.csv)

The reference workstation used an Intel Core Ultra 9 275HX, 32 GB RAM and an NVIDIA GeForce RTX 5080 Laptop GPU with 16 GB memory.

| Backend | Workers | Tasks | Wall Time (s) | Throughput (tasks/s) | Speedup vs. GPU |
|---|---:|---:|---:|---:|---:|
| CPU (1 worker, single-threaded BLAS) | 1 | 12 | 23.70 | 0.51 | 3.16× |
| **CPU (4 workers)** | **4** | **12** | **12.39** | **0.97** | **6.04×** |
| CPU (8 workers) | 8 | 12 | 13.42 | 0.89 | 5.58× |
| CPU (12 workers) | 12 | 12 | 13.91 | 0.86 | 5.38× |
| GPU (RTX 5080 Laptop GPU, 1 stream) | 1 | 12 | 74.81 | 0.16 | 1.00× |

Timings include trajectory synthesis. The 6.04× speedup compares four CPU workers with a single GPU stream for these small sequential recursions. The benchmark did not batch independent runs on the GPU.

![M4 architecture sensitivity ablation and CPU vs GPU throughput benchmark](../assets/figures/fig7_architecture_and_efficiency.png)
*Fig. 7. (a) M4 hidden-layer architecture sensitivity (Section 4) and (b) sequential $`3 \times 3`$ AKF throughput across multi-worker CPU and single-stream GPU backends (Section 5).*

## 6. 21-state GNSS/INS navigation results

### Validation and comparison protocol

The [66-candidate search](../results/metrics/gins_baseline_tuning.csv) used a separate synthetic validation trajectory (seed 101, 150 s, outage 60–85 s). Validation and test share the motion model but use distinct noise realizations and outage schedules. The search had no access to synthetic test data or D2/D3. It minimized `pos_3d` within each family, breaking ties by `outage_pos_3d`, and froze the winners in [tuned_baselines.yaml](../configs/navigation/tuned_baselines.yaml).

| Family | Candidates | Selected ID | Validation 3D RMSE (m) |
| --- | ---: | --- | ---: |
| VBAKF | 18 | VBAKF-15 | 0.6333 |
| PICDAKF | 12 | PICDAKF-01 | 0.6288 |
| SHAKF | 18 | SHAKF-15 | 9.4047 |
| IAKF | 18 | IAKF-16 | 202.9226 |

**Tuned** ports use physically block-scaled process priors. **Legacy** ports use isotropic priors and the original settings. The archive has no legacy IAKF run. INS-only uses dead reckoning. KF(Ref) uses nominal sensor noise. The three fixed mismatch controls isolate different assumptions.

- `KF(Mis-100x)` scales both process and measurement noise by 100. Equal scaling preserves their ratio. Exact gain invariance also requires scaling the prior covariance, which the runner leaves unchanged.
- `KF(Mis-Asym)` uses `q_scale=100` and `r_scale=0.01`. This models asymmetric sensor miscalibration while retaining physical covariance structure.
- `KF(Mis-I)` sets $`Q_d=I_{21}`$ and $`R=I_3`$. This legacy strawman assigns the same variance across incompatible units.

Each dataset contributes one deterministic trajectory. The columns report full, outage and recovery 3D position RMSE, maximum 3D error (all in metres), and recorded elapsed seconds. Outage windows span raw GNSS epoch gaps of at least 5 s. Recovery includes the next 20 s after each gap, excluding any outage samples. Timing varies across runs.

### Synthetic test (seed 42, 120 s, outage 50–70 s)

Neural-AKF M4 (21d) has the lowest full-trajectory error in the [synthetic results](../results/metrics/gins_synthetic_summary.csv) at **0.39 m**.

| Method | `pos_3d` | `outage_pos_3d` | `recovery_pos_3d` | `peak_pos_3d` | `elapsed_sec` |
| --- | ---: | ---: | ---: | ---: | ---: |
| INS-only | 93.023 | 34.295 | 80.293 | 240.462 | 1.1 |
| KF(Ref) | 0.480 | 0.796 | 0.500 | 1.547 | 1.7 |
| KF(Mis-100x) | 0.433 | 0.656 | 0.496 | 1.234 | 1.6 |
| KF(Mis-Asym) | 2.522 | 5.733 | 0.780 | 11.215 | 1.7 |
| KF(Mis-I) | 487.116 | 1137.509 | 17.454 | 2460.238 | 1.7 |
| Neural-AKF M4 (21d) | 0.391 | 0.464 | 0.491 | 0.909 | 3.0 |
| Neural-AKF M4 (18d) | 0.512 | 0.890 | 0.502 | 1.764 | 2.1 |
| VBAKF (tuned) | 0.883 | 1.871 | 0.551 | 3.742 | 1.7 |
| PICDAKF (tuned) | 0.843 | 1.790 | 0.512 | 3.812 | 3.2 |
| SHAKF (tuned) | 5.738 | 13.322 | 0.798 | 28.025 | 1.5 |
| IAKF (tuned) | 5902.441 | 446.885 | 5125.959 | 15686.521 | 2.4 |
| VBAKF (legacy) | 11.908 | 27.767 | 0.953 | 69.501 | 1.8 |
| PICDAKF (legacy) | 8.540 | 19.900 | 0.827 | 47.203 | 2.6 |
| SHAKF (legacy) | 43.706 | 102.055 | 1.169 | 242.873 | 2.1 |

### i2Nav-WHU D2 (353 s, multiple outages)

In the [public-data results](../results/metrics/gins_i2nav_summary.csv), with the default `0.05^2` RTK measurement prior (`init_r_scale=0.05**2`), tuned PICDAKF narrowly leads D2 at **1.022 m**, followed by KF(Ref) at **1.023 m** and M4 (21d) at **1.066 m**. As a route-specific common-prior diagnostic given the **exact same `r0 = 0.25` initial measurement variance prior** as validation-tuned `PICDAKF` and `VBAKF`, `Neural-AKF M4 (21d, r0=0.25)` reaches **0.851 m** on this D2 route (below `KF(Ref)` and the tuned classical baselines). This demonstrates route-specific prior sensitivity under matched settings, not proof of statistical miscalibration in the default `0.05^2` RTK prior: improved trajectory RMSE alone does not establish covariance calibration without innovation-consistency analysis (e.g., NEES/NIS).

| Method | `pos_3d` | `outage_pos_3d` | `recovery_pos_3d` | `peak_pos_3d` | `elapsed_sec` |
| --- | ---: | ---: | ---: | ---: | ---: |
| INS-only | 27866.009 | 25629.024 | 33285.425 | 63806.609 | 20.9 |
| KF(Ref) | 1.023 | 1.428 | 0.663 | 4.224 | 23.6 |
| KF(Mis-100x) | 2.279 | 1.434 | 0.673 | 12.366 | 19.9 |
| KF(Mis-Asym) | 3.238 | 4.943 | 0.898 | 26.193 | 20.4 |
| KF(Mis-I) | 69.121 | 106.728 | 2.312 | 572.720 | 27.3 |
| Neural-AKF M4 (21d) | 1.066 | 1.552 | 0.652 | 5.300 | 34.7 |
| Neural-AKF M4 (21d, r0=0.25) | 0.851 | 1.204 | 0.517 | 3.665 | 18.4 |
| Neural-AKF M4 (18d) | 1.567 | 2.351 | 0.676 | 11.564 | 28.9 |
| VBAKF (tuned) | 1.296 | 1.878 | 0.772 | 5.930 | 23.7 |
| PICDAKF (tuned) | 1.022 | 1.473 | 0.669 | 3.790 | 25.5 |
| SHAKF (tuned) | 12.215 | 18.744 | 2.524 | 84.384 | 18.8 |
| IAKF (tuned) | 457.570 | 388.599 | 605.176 | 1184.559 | 24.8 |
| VBAKF (legacy) | 32.859 | 50.734 | 1.336 | 291.326 | 26.1 |
| PICDAKF (legacy) | 28.213 | 43.558 | 1.317 | 241.336 | 36.1 |
| SHAKF (legacy) | 43.281 | 66.720 | 4.784 | 298.174 | 21.4 |

### i2Nav-WHU D3 (736 s, 56 s outage, 5.0 m gate)

With the default `0.05^2` RTK prior, M4 (21d) leads the adaptive methods at **5.138 m in 41.6 s**, followed by tuned PICDAKF at **6.060 m in 109.7 s** and tuned VBAKF at **7.294 m**. Under the common `r0 = 0.25` prior shared with tuned `PICDAKF`/`VBAKF`, the route-specific diagnostic control `Neural-AKF M4 (21d, r0=0.25)` improves to **4.090 m in 49.5 s**, below `KF(Ref)` (`4.522 m`) and the tuned classical baselines on this route; however, fixed `KF(Mis-100x)` remains lowest on gated D3 at `3.109 m` (`3.11 m`). As above, trajectory RMSE changes under a common prior are diagnostic and do not by themselves prove statistical calibration.

| Method | `pos_3d` | `outage_pos_3d` | `recovery_pos_3d` | `peak_pos_3d` | `elapsed_sec` |
| --- | ---: | ---: | ---: | ---: | ---: |
| INS-only | 178904.510 | 156059.236 | 182230.365 | 377563.404 | 71.1 |
| KF(Ref) | 4.522 | 7.066 | 20.443 | 26.391 | 56.7 |
| KF(Mis-100x) | 3.109 | 4.093 | 10.666 | 14.194 | 42.6 |
| KF(Mis-Asym) | 30.806 | 48.487 | 167.817 | 223.819 | 42.2 |
| KF(Mis-I) | 3641.054 | 5051.697 | 20405.653 | 27856.655 | 47.1 |
| Neural-AKF M4 (21d) | 5.138 | 8.592 | 24.174 | 30.984 | 41.6 |
| Neural-AKF M4 (21d, r0=0.25) | 4.090 | 6.408 | 17.245 | 22.065 | 49.5 |
| Neural-AKF M4 (18d) | 12.760 | 20.235 | 68.297 | 90.907 | 39.4 |
| VBAKF (tuned) | 7.294 | 12.241 | 36.764 | 47.513 | 48.3 |
| PICDAKF (tuned) | 6.060 | 9.091 | 30.706 | 40.705 | 109.7 |
| SHAKF (tuned) | 232.564 | 331.340 | 1297.220 | 1795.235 | 52.0 |
| IAKF (tuned) | 789.429 | 463.146 | 481.550 | 2071.440 | 36.7 |
| VBAKF (legacy) | 185.324 | 270.007 | 1029.361 | 1410.453 | 50.4 |
| PICDAKF (legacy) | 92.050 | 134.822 | 510.624 | 696.172 | 64.9 |
| SHAKF (legacy) | 1398.159 | 1976.813 | 7800.027 | 10790.712 | 41.1 |

![21-state GNSS/INS navigation results across synthetic, D2, and D3 benchmarks](../assets/figures/fig8_gnss_ins_navigation.png)
*Fig. 8. 21-state GNSS/INS results: (a) D3 56 s outage profile, (b) legacy isotropic vs validation-tuned block-scaled baselines, (c) 120 s synthetic comparison, and (d) paired D2/D3 route RMSE.*

### D3 quality-gate sensitivity ablation

The [gate sweep](../results/metrics/gins_d3_gate_ablation.csv) varies the maximum allowed receiver-reported position standard deviation across axes. Column headers show accepted/rejected fixes. Entries are full-trajectory 3D position RMSE in metres.

| Method | None (679/0) | 5.0 m (660/19) | 2.0 m (571/108) |
| --- | ---: | ---: | ---: |
| KF(Ref) | 3.13 | 4.52 | 5.67 |
| Neural-AKF M4 (21d) | 3.73 | 5.14 | 7.15 |
| Neural-AKF M4 (18d) | 6.29 | 12.76 | 16.45 |
| VBAKF (tuned) | 7.20 | 7.29 | 7.84 |
| PICDAKF (tuned) | 3.73 | 6.06 | 8.53 |
| SHAKF (tuned) | 91.47 | 232.56 | 53.62 |

All six methods improve without gating relative to the default 5.0 m gate. The diagnostic `M4 (21d, r0=0.25)` control is not included in the D3 gate sweep. Ungated M4 (21d) and tuned PICDAKF tie at **3.73 m** to two decimals (3.73147 and 3.73067 m, respectively). SHAKF performs best at 2.0 m among its three settings. This sensitivity limits conclusions about rankings and gate selection on other recordings.
