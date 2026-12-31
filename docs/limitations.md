# Limitations and interpretation

## What the Lorenz comparisons establish

**Known-noise references.** Oracle IEKF and UKF receive the true noise covariances. The IEKF uses a state-dependent transition evaluated at the current estimate, and the UKF approximates propagation with sigma points. Neither defines a theoretical optimum for this nonlinear problem. The generator uses a matrix exponential (`expm`). Default `Oracle UKF` also propagates with `expm` (not Taylor-5), whereas `IEKF`, `M1`–`M4` and the `Taylor-5 UKF control` use fifth-order truncated Taylor propagation (`taylor5`); the 30-seed control in [results](results.md) finds `Oracle UKF (taylor5)` matches `expm` to six decimals. A small ARMSE advantage over IEKF cannot establish optimal filtering or exact covariance identification.

**Objective and identification.** In M2–M4 the actor reads $`z_k`$ before scoring its innovation. Consequently $`S_k`$ depends on the observation being scored. M1 uses the entire sequence. The Gaussian innovation objective is a pseudo-likelihood whose normalization error has not been quantified. Reducing this objective need not reduce state RMSE. Diagonal ALE also leaves cross-covariances untested.

**Baseline covariance and tuning scope.** Classical Lorenz coordinate-descent baselines (`PSCDAKF`, `PICDAKF`, `SCDAKF`, `ICDAKF`) estimate diagonal covariances only with fixed literature hyperparameters, whereas `M4 Canonical` estimates full Cholesky covariances.

**Information available per update.** Pooled M4 ($`B=100`$) learns from 100 trajectories at once. This shared actor couples the trajectories, so nominal independent-trial NEES/NIS bands are diagnostic. Single-stream M4 ($`B=1`$) learns from each stream alone. The matched $`N=10`$ IEKF and PSCDAKF rows use exactly those ten trajectories per seed. Comparing these results directly with the 100-trajectory rows changes both the information budget and the evaluation sample. Inference uses 30 paired seeds. The ±0.5% band describes point estimates and provides no formal equivalence test.

## Numerical stability and persistence

**Failure isolation.** The default [Kalman update](../src/akf/filters/kalman.py) masks invalid innovation covariances per trajectory. Valid rows keep their forward results while the failed row receives non-finite outputs. A non-finite pooled loss can still stop optimization for the entire run. Row isolation therefore cannot guarantee successful training.

**Changing noise and changing starts are distinct tests.** Both M4 variants completed the 25-cell true-noise grid. The worst LogDiag+Adam cell still reached 10.18× the IEKF ARMSE. The diagonal parameterization restricts the learned covariance structure, and the variants also differ in optimizer and covariance update. This comparison cannot isolate the effect of any one change. In the architecture ablation, zero-hidden-layer Cholesky+SGD failed on three of five seeds.

Holding true noise fixed and varying initial covariances produced a different failure pattern. Cholesky+SGD failed on all five seeds in six cells, leaving **95/125** runs for its 1.4596× mean ratio. This conditional summary omits the hardest starts. Reusing five seeds across 25 starts also means the 125 runs are dependent: 5 reused seeds per cell give an exact (two-sided) 95% Clopper–Pearson upper failure-rate bound of `52.18%` for `0/5` cells, and the 125 runs across cells are not independent Bernoulli trials.

**Transient attainment.** With LogDiag+Adam, 104/125 runs attained 100 consecutive steps with both diagonal ALE values at most 0.10. Only 46/125 satisfied the final 100 steps, and 16/125 had no later violation after first attainment. Adam continues adapting. Even uninterrupted satisfaction through step 2,000 leaves behavior beyond the observation horizon unknown.

## Navigation scope and controls

**One trajectory per dataset.** Synthetic, D2 and D3 each supply one deterministic run per method and setting. Samples along the route are temporally dependent. These comparisons provide neither between-route uncertainty nor population-level significance. On D2 the difference between tuned PICDAKF and KF(Ref) is under a millimetre of 3D RMSE. Recorded runtimes also depend on the machine and load.

**Validation and test share motion equations.** The 66-candidate search used only a synthetic validation trajectory (seed 101, 150 s). The synthetic test (seed 42, 120 s) has different noise and a different outage schedule, but uses the same vehicle motion model. The synthetic generator initializes position, velocity and attitude from truth with a nonzero prior covariance. Generalization to unfamiliar motion and initial alignment errors remains untested by this split. D2/D3 were excluded from tuning. The selected parameters are conditional on the tested grids, and legacy isotropic ports differ in both priors and settings.

**Noise controls.** `KF(Mis-100x)` preserves the process-to-measurement noise ratio. Exact gain invariance requires a correspondingly scaled prior. Here $`P_0`$ remains fixed, so transient differences can affect the trajectory. `KF(Mis-Asym)` changes relative weighting while retaining physical structure (`q_scale=100`, `r_scale=0.01`). The legacy `KF(Mis-I)` strawman uses $`Q_d=I_{21}`$ across states with different units and $`R=I_3`$. Its errors provide little evidence about realistic calibration errors.

**Segment-adaptive measurement noise.** Segment-adaptive navigation baselines (`segment_adaptive=True`) estimate internal adaptive `R` matrices (full $`3\times 3`$ for SHAKF/IAKF/VBAKF, diagonal for PICDAKF/Neural-M4) in `segment_update` rather than using the receiver's time-varying `R_k = diag(sigma_GNSS,k^2)` applied by `KF(Ref)`. They therefore do not directly track epoch-wise receiver-reported measurement accuracy.

**Closed-loop feedback and outages.** Neural covariance gradients span a window of GNSS updates. The navigation correction is detached before strapdown mechanization, so gradients do not traverse the full nonlinear feedback loop. A single process-noise contribution per accepted GNSS interval approximates noise accumulation across long gaps.

**Receiver gate sensitivity.** On D3, disabling the default 5 m gate improved full-route RMSE for all six methods in the [gate sweep](../results/metrics/gins_d3_gate_ablation.csv). The 5 m adaptive leader, M4 (21d), and tuned PICDAKF both round to 3.73 m ungated. The 2 m gate gave SHAKF its lowest error. Selecting a threshold from these results would reuse test data. A deployment rule needs independent evaluation across receiver conditions.
