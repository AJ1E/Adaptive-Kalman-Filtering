# Adaptive-Kalman-Filtering

This PyTorch implementation of adaptive Kalman filtering learns process and measurement noise covariances from innovations without state labels and evaluates them on Lorenz-63 and 21-state GNSS/INS navigation.

[![CI](https://github.com/AJ1E/Adaptive-Kalman-Filtering/actions/workflows/ci.yml/badge.svg)](https://github.com/AJ1E/Adaptive-Kalman-Filtering/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**English** | [简体中文](README_CN.md)

[Quick Start](#quick-start) · [Methodology](#methodology) · [Benchmarks](#core-benchmarks) · [Reproduce](#reproducing-experiments-levels-14) · [Docs](#documentation--repository-layout)

![Lorenz-63 trajectory estimates, paired errors and navigation through a GNSS outage](assets/figures/fig2_hero_overview.png)

**Fig. 2.** (a) Online M4 Canonical (Neural-MLE AKF) tracks Lorenz-63 over 400 steps. (b) Paired ARMSE differences relative to known-noise Oracle IEKF across 30 seeds.<br>
(c) 3D position error on i2Nav-WHU D3 (736 s route) during a 56 s GNSS outage (`415–471 s`); error keeps growing until `~491 s` because the 5 m quality gate rejects degraded post-outage fixes.

**Highlights**

- **Lorenz-63** · Across 30 seeds, M4 Canonical averages 1.3534 Euclidean ARMSE, 0.09% below known-noise IEKF (1.3546).
- **Initialization** · M4 LogDiag+Adam completes all 125 runs across 0.01×–100× starting scales; 16/125 stay within tolerance after first attainment.
- **Single-stream adaptation** · With a separate network per matched stream ($`N=10`$), M4 LogDiag+Adam scores 1.3480 ARMSE (+0.33% vs. IEKF, −6.08% vs. PSCDAKF; `N = 10` batch lowers RMSE ~0.8% via `sqrt` concavity).
- **Navigation** · Under the common `r_0 = 0.25` prior shared with tuned classical baselines, a diagnostic `M4 (21d, r0=0.25)` control reaches 0.851 m on D2 and 4.09 m on gated D3 (vs. default `0.05^2` M4 `1.066 m` / `5.14 m` and tuned PICDAKF `1.022 m` / `6.06 m`), though fixed `KF(Mis-100x)` remains lowest on gated D3 (`3.11 m`) and all navigation results are single-route (`n = 1`) evaluations.

## Quick Start

Both demos generate their own data on CPU (Python 3.10+, PyTorch 2.1+).

```sh
git clone https://github.com/AJ1E/Adaptive-Kalman-Filtering.git
cd Adaptive-Kalman-Filtering
python -m venv .venv
```

Activate with `source .venv/bin/activate` (Linux/macOS) or `.\.venv\Scripts\Activate.ps1` (PowerShell). For a lightweight CPU-only PyTorch wheel, install `pip install torch --index-url https://download.pytorch.org/whl/cpu` first.

```sh
pip install -e .
python examples/quickstart_lorenz.py
python experiments/navigation/run_synthetic_gins.py --duration 30 --out-dir outputs/smoke
```

The Level 1 Lorenz demo (~5 s) prints ARMSE and saves `outputs/quickstart_lorenz.png`. The synthetic GNSS/INS smoke test (~8 s) covers 30 s before the outage (use Level 3 for the 120 s run). Sequential $`3\times 3`$ Kalman recursions are CPU-bound: 4-worker CPU outperforms single-stream RTX 5080 GPU by 6.04× ([Fig. 7b](docs/results.md)). Timings vary by hardware.

## Methodology

![Observation inputs, covariance network, differentiable filter and innovation loss](assets/figures/fig1_architecture.png)

A small neural network learns $`(Q_k,R_k)`$ from observations via an **innovation pseudo-likelihood** objective (Gaussian NLL surrogate) through a differentiable Kalman filter [1], supporting offline training (M1–M3) and causal online adaptation (M4) over a window $`\mathcal W`$ via Cholesky or bounded log-variance heads.

$$
\mathcal{L}(\theta)=\frac{1}{2B}\sum_{i=1}^{B}\sum_{k\in\mathcal W}
\left[m\ln(2\pi)+\ln\det S_{ik}+e_{ik}^{\top}S_{ik}^{-1}e_{ik}\right].
$$

For stream $`i`$ at step $`k`$, $`e_{ik}`$ is the $`m`$-dimensional innovation and $`S_{ik}`$ its covariance. [Derivation and 21-state error dynamics](docs/methodology.md)

## Core Benchmarks

[Full tables, paired tests and Figs. 3–10](docs/results.md) · [Archived metrics](results/metrics/)

### Lorenz-63 confirmatory benchmark (30 seeds)

The Lorenz-63 runs [2] use seeds 101–130, $`q^2=r^2=1`$, $`N=100`$ trajectories, $`T=2000`$ steps and `float64`. Each M4 update pools all trajectories ($`B=100`$). ARMSE averages Euclidean RMSE over time. Intervals estimate the mean across seeds.

| Online method | ARMSE (mean ± SD) | 95% CI | Δ vs. Oracle IEKF |
|---|---:|---:|---:|
| Oracle UKF [4] | 1.3488 ± 0.0015 | [1.3483, 1.3494] | −0.42% |
| Oracle IEKF | 1.3546 ± 0.0015 | [1.3540, 1.3551] | — |
| M4 Canonical (Cholesky+SGD) | **1.3534 ± 0.0016** | [1.3527, 1.3540] | **−0.09%** |
| M4 Stabilized (LogDiag+Adam) | 1.3616 ± 0.0079 | [1.3587, 1.3646] | +0.52% |
| PSCDAKF [6] | 1.4458 ± 0.0034 | [1.4445, 1.4471] | +6.73% |
| PICDAKF [6] | 1.5795 ± 0.0115 | [1.5752, 1.5838] | +16.61% |
| VBAKF [5] | 1.6577 ± 0.0015 | [1.6571, 1.6582] | +22.38% |
| SHAKF [3] | 3.3167 ± 0.0590 | [3.2947, 3.3387] | +144.85% |

Oracle IEKF and UKF are known-noise approximations, not theoretical optima; **bold** marks the lowest adaptive ARMSE, though Oracle UKF (`1.3488`) is lower. M4 Canonical initializes at $`0.25I_3`$ and Stabilized at $`I_3`$; in [paired comparisons](results/metrics/lorenz_unit_noise_paired_stats.csv), Canonical (−0.09%) lies inside the ±0.5% descriptive margin vs. IEKF while Stabilized (+0.52%) falls just outside (point-estimate margin, not equivalence). On matched single-stream runs ($`N=10, B=1`$), M4 LogDiag+Adam scores 1.3480 vs. IEKF 1.3436 (+0.33%) and PSCDAKF 1.4353 (−6.08%)—smaller batch $`N=10`$ shifts sample RMSE downward ~0.8% via `sqrt` concavity (Oracle IEKF `1.3436` vs. `1.3546` at $`N=100`$). [Offline M1–M3](docs/results.md)

### Robustness to mis-specified initialization

With $`q^2=r^2=1`$ fixed, the 5×5 grid varies $`Q_0=\alpha I_3`$ and $`R_0=\beta I_3`$ independently from 0.01× to 100×, reusing 5 seeds per cell.

![ARMSE ratios across starting scales and trajectories of diagonal covariance error](assets/figures/fig9_init_robustness.png)

A step qualifies when both diagonal ALE values (base 10) are ≤ 0.10. Columns count runs qualifying for any 100 consecutive steps, the final 100 steps, or never exceeding 0.10 after first attainment.

| Method | Failures | Median ratio | Any 100-step window | Final 100 steps | No later violation |
|---|---:|---:|---:|---:|---:|
| M4 LogDiag+Adam | 0/125 | 1.055× | 104/125 | 46/125 | 16/125 |
| M4 Cholesky+SGD | 30/125 | 1.208× | 17/125 | 15/125 | 15/125 |
| PSCDAKF | 0/125 | 1.085× | 0/125 | 0/125 | 0/125 |

Each ratio divides ARMSE by the matched Oracle IEKF; we report the median of [cell medians](results/metrics/lorenz_init_robustness_summary.csv) (pooled median is 1.0478× for LogDiag+Adam). Cholesky+SGD failed all 5 seeds in 6 high-$`\alpha`$/low-$`\beta`$ cells (95 completed runs).

### 21-state GNSS/INS navigation with validation-tuned baselines

![GNSS/INS errors on the synthetic trajectory and i2Nav-WHU D2 and D3](assets/figures/fig8_gnss_ins_navigation.png)

A disjoint synthetic validation run (seed 101) froze [baseline settings](configs/navigation/tuned_baselines.yaml), excluding synthetic test (seed 42) and i2Nav-WHU D2/D3 [7]. Block-scaled tuning cut RMSE vs. legacy isotropic ports by 3.5×–27.6× (7.6× synthetic SHAKF, 25.4× D3 VBAKF). `M4 (21d)` adapts the 21-state error covariance directly (`M4 (18d)` maps 18-axis IMU driving noise via $`G_k`$).

| Full-route 3D position RMSE (m) | Synthetic | D2 | D3 (5 m gate) |
|---|---:|---:|---:|
| INS-only | 93.023 | 27,866.009 | 178,904.51 |
| KF(Ref) | 0.480 | 1.023 | 4.52 |
| KF(Mis-100x) | 0.433 | 2.279 | 3.11 |
| KF(Mis-Asym) | 2.522 | 3.238 | 30.81 |
| KF(Mis-I) | 487.116 | 69.121 | 3,641.05 |
| M4 (21d) | **0.391** | 1.066 | 5.14 |
| M4 (21d, r0=0.25) | — | 0.851 | 4.09 |
| M4 (18d) | 0.512 | 1.567 | 12.76 |
| PICDAKF (tuned) | 0.843 | 1.022 | 6.06 |
| VBAKF (tuned) | 0.883 | 1.296 | 7.29 |
| SHAKF (tuned) | 5.738 | 12.215 | 232.56 |

**Bold** marks lowest adaptive RMSE on Synthetic. Unbolded `M4 (21d, r0=0.25)` is a diagnostic common-prior control sharing tuned PICDAKF/VBAKF's `r0=0.25` prior (`—` on Synthetic: `init_r_scale=0.16`), not an overall winner—fixed `KF(Mis-100x)` hits `3.11 m` on gated D3. `Mis-100x` scales $`Q,R`$ by 100×, `Mis-Asym` shifts $`Q/R`$ by $`10^4\times`$ ($`100Q, 0.01R`$), `Mis-I` uses identity matrices.

- **D2 (353 s)** · With default `0.05^2` prior, `M4 (21d)` scores 1.066 m vs. tuned PICDAKF 1.022 m and `KF(Ref)` 1.023 m. Under the shared `r0=0.25` prior, this route-specific common-prior diagnostic reaches 0.851 m on D2—an RMSE reduction under matched prior on this route, not formal proof of statistical covariance calibration.
- **D3 (736 s)** · With the 5 m gate, `M4 (21d)` scores 5.14 m in 37.6 s vs. 6.06 m in 62.7 s for tuned PICDAKF; the `r0=0.25` diagnostic reaches 4.09 m in 40.0 s (vs. `KF(Ref)` 4.52 m), but fixed `KF(Mis-100x)` remains lowest at 3.11 m and `r0=0.25` is absent from the gate sweep. During outages/rejections, pure INS propagates and M4 freezes covariance updates. [Removing the gate](results/metrics/gins_d3_gate_ablation.csv) brings default `M4 (21d)` and tuned PICDAKF to 3.73 m.
- **Practical selection** · Prefer `M4 LogDiag+Adam` on the Lorenz initialization grid (`0/125` failures across 0.01×–100× starts) and `M4 Canonical` for near-unit Lorenz estimation. For 21-state navigation, `M4 (21d)` leads default-prior adaptive runs only on the tested routes and gate settings (synthetic and D3 5 m gate with default `0.05^2` prior); tuned `PICDAKF`/`VBAKF` are the non-neural choices.

## Reproducing Experiments (Levels 1–4)

| Level | Scope | Approximate time |
|---|---|---|
| 1 | Lorenz CPU demo | 5 s |
| 2 | Tests, archive checks, short GNSS/INS run | Minutes |
| 3 | Pilot, noise grid, architecture, timing, full synthetic test | Tens of minutes |
| 4 | Level 3 plus 30 seeds, initialization grid, tuning, D2/D3 and gate sweep | Hours |

These frozen-setting runs write to `outputs/`. See the [full protocol](docs/experiments.md) for retuning and the D2/D3 download (~45 MB, SHA-256 verified).

```sh
pip install -e ".[dev]"
python -m pytest -q
python scripts/verify_reproducibility.py --repo-root .
python scripts/generate_figures.py --metrics-dir results/metrics --out-dir outputs/figures --expect-count 9

python experiments/navigation/run_synthetic_gins.py --out-dir outputs/nav
python experiments/lorenz/run_multiseed_stats.py --out-dir outputs/lorenz
python experiments/lorenz/run_init_robustness.py --out-dir outputs/lorenz
python scripts/download_i2nav_data.py --subset d2_d3 --out-dir data/raw/i2nav
python experiments/navigation/run_i2nav_gins.py --datasets D2 D3 --run-gate-ablation --out-dir outputs/nav
```

[CI](.github/workflows/ci.yml) runs Ruff, 103 pytest checks, smoke tests, archive checks and Figs. 2–10 regeneration on Ubuntu and Windows.

## Documentation & Repository Layout

| Guide | Contents |
|---|---|
| [Methodology](docs/methodology.md) | Filter equations, NLL, M1–M4 |
| [Experiments](docs/experiments.md) | Environments, seeds, commands |
| [Results](docs/results.md) | Tables, inference, Figs. 3–10 |
| [Implementation notes](docs/implementation_notes.md) | Metrics, stability, baseline provenance |
| [Data preparation](docs/data_preparation.md) | Generators, downloads, file formats |
| [Limitations](docs/limitations.md) | Assumptions and failure cases |

```text
src/akf/ · configs/ · examples/ · experiments/ · scripts/ · tests/ · docs/ · results/metrics/ · assets/figures/
```

## Key Limitations

- Scoring the input observation makes the NLL a pseudo-likelihood; low RMSE does not prove covariance recovery.
- LogDiag omits cross-covariances and differs in optimizer/Joseph update (reaching 10.18× IEKF error on the worst noise-grid cell).
- A shared M4 network couples batch trajectories, limiting independent-trial NEES/NIS interpretation.
- Each navigation test is one deterministic route; synthetic val/test share motion equations, and gradients stop at feedback correction.

[Interpretation and failure modes](docs/limitations.md)

## References, Citation & License

- [1] R. E. Kalman, [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552), *J. Basic Eng.*, 1960.
- [2] E. N. Lorenz, [Deterministic Nonperiodic Flow](https://doi.org/10.1175/1520-0469%281963%29020%3C0130:DNF%3E2.0.CO%3B2), *J. Atmos. Sci.*, 1963.
- [3] A. P. Sage and G. W. Husa, Adaptive Filtering with Unknown Prior Statistics, *Proc. JACC*, pp. 760–769, 1969.
- [4] E. A. Wan and R. van der Merwe, [The Unscented Kalman Filter for Nonlinear Estimation](https://doi.org/10.1109/ASSPCC.2000.882463), *IEEE AS-SPCC*, 2000.
- [5] Y. Huang et al., [A Novel Adaptive Kalman Filter With Inaccurate Process and Measurement Noise Covariance Matrices](https://doi.org/10.1109/TAC.2017.2730480), *IEEE Trans. Autom. Control*, 2018.
- [6] Y. Cheng et al., [An Online Exploratory Maximum Likelihood Estimation Approach to Adaptive Kalman Filtering](https://doi.org/10.1109/JAS.2024.125001), *IEEE/CAA J. Autom. Sinica*, 2025.
- [7] i2Nav Group, Wuhan University, [KF-GINS](https://github.com/i2Nav-WHU/KF-GINS) & [KF-GINS-Matlab](https://github.com/i2Nav-WHU/KF-GINS-Matlab) (D2/D3).

Baselines are independent implementations (SHAKF approximate; tuned PICDAKF uses a modified schedule). Cite v1.1.0 via [CITATION.cff](CITATION.cff). [MIT License](LICENSE); upstream terms govern i2Nav-WHU data.
