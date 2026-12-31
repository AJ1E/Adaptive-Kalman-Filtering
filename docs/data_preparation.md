# Data Preparation & Public Dataset Guide

## 1. Experiment 1: 3D Chaotic Lorenz Attractor (Self-Contained)

All Lorenz datasets are generated deterministically on the fly by `akf.systems.lorenz.generate_lorenz_dataset` using state-dependent matrix-exponential propagation $`\exp(A(x_{k-1})\Delta t)`$ with $`\Delta t = 0.02`$, $`x_0 = (1, 1, 1)^\top`$, $`P_0 = 100 I_3`$. Two disjoint seed sets are used: the 5 historical pilot seeds `{42, 1024, 2025, 3407, 7777}` and the 30 confirmatory seeds `101–130` (with offline dataset offset `+10000` and actor initialization offset `+20000` in [multiseed_30.yaml](../configs/lorenz/multiseed_30.yaml)). No external download is required.

## 2. Experiment 2A: Synthetic 21-State GNSS/INS (Self-Contained)

`akf.systems.navigation.generate_synthetic_gins_dataset` generates 50 Hz IMU + 1 Hz GNSS ground-vehicle trajectories with smooth curved dynamics, realistic MEMS IMU biases/random walks, and a configurable GNSS outage using the exact same column format as public i2Nav-WHU datasets. Two independent splits are used:
- **Test trajectory** (`seed=42`, `120 s` duration, `20 s` GNSS outage from `50–70 s`): run directly via:

```bash
python experiments/navigation/run_synthetic_gins.py
```

- **Validation trajectory** (`seed=101`, `150 s` duration, `25 s` GNSS outage from `60–85 s`): independent trajectory used solely by `experiments/navigation/tune_nav_baselines.py` to freeze classical baseline hyperparameters in [tuned_baselines.yaml](../configs/navigation/tuned_baselines.yaml).

## 3. Experiment 2B: Public i2Nav-WHU Vehicle GNSS/INS Datasets

Large raw navigation recordings (~205 MB total) are **not redistributed** inside this Git repository. They are publicly hosted by the i2Nav group (Wuhan University):

| ID | Upstream Repository | IMU Grade | Duration | GNSS Profile |
|---|---|---|---|---|
| **D1** | [i2Nav-WHU/KF-GINS](https://github.com/i2Nav-WHU/KF-GINS) | Leador-A15 | 3363 s | Open-sky RTK |
| **D2** | [i2Nav-WHU/KF-GINS-Matlab](https://github.com/i2Nav-WHU/KF-GINS-Matlab) (`dataset2`) | ADIS16465 | 353 s | Multiple outages (up to 28 s) |
| **D3** | [i2Nav-WHU/KF-GINS-Matlab](https://github.com/i2Nav-WHU/KF-GINS-Matlab) (`dataset3`) | ADIS16465 | 736 s | Long 56 s GNSS outage |
| **D4** | [i2Nav-WHU/awesome-gins-datasets](https://github.com/i2Nav-WHU/awesome-gins-datasets) | ADIS16465 | 1615 s | Continuous RTK (causal alignment) |

### Automated Download with SHA-256 Verification (`D1`–`D3`)

`scripts/download_i2nav_data.py` automates download and SHA-256 verification for **D1, D2, and D3**. Dataset **D4** (`awesome-gins-datasets`) is configured in `configs/navigation/i2nav_datasets.yaml` for manual download from its upstream repository.

```bash
# Download D2 & D3 (~45 MB, fast)
python scripts/download_i2nav_data.py --out-dir data/raw/i2nav --subset d2_d3

# Run benchmark
python experiments/navigation/run_i2nav_gins.py --data-dir data/raw/i2nav --datasets D2 D3
```

### Expected File Formats
- **IMU (`*.txt`, 7 columns)**: `[t_s, dtheta_x, dtheta_y, dtheta_z (rad), dvel_x, dvel_y, dvel_z (m/s)]`
- **GNSS (`*.txt` / `*.pos`, 7 or 13 columns)**: `[t_s, lat_deg, lon_deg, h_m, std_N, std_E, std_D (m)]`
- **Reference Truth (`truth.nav`, 11 columns)**: `[week, t_s, lat_deg, lon_deg, h_m, vN, vE, vD (m/s), roll, pitch, yaw (deg)]`
