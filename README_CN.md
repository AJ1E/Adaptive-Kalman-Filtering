# Adaptive-Kalman-Filtering

本项目基于 PyTorch 实现自适应卡尔曼滤波，利用新息学习过程噪声和量测噪声的协方差，训练无需状态真值，并在 Lorenz-63 系统和 21 维 GNSS/INS 组合导航中评估滤波性能。

[![CI](https://github.com/AJ1E/Adaptive-Kalman-Filtering/actions/workflows/ci.yml/badge.svg)](https://github.com/AJ1E/Adaptive-Kalman-Filtering/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) | **简体中文**

[快速开始](#快速开始) · [方法原理](#方法原理) · [核心基准](#核心基准) · [复现实验](#复现实验-14-级) · [技术文档](#技术文档与仓库结构)

![Lorenz-63 轨迹估计、配对误差及 GNSS 失锁期间的导航表现](assets/figures/fig2_hero_overview.png)

**图 2.** (a) 在线 M4 标准版（Neural-MLE AKF）在 Lorenz-63 系统上的 400 步状态跟踪。(b) 30 个随机种子下各方法相对已知噪声 Oracle IEKF 的 ARMSE 配对差异。<br>
(c) i2Nav-WHU D3（全程 736 s）在 56 s GNSS 失锁（`415–471 s`）期间的 3D 位置误差；因 5 m 接收机质量门限拒收重捕初期低质量定位，误差持续上升至约 `491 s` 后迅速收敛。

**主要结果**

- **Lorenz-63**　M4 标准版在 30 个种子下的平均欧氏 ARMSE 为 1.3534，比已知噪声 IEKF（1.3546）低 0.09%。
- **初值失配**　噪声初始尺度覆盖 0.01×–100×，M4 LogDiag+Adam 完成全部 125 次运行，16/125 在首次达标后未再超限。
- **单流自适应**　10 条独立轨迹各自更新网络时，M4 LogDiag+Adam 的 ARMSE 为 1.3480（较 IEKF +0.33%，较 PSCDAKF −6.08%；较小的 `N = 10` 评估批量经 `sqrt` 凹性使样本 RMSE 偏低约 0.8%）。
- **组合导航**　在与调参经典基线共用的 `r_0 = 0.25` 先验下，诊断性对照 `M4 (21d, r0=0.25)` 在 D2 达到 0.851 m、在门限 D3 达到 4.09 m（默认 `0.05^2` 的 M4 为 `1.066 m` / `5.14 m`，调参 PICDAKF 为 `1.022 m` / `6.06 m`）；但固定参数 `KF(Mis-100x)` 在门限 D3 上仍最低（`3.11 m`），且所有导航结果均为单条确定性路线（`n = 1`）评估。

## 快速开始

两个示例均在 CPU 上生成数据并运行（需 Python 3.10+ 与 PyTorch 2.1+）。

```sh
git clone https://github.com/AJ1E/Adaptive-Kalman-Filtering.git
cd Adaptive-Kalman-Filtering
python -m venv .venv
```

在 Linux/macOS 上用 `source .venv/bin/activate`、Windows PowerShell 中用 `.\.venv\Scripts\Activate.ps1` 激活环境。若需轻量 CPU 版 PyTorch，可先执行 `pip install torch --index-url https://download.pytorch.org/whl/cpu`。

```sh
pip install -e .
python examples/quickstart_lorenz.py
python experiments/navigation/run_synthetic_gins.py --duration 30 --out-dir outputs/smoke
```

第 1 级 Lorenz 示例约需 5 s，输出 ARMSE 并保存 `outputs/quickstart_lorenz.png`。合成 GNSS/INS 冒烟测试约需 8 s，覆盖失锁前 30 s（完整 120 s 见第 3 级）。串行 $`3\times 3`$ 卡尔曼递推受限于 CPU 调度：4 进程 CPU 吞吐较单流 RTX 5080 GPU 快 6.04×（[图 7b](docs/results.md)）。实际耗时取决于硬件。

## 方法原理

![观测输入、协方差估计网络、可微滤波器与新息损失函数](assets/figures/fig1_architecture.png)

小型神经网络根据观测值构造正定协方差 $`(Q_k,R_k)`$（Cholesky 因子或有界对数方差），经可微卡尔曼滤波器 [1] 最小化高斯**新息伪似然（innovation pseudo-likelihood）**代理目标，支持窗口 $`\mathcal W`$ 内的离线训练（M1–M3）与因果在线自适应（M4）。

$$
\mathcal{L}(\theta)=\frac{1}{2B}\sum_{i=1}^{B}\sum_{k\in\mathcal W}
\left[m\ln(2\pi)+\ln\det S_{ik}+e_{ik}^{\top}S_{ik}^{-1}e_{ik}\right].
$$

对第 $`i`$ 条轨迹的第 $`k`$ 步，$`e_{ik}`$ 表示 $`m`$ 维新息，$`S_{ik}`$ 为其协方差。[公式推导与 21 维误差动力学](docs/methodology.md)

## 核心基准

[完整表格、配对检验与图 3–10](docs/results.md) · [实验指标存档](results/metrics/)

### Lorenz-63 验证性实验（30 个随机种子）

Lorenz-63 实验 [2] 采用随机种子 101–130，$`q^2=r^2=1`$，每个种子生成 $`N=100`$ 条轨迹，每条 $`T=2000`$ 步，采用 `float64` 精度。M4 每次更新汇总全部轨迹（$`B=100`$）。ARMSE 为逐步欧氏 RMSE 的时间平均值，置信区间针对跨种子均值。

| 在线方法 | ARMSE（均值 ± 标准差） | 95% 置信区间 | 相对 Oracle IEKF 的变化 |
|---|---:|---:|---:|
| Oracle UKF [4] | 1.3488 ± 0.0015 | [1.3483, 1.3494] | −0.42% |
| Oracle IEKF | 1.3546 ± 0.0015 | [1.3540, 1.3551] | — |
| M4 Canonical (Cholesky+SGD) | **1.3534 ± 0.0016** | [1.3527, 1.3540] | **−0.09%** |
| M4 Stabilized (LogDiag+Adam) | 1.3616 ± 0.0079 | [1.3587, 1.3646] | +0.52% |
| PSCDAKF [6] | 1.4458 ± 0.0034 | [1.4445, 1.4471] | +6.73% |
| PICDAKF [6] | 1.5795 ± 0.0115 | [1.5752, 1.5838] | +16.61% |
| VBAKF [5] | 1.6577 ± 0.0015 | [1.6571, 1.6582] | +22.38% |
| SHAKF [3] | 3.3167 ± 0.0590 | [3.2947, 3.3387] | +144.85% |

Oracle IEKF 和 UKF 均为已知噪声的近似非线性滤波，不代表理论最优界；表中**粗体**标出自适应方法中最低的 ARMSE，而已知噪声 Oracle UKF（`1.3488`）更低。M4 标准版与稳定版的初始协方差目标分别为 $`0.25I_3`$ 与 $`I_3`$；在相对 IEKF 的[配对比较](results/metrics/lorenz_unit_noise_paired_stats.csv)中，标准版（−0.09%）落在 ±0.5% 描述性边界内，而稳定版（+0.52%）略超出该边界（仅描述点估计，非等效检验）。在单流测试上（$`N=10, B=1`$），M4 LogDiag+Adam 为 1.3480，较 IEKF（1.3436）+0.33%，较 PSCDAKF（1.4353）−6.08%——较小的评估批量 $`N=10`$ 会因 `sqrt` 凹性使样本 RMSE 下移约 0.8%（Oracle IEKF：`1.3436` 对比 $`N=100`$ 时的 `1.3546`）。[离线 M1–M3](docs/results.md)

### 初始协方差失配下的鲁棒性

固定 $`q^2=r^2=1`$，在 5×5 网格上独立改变 $`Q_0=\alpha I_3`$ 与 $`R_0=\beta I_3`$ 的初始尺度，范围为 0.01× 至 100×，每格复用相同的 5 个种子。

![不同初始尺度下的 ARMSE 比值及协方差对角元素误差随时间的变化](assets/figures/fig9_init_robustness.png)

当两组协方差对角元素的平均绝对对数误差（ALE，以 10 为底）均 ≤ 0.10 时达标。末三列统计曾连续 100 步达标、最后 100 步达标、首次达标后未再超限的次数。

| 方法 | 数值失败 | 中位比值 | 连续 100 步达标 | 最后 100 步达标 | 首次达标后未再超限 |
|---|---:|---:|---:|---:|---:|
| M4 LogDiag+Adam | 0/125 | 1.055× | 104/125 | 46/125 | 16/125 |
| M4 Cholesky+SGD | 30/125 | 1.208× | 17/125 | 15/125 | 15/125 |
| PSCDAKF | 0/125 | 1.085× | 0/125 | 0/125 | 0/125 |

比值以同条件下 Oracle IEKF 为分母，表内为[各网格中位比值](results/metrics/lorenz_init_robustness_summary.csv)的中位数（合并全部运行时 LogDiag+Adam 为 1.0478×）。Cholesky+SGD 在 $`\alpha`$ 相对 $`\beta`$ 偏大的 6 个网格上全部 5 个种子数值失败（仅 95 次完成）。

### 21 维 GNSS/INS 组合导航与验证集调参

![合成轨迹及 i2Nav-WHU D2、D3 上的 GNSS/INS 导航误差](assets/figures/fig8_gnss_ins_navigation.png)

在独立合成验证轨迹（种子 101）上搜索并[固定基线参数](configs/navigation/tuned_baselines.yaml)，未动用合成测试（种子 42）或 D2/D3 [7]。分块定标先验与调参相比各向同性旧版将 RMSE 降低 3.5×–27.6×（合成 SHAKF 7.6×、D3 VBAKF 25.4×）。`M4 (21d)` 直接自适应 21 维误差协方差，`M4 (18d)` 经 $`G_k`$ 映射 18 维 IMU 驱动噪声。

| 全程 3D 位置 RMSE（m） | 合成轨迹 | D2 | D3（5 m 门限） |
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

**粗体**标出合成轨迹上最低的自适应 RMSE；未加粗的 `M4 (21d, r0=0.25)` 行为路线特异的诊断性共先验对照（与调参 PICDAKF/VBAKF 共用 `r0=0.25` 初始量测方差先验；合成轨迹因采用 `init_r_scale=0.16` 记为 `—`），并非总冠军：固定参数 `KF(Mis-100x)` 在门限 D3 上达到 `3.11 m`。`Mis-100x` 将 $`Q,R`$ 同放大 100×，`Mis-Asym` 将 $`Q/R`$ 偏移 $`10^4\times`$（$`100Q, 0.01R`$），`Mis-I` 为非物理单位阵。

- **D2（353 s）**　默认 `0.05^2` RTK 先验下，`M4 (21d)` 为 1.066 m，调参 PICDAKF 为 1.022 m，`KF(Ref)` 为 1.023 m。在与调参基线共用的 `r0=0.25` 先验下，该路线特异的共先验诊断对照达到 0.851 m——这仅说明该路线在匹配先验下的 RMSE 改善，不构成协方差统计标定的形式化证明。
- **D3（736 s）**　5 m 门限下，默认 `M4 (21d)` 为 5.14 m / 37.6 s，调参 PICDAKF 为 6.06 m / 62.7 s；`r0=0.25` 诊断对照为 4.09 m / 40.0 s（优于 `KF(Ref)` 的 4.52 m），但固定 `KF(Mis-100x)` 仍以 3.11 m 最低，且 `r0=0.25` 未纳入门限扫描。失锁或拒收期间仅做纯惯导编排并冻结协方差更新。[取消门限](results/metrics/gins_d3_gate_ablation.csv)后默认 `M4 (21d)` 与调参 PICDAKF 均降至 3.73 m。
- **选型建议**　跨量级未知初始尺度下的 Lorenz 初值网格优先 `M4 LogDiag+Adam`（0.01×–100× 起始下 `0/125` 失败），近单位噪声 Lorenz 估计优先 `M4 Canonical`；21 维导航中，`M4 (21d)` 仅在所测路线与门限设置（默认 `0.05^2` 先验、合成与 D3 5 m 门限）下领跑默认先验自适应方法，经典非神经基线可选调参 `PICDAKF`/`VBAKF`。

## 复现实验 1–4 级

| 级别 | 实验内容 | 预计耗时 |
|---|---|---|
| 1 | Lorenz CPU 示例 | 5 s |
| 2 | 测试、存档校验、短时 GNSS/INS | 数分钟 |
| 3 | 先导、噪声网格、结构消融、计时、合成轨迹 | 数十分钟 |
| 4 | 第 3 级 + 30 种子、初值网格、调参、D2/D3、门限消融 | 数小时 |

以下固定参数命令将结果写入 `outputs/`。[完整流程](docs/experiments.md)包含调参与 D2/D3 下载（~45 MB，SHA-256 校验）。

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

[CI](.github/workflows/ci.yml) 在 Ubuntu/Windows 执行 Ruff、103 项 pytest 测试、冒烟测试、存档校验与图 2–10 重绘。

## 技术文档与仓库结构

| 文档 | 内容 |
|---|---|
| [方法原理](docs/methodology.md) | 滤波方程、NLL 与 M1–M4 |
| [实验方案](docs/experiments.md) | 环境、种子与命令 |
| [实验结果](docs/results.md) | 表格、统计推断与图 3–10 |
| [实现说明](docs/implementation_notes.md) | 指标、数值稳定性与基线来源 |
| [数据准备](docs/data_preparation.md) | 数据生成、下载与文件格式 |
| [局限性](docs/limitations.md) | 实验假设与失败情形 |

```text
src/akf/          # 滤波器、模型、系统、训练、评估
configs/          # 方案与固定参数
examples/         # 快速示例
experiments/      # Lorenz 与导航实验
scripts/          # 下载、校验与绘图
tests/            # pytest
docs/             # 技术文档
results/metrics/  # CSV、JSON、NPZ
assets/figures/   # PNG、SVG、PDF、Typst
```

## 主要局限

- 目标函数读入待评分观测值，属伪似然；状态误差小不证明协方差恢复准确。
- LogDiag 仅估计对角元素，且优化器/更新形式不同（真实噪声网格最差格点达 IEKF 的 10.18×）。
- 共享 M4 网络耦合批内轨迹，限制独立试验 NEES/NIS 区间解读。
- 各导航数据集仅含单条确定性轨迹；合成验证与测试共用运动模型，梯度止于反馈校正。

[结果解读与失败情形](docs/limitations.md)

## 参考文献、引用与许可

- [1] R. E. Kalman, [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552), *J. Basic Eng.*, 1960.
- [2] E. N. Lorenz, [Deterministic Nonperiodic Flow](https://doi.org/10.1175/1520-0469%281963%29020%3C0130:DNF%3E2.0.CO%3B2), *J. Atmos. Sci.*, 1963.
- [3] A. P. Sage and G. W. Husa, Adaptive Filtering with Unknown Prior Statistics, *Proc. JACC*, pp. 760–769, 1969.
- [4] E. A. Wan and R. van der Merwe, [The Unscented Kalman Filter for Nonlinear Estimation](https://doi.org/10.1109/ASSPCC.2000.882463), *IEEE AS-SPCC*, 2000.
- [5] Y. Huang et al., [A Novel Adaptive Kalman Filter With Inaccurate Process and Measurement Noise Covariance Matrices](https://doi.org/10.1109/TAC.2017.2730480), *IEEE Trans. Autom. Control*, 2018.
- [6] Y. Cheng et al., [An Online Exploratory Maximum Likelihood Estimation Approach to Adaptive Kalman Filtering](https://doi.org/10.1109/JAS.2024.125001), *IEEE/CAA J. Autom. Sinica*, 2025.
- [7] i2Nav Group, Wuhan University, [KF-GINS](https://github.com/i2Nav-WHU/KF-GINS) & [KF-GINS-Matlab](https://github.com/i2Nav-WHU/KF-GINS-Matlab) (D2/D3).

各基线均为独立实现（SHAKF 为近似，调参导航 PICDAKF 调整了更新顺序）。引用 v1.1.0 见 [CITATION.cff](CITATION.cff)。本仓库采用 [MIT 许可](LICENSE)，i2Nav-WHU 数据遵循上游条款。
