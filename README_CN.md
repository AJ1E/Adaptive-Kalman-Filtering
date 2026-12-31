# Adaptive-Kalman-Filtering

基于 PyTorch 的自适应卡尔曼滤波实现：由小型神经网络输出噪声协方差 $`(Q_k, R_k)`$，仅以新息似然训练、不使用状态真值，并在 Lorenz-63 混沌系统与 21 维 GNSS/INS 导航上与经典自适应滤波方法进行可复现对比。

[![CI](https://github.com/AJ1E/Adaptive-Kalman-Filtering/actions/workflows/ci.yml/badge.svg)](https://github.com/AJ1E/Adaptive-Kalman-Filtering/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[English](README.md) | **简体中文**

<p align="center">
  <img src="assets/figures/fig2_hero_overview.png" alt="四面板结果总览：(a) Lorenz-63 三维轨迹跟踪，(b) 单位噪声在线与离线 ARMSE 对比，(c) 在线对角协方差 ALE 收敛过程，(d) i2Nav-WHU D3 56 秒失锁下的三维位置误差" width="100%">
</p>

*核心结果总览（`fig2_hero_overview`）：(a) 在线 M4 对 Lorenz-63 的三维状态跟踪；(b) 单位噪声欧氏 ARMSE（5 种子均值 ± 95% 置信区间，区分在线 $`T=2000`$ 与离线 $`T=100`$）；(c) 在线对角协方差识别误差（ALE）；(d) i2Nav-WHU D3 数据集在 56 s GNSS 失锁及 5 m 门限下的三维位置误差。*

## 项目概述

经典卡尔曼滤波 [1] 依赖已知的过程噪声协方差 $`Q`$ 与观测噪声协方差 $`R`$。在非线性状态估计与组合导航中，噪声统计特性往往未知、时变或与标称值存在失配。

**Adaptive-Kalman-Filtering (`akf`)** 实现了基于可微卡尔曼滤波的无监督噪声协方差估计，并集成了经典自适应滤波基线。其中 **Neural-MLE AKF** 为本仓库开发的无监督协方差学习实现；经典基线复现了 VBAKF [7] 与探索式坐标下降 MLE 家族 [10]，并提供了 SHAKF [3]、IAKF [5] 与 VBRAKF 的近似实现。整个训练、验证选权与在线适应过程**全程不使用状态真值 $`x_k`$**，仅优化高斯新息负对数似然代理目标，涵盖两类实验基准：

1. **三维混沌 Lorenz-63 系统 [2]**：14 种独立方法（16 组在线/离线配置、5 个固定种子）单位噪声对照、跨四个数量级的 5×5 噪声网格（$`r^2, q^2 \in [10^{-3}, 10]`$）、NEES/NIS 一致性诊断及网络结构与计算吞吐评测。
2. **21 维松组合 GNSS/INS 车载导航 [11]**：WGS-84 捷联惯导机械编排、闭环误差状态卡尔曼滤波（ESKF）、不使用真值的因果粗对准、免下载合成失锁基准，以及公开 i2Nav-WHU 实测车载数据集评测。

### 核心结果速览

- **Lorenz-63 单位噪声（$`q^2 = r^2 = 1`$）**：在线 M4 变体与 Oracle IEKF 的差距在 **0.4%** 以内，与 Oracle UKF [6] 差距在 **0.8%** 以内（欧氏 ARMSE 1.3537 对比 1.3547 / 1.3490），可将失配初值（$`0.25 I`$，$`\mathrm{ALE}_0 = 0.60`$）的协方差误差降至 $`\mathrm{ALE}(Q) = 0.038`$、$`\mathrm{ALE}(R) = 0.0085`$。
- **5×5 多量级噪声网格（$`10^{-3}`$ 至 $`10`$）**：M4 稳定版（`LogDiag+Adam` + Joseph）在 25 格 × 5 种子中 **0/125 数值失败**，相对 Joseph 形式 Oracle IEKF 的中位误差比为 **1.09×**（均值 1.68×；高 $`q^2`$ / 低 $`r^2`$ 最难角点为 3.4–10.2×）。
- **21 维 GNSS/INS 失锁导航**：在公开 i2Nav-WHU D2 与 D3（56 s 失锁）上，Neural-AKF M4 (21d) 的三维位置 RMSE 为 **1.07 m** 与 **5.14 m**，接近标称参考滤波器 `KF(Ref)`（**1.02 m** / **4.52 m**），而参数失配的 `KF(Mis)` 发散至 **69.1 m** / **3641 m**。

### 适用范围与实验前提说明

- 稳定版参数化（`log_diag`）将 $`(Q_k, R_k)`$ 限制为对角矩阵；全协方差估计需使用 `cholesky` 参数化。
- 在单位噪声基准中，离线 M1–M3 与在线 M4 稳定版初始化于 $`Q_0 = R_0 = I`$（与真实协方差一致）；仅 M4 标准版（初始 $`0.25 I`$）及 5×5 噪声网格用于检验从失配初值出发的协方差辨识能力。
- 导航实验中的经典基线（`PICDAKF`、`VBAKF`、`SHAKF`）由 Lorenz 端算法采用默认超参数直接移植而来，未针对车载组合导航做专门调参（详见 [docs/limitations.md](docs/limitations.md)）。

## 核心特性

- **统一 M1–M4 无监督训练与在线适应引擎（`akf.training.NeuralAKFTrainer`）**：支持离线整序列（M1）、离线单步全长（M2）、离线截断窗口 TBPTT（M3）与单遍因果在线滑动窗（M4），全程不使用状态真值。
- **正定（SPD）协方差输出头（`akf.models.CovarianceActor`）**：内置全 Cholesky 下三角参数化（$`L L^\top`$，对角施加 Softplus）、对角消融变体以及面向多量级噪声的受限对数方差参数化（`log_diag`）。
- **可微卡尔曼递推原语（`akf.filters.kalman`）**：单次 Cholesky 分解复用、标准更新与 Joseph 稳定形式显式可配、右除求解保持一致，并内置非正定新息协方差拒绝守卫（`NaN` 拦截）。
- **可追溯的经典自适应基线**：包含 Oracle IEKF/UKF [6]、VBAKF [7]、探索式坐标下降 MLE 家族（`SCDAKF` / `PSCDAKF` / `ICDAKF` / `PICDAKF`）[10]，并对近似实现（`SHAKF` [3]、`IAKF` [5]、`VBRAKF`）显式标注 `implementation_status`。
- **21 维 GNSS/INS 导航套件（`akf.systems.navigation`）**：同时支持 `driving_18d`（18 维 IMU 驱动噪声映射）与 `direct_21d`（21 维状态空间直接建模），内置含 20 s GNSS 失锁的免下载合成轨迹生成器。
- **独立可复现性**：除 i2Nav 数据需下载外，所有核心实验与图表均可在普通 CPU 上复现；`scripts/generate_figures.py` 可直接基于 `results/metrics/` 重绘全部定量图（图 2–8），`assets/figures/fig1_architecture.typ` 提供可编辑 Typst 架构源码。

## 方法框架

<p align="center">
  <img src="assets/figures/fig1_architecture.png" alt="无监督神经最大似然自适应卡尔曼滤波架构图：神经网络输出协方差、可微卡尔曼递推及无状态真值新息似然反传" width="100%">
</p>

轻量级 MLP 协方差估计器 $`\mathcal{F}_\theta : z_k \mapsto (Q_k, R_k)`$`（M1 为 `$`z_{1:T} \mapsto (Q, R)`$`）输出正定协方差矩阵，输入可微卡尔曼滤波递推，并在窗口 `$\mathcal{W}$ 内最小化高斯新息负对数似然代理目标：

$$\mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\sum_{k \in \mathcal{W}} \frac{1}{2}\left(m\ln(2\pi) + \ln|S_k^{(i)}| + (e_k^{(i)})^\top (S_k^{(i)})^{-1} e_k^{(i)}\right),$$

其中 $`e_k = z_k - H_k \hat{x}_k^-`$，$`S_k = H_k P_k^- H_k^\top + R_k`$。完整公式推导与 21 维导航误差动力学见 [docs/methodology.md](docs/methodology.md)。

## 核心实验结果

### 1. Lorenz-63 单位噪声对比（$`q^2 = r^2 = 1.0`$，5 随机种子，`float64`）

代表性在线配置（每行单一方法；含离线 M1–M3 及 SCDAKF/ICDAKF/VBRAKF 的完整 16 组对照表见 [docs/results.md](docs/results.md)）：

| 模式 | 方法 | 欧氏 ARMSE（均值 ± 标准差） | 95% 置信区间（Student-$`t`$） | 分量 ARMSE | 末步 $`\mathrm{ALE}(Q)`$ | 末步 $`\mathrm{ALE}(R)`$ |
|---|---|---:|---:|---:|---:|---:|
| 在线（$`T=2000`$） | Oracle UKF [6] | 1.3490 ± 0.0013 | [1.3473, 1.3507] | 0.7788 | 0.0000 | 0.0000 |
| 在线（$`T=2000`$） | Oracle IEKF | 1.3547 ± 0.0011 | [1.3534, 1.3560] | 0.7821 | 0.0000 | 0.0000 |
| 在线（$`T=2000`$） | M4 标准版（Cholesky+SGD）† | **1.3537 ± 0.0015** | [1.3518, 1.3556] | **0.7816** | **0.0380** | **0.0085** |
| 在线（$`T=2000`$） | M4 稳定版（LogDiag+Adam）† | 1.3591 ± 0.0063 | [1.3513, 1.3669] | 0.7847 | 0.0391 | 0.0292 |
| 在线（$`T=2000`$） | PSCDAKF [10] | 1.4450 ± 0.0065 | [1.4370, 1.4530] | 0.8343 | 0.1271 | 0.1250 |
| 在线（$`T=2000`$） | PICDAKF [10] | 1.5881 ± 0.0087 | [1.5774, 1.5989] | 0.9169 | 0.3981 | 0.4279 |
| 在线（$`T=2000`$） | VBAKF [7] | 1.6581 ± 0.0012 | [1.6566, 1.6596] | 0.9573 | — | 1.3097 |
| 在线（$`T=2000`$） | SHAKF（近似实现）[3] | 3.3466 ± 0.1040 | [3.2175, 3.4757] | 1.9322 | 0.7593 | 0.6102 |

*加粗表示除 Oracle 外同列最优；† 表示本仓库 Neural-MLE AKF 方法。ARMSE 为时间平均 RMSE，ALE 为对角方差的常用对数平均误差（定义详见 [docs/implementation_notes.md](docs/implementation_notes.md)）。*
*初始化说明：离线 M1–M3 与在线 M4 稳定版初始化于 $`Q_0 = R_0 = I`$（与真实噪声重合）；本表中仅 M4 标准版（初始化于 $`0.25 I`$，$`\mathrm{ALE}_0 = 0.60`$）检验从失配初值出发的辨识能力，其余变体的失配辨识测试见第 2 节 5×5 噪声网格。*

### 2. 5×5 多量级噪声网格与统计一致性

<p align="center">
  <img src="assets/figures/fig5_noise_grid_heatmaps.png" alt="5x5 多量级噪声网格热图：Oracle IEKF 参考误差及各自适应方法相对比值" width="100%">
</p>

在 25 格 × 5 种子测试中（每方法 0/125 数值失败），M4 稳定版（`LogDiag+Adam` + Joseph）相对 Joseph 形式 Oracle IEKF 的中位误差比为 **1.09×**（均值 1.68×），低于 M4 标准版（1.39×）、PICDAKF（1.54×）[10] 和 VBAKF（1.70×）[7]。高 $`q^2`$ / 低 $`r^2`$ 角点对所有自适应方法仍具挑战（M4 稳定版为 3.4–10.2×）。

经过约 10 s 初始适应瞬态后，M4 的 NEES 与 NIS 曲线稳定落入名义 95% $`\chi^2`$ 诊断区间内（全程时间步覆盖率 **NEES 78.1% / NIS 77.6%**，对比 Oracle IEKF 的 **NEES 94.2% / NIS 94.5%**；见下方 `fig4_nees_nis_consistency`）。

<details>
<summary>展开查看状态跟踪、NEES/NIS 一致性、训练收敛及结构/算力评测图</summary>

<p align="center">
  <img src="assets/figures/fig3_lorenz_states_and_error.png" alt="Lorenz-63 三轴状态跟踪与误差包络对比" width="96%">
</p>
<p align="center">
  <img src="assets/figures/fig4_nees_nis_consistency.png" alt="平均 NEES、NIS、新息白噪声自相关与二维协方差误差椭圆" width="96%">
</p>
<p align="center">
  <img src="assets/figures/fig6_m1_m4_and_training.png" alt="M1-M3 验证集 NLL、在线 M4 协方差收敛与累计 ARMSE" width="96%">
</p>
<p align="center">
  <img src="assets/figures/fig7_architecture_and_efficiency.png" alt="8 组隐藏层网络敏感性消融与 CPU/GPU 吞吐实测" width="96%">
</p>

</details>

### 3. 21 维松组合 GNSS/INS 车载导航结果

<p align="center">
  <img src="assets/figures/fig8_gnss_ins_navigation.png" alt="21 维 GNSS/INS 导航评测：(a) D3 56 秒失锁误差曲线，(b) 合成轨迹点图，(c) D2 与 D3 对比点图" width="100%">
</p>

| 数据集（三维位置 RMSE） | 纯惯导 INS | KF(Ref) | KF(Mis) | Neural-AKF M4 (21d) † | Neural-AKF M4 (18d) † | PICDAKF（移植） | VBAKF（移植） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 合成轨迹（120 s，20 s 失锁） | 93.02 m | 0.48 m | 487.12 m | **0.39 m** | 0.51 m | 8.54 m | 11.91 m |
| i2Nav-WHU D2（353 s，多段失锁）[11] | — | 1.02 m | 69.12 m | **1.07 m** | 1.57 m | 28.21 m | 32.86 m |
| i2Nav-WHU D3（736 s，56 s 失锁，5 m 门限）[11] | — | 4.52 m | 3641.05 m | **5.14 m** | 12.76 m | 92.05 m | 185.32 m |

*加粗表示除 `KF(Ref)` 外同行最优；† 表示 Neural-MLE AKF。`KF(Ref)` 为采用标称 IMU/GNSS 噪声参数的 ESKF，`KF(Mis)` 为噪声参数失配的同结构 ESKF；每组导航基准为单次确定性运行。D3 失锁结束后约 20 s 内，超出 5 m 接收机不确定度门限的 GNSS 观测会被拒收。各轴位置、速度与航向误差（含 SHAKF）见 [docs/results.md](docs/results.md)。*

## 快速开始

在普通 CPU 上约 5 秒即可完成免外部数据的 Lorenz-63 在线自适应滤波示例：

```bash
git clone https://github.com/AJ1E/Adaptive-Kalman-Filtering.git
cd Adaptive-Kalman-Filtering
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
python examples/quickstart_lorenz.py
```

免下载运行 21 维合成 GNSS/INS 失锁基准（约 8 秒）：

```bash
python experiments/navigation/run_synthetic_gins.py
```

## 环境安装与实验复现

- **依赖环境**：Python 3.10+、PyTorch 2.1+、NumPy 1.24+、SciPy 1.11+、PyYAML、Matplotlib、Pandas。
- **CPU 优先建议**：对于 $`3\times 3`$ 小矩阵串行卡尔曼递推，单线程多进程 CPU 执行可避免大量小规模 CUDA kernel 的启动开销；在 12 组在线任务（$`T=500`$）上，4 进程 CPU 吞吐达到单流 GPU 的 **6.04×**（`12.39 s` 对比 `74.81 s`；跨独立轨迹的 GPU 批量并行未作评测，详见 [docs/implementation_notes.md](docs/implementation_notes.md)）。
- **测试与完整复现命令**：
  ```bash
  pip install -e ".[dev]"
  pytest -v

  python experiments/lorenz/run_unit_noise.py --workers 5 --out-dir results/metrics
  python experiments/lorenz/run_noise_grid.py --workers 8 --out-dir results/metrics
  python experiments/lorenz/run_arch_and_bench.py --workers 6 --out-dir results/metrics

  # 下载公开 i2Nav-WHU D2/D3 数据集（约 45 MB，自动校验 SHA-256）
  python scripts/download_i2nav_data.py --out-dir data/raw/i2nav --subset d2_d3
  python experiments/navigation/run_i2nav_gins.py --data-dir data/raw/i2nav --datasets D2 D3

  # 独立重绘全部定量科研图表（图 2–8）
  python scripts/generate_figures.py --metrics-dir results/metrics --out-dir outputs/figures
  ```

## 技术文档导航

| 文档 | 内容说明 |
|---|---|
| [docs/methodology.md](docs/methodology.md) | 状态空间建模、高斯新息似然代理目标、SPD 输出头、M1–M4 模式与 21 维 ESKF |
| [docs/experiments.md](docs/experiments.md) | 随机种子、时间步长、离散化配置与完整复现命令 |
| [docs/results.md](docs/results.md) | 16 组 Lorenz 完整表、5×5 噪声网格统计、结构消融、导航各轴误差与算力实测 |
| [docs/implementation_notes.md](docs/implementation_notes.md) | RMSE/ARMSE/ALE 公式定义、低噪声稳定性分析、CPU/GPU 缩放与基线溯源 |
| [docs/data_preparation.md](docs/data_preparation.md) | 内置仿真生成器及公开 i2Nav-WHU 数据下载与字段格式 |
| [docs/limitations.md](docs/limitations.md) | 低噪声边界、零隐藏层失稳、伪似然性质、共享网络 NEES 与导航基线移植说明 |

## 仓库目录结构

```text
Adaptive-Kalman-Filtering/
├── configs/                # YAML 实验与数据集配置文件
├── src/akf/
│   ├── models/             # CovarianceActor 与 SPD 参数化（Cholesky, log_diag, diag）
│   ├── filters/            # 可微卡尔曼递推与经典自适应基线
│   ├── systems/            # 三维 Lorenz-63 系统与 21 维 GNSS/INS 捷联 ESKF
│   ├── training/           # 统一 M1–M4 无监督训练器（TBPTT, best_val, cosine LR）
│   ├── evaluation/         # 双口径 RMSE、ALE、卡方 NEES/NIS、ACF 与 Student-t 置信区间
│   └── utils/              # 随机种子、同步计时、I/O 与独立 IEEE 绘图样式
├── experiments/            # 完整复现脚本（lorenz/ 与 navigation/）
├── examples/               # 快速 CPU 示例脚本
├── scripts/                # i2Nav-WHU SHA-256 下载器与独立图表重绘脚本
├── tests/                  # 43 项单元、数值与冒烟测试（CI 自动校验）
├── docs/                   # 方法、协议、结果、工程说明、数据与局限性文档
├── assets/figures/         # 科研图表（PNG/SVG/PDF）与 Typst 矢量架构源码
└── results/metrics/        # 已验证基准数据（CSV/JSON/NPZ）
```

## 可复现性与已知局限

- **固定种子与 CI**：全部实验使用固定种子 `{42, 1024, 2025, 3407, 7777}` 与 `float64` 精度；GitHub Actions（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）在 Ubuntu 与 Windows 上自动执行 `ruff` 检查、43 项 `pytest` 测试、快速示例与图表重绘验证。
- **已知局限**：关于低噪声角点曲率放大、零隐藏层失稳、当前步观测伪似然、共享网络 NEES 诊断、导航闭环反馈截断梯度及导航经典基线未调参移植等边界条件，详见 [docs/limitations.md](docs/limitations.md)。

## 参考文献与致谢

本项目实现或引用了卡尔曼滤波 [1]、变分贝叶斯自适应滤波（Huang 等，2018）[7]、探索式坐标下降 MLE（Cheng 等，2025）[10]、KalmanNet（Revach 等，2022）[8]、DANSE（Ghosh 等，2024）[9] 等公开文献，并感谢武汉大学 i2Nav 课题组开源 [KF-GINS](https://github.com/i2Nav-WHU/KF-GINS) 与 [KF-GINS-Matlab](https://github.com/i2Nav-WHU/KF-GINS-Matlab) 车载导航数据集 [11]。完整 DOI 列表见 [README.md](README.md#references)，软件引用信息见 [CITATION.cff](CITATION.cff)。

## 开源许可

本仓库中的代码、文档与原创实验指标采用 [MIT License](LICENSE) 开源许可协议；外部公开导航数据集（i2Nav-WHU）未包含在仓库中，其使用条款遵循原上游仓库规定。
