# Methodology

## 1. Problem Formulation

Consider a discrete-time nonlinear state-space model with unknown process noise covariance $`Q_k \succ 0`$ and measurement noise covariance $`R_k \succ 0`$:

$$
\begin{aligned}
x_k &= F_k(x_{k-1}) x_{k-1} + w_k, \qquad w_k \sim \mathcal{N}(0, Q_k), \\
z_k &= H_k x_k + v_k, \qquad\qquad\;\; v_k \sim \mathcal{N}(0, R_k),
\end{aligned}
$$

where $`x_k \in \mathbb{R}^n`$ is the latent state and $`z_k \in \mathbb{R}^m`$ is the noisy observation. Given a lightweight neural covariance estimator $`\mathcal{F}_\theta : z_k \mapsto (Q_k, R_k)`$ (or $`z_{1:T} \mapsto (Q, R)`$ in M1) parameterized by weights $`\theta`$, the filter propagates state estimates and error covariances via the Kalman recursion using the linearized transition matrix $`F_k \triangleq \Phi(\hat{x}_{k-1}^+)`$:

$$
\begin{aligned}
\hat{x}_k^- &= F_k \hat{x}_{k-1}^+, & P_k^- &= F_k P_{k-1}^+ F_k^\top + Q_k, \\
e_k &= z_k - H_k \hat{x}_k^-, & S_k &= H_k P_k^- H_k^\top + R_k, \\
K_k &= P_k^- H_k^\top S_k^{-1}, & \hat{x}_k^+ &= \hat{x}_k^- + K_k e_k.
\end{aligned}
$$

Two posterior covariance update forms are supported explicitly:
- **Standard form** (`joseph=False`): $`P_k^+ = (I - K_k H_k) P_k^-`$
- **Joseph stabilized form** (`joseph=True`): $`P_k^+ = (I - K_k H_k) P_k^- (I - K_k H_k)^\top + K_k R_k K_k^\top`$

## 2. Unsupervised Gaussian Innovation Objective

Without access to ground-truth states $`x_k`$, the neural covariance estimator is optimized by minimizing the Gaussian innovation negative log-likelihood (NLL) surrogate over a window $`\mathcal{W}`$:

$$
\mathcal{L}(\theta) = \frac{1}{B} \sum_{i=1}^{B} \sum_{k \in \mathcal{W}} \frac{1}{2} \left( m \ln(2\pi) + \ln |S_k^{(i)}| + (e_k^{(i)})^\top (S_k^{(i)})^{-1} e_k^{(i)} \right).
$$

Both $`\ln|S_k|`$ and $`e_k^\top S_k^{-1} e_k`$ are evaluated from a single Cholesky factorization $`S_k = L_S L_S^\top`$ (`torch.linalg.cholesky_ex` + `torch.cholesky_solve`), avoiding explicit matrix inversion and rejecting any non-SPD innovation covariance (`NaN` guard). Note that because step-wise modes (M2–M4) condition $`(Q_k, R_k)`$ on the current observation $`z_k`$ and M1 conditions on $`z_{1:T}`$, $`\mathcal{L}(\theta)`$ functions as a Gaussian innovation pseudo-likelihood surrogate rather than a strictly normalized conditional density (see [Limitations](limitations.md)).

## 3. Strictly Positive-Definite Covariance Parameterizations

`CovarianceActor` maps inputs through a two-hidden-layer ReLU MLP `(h1, h2)` with dual linear heads (`head_q`, `head_r`) and supports four SPD mappings:

| Parameterization | Output Dim (3D) | Mathematical Form | Intended Role |
|---|---:|---|---|
| `cholesky` | $`6 + 6 = 12`$ | $`L`$ lower-triangular, $`\text{diag}(L) = \text{Softplus}(u_{\text{diag}}) + \varepsilon`$, $`\Sigma = L L^\top`$ | Canonical full SPD covariance estimation |
| `diagonal_sq` | $`3 + 3 = 6`$ | $`\Sigma = \text{diag}((\text{Softplus}(u) + \varepsilon)^2)`$ | Constrained diagonal ablation |
| `diagonal` | $`3 + 3 = 6`$ | $`\Sigma = \text{diag}(\text{Softplus}(u) + \varepsilon)`$ | Direct positive variance ablation |
| `log_diag` | $`3 + 3 = 6`$ | $`\Sigma = \text{diag}(\exp(L_{\max}\tanh(u / L_{\max})))`$ | Stabilized multi-decade log-variance variant |

For a two-hidden-layer actor `(h1, h2)`, the exact parameter count is:

$$
C_{\text{sum}} = (d_{\text{in}} + 1) h_1 + (h_1 + 1) h_2 + (h_2 + 1)(d_Q^{\text{out}} + d_R^{\text{out}}).
$$

## 4. Training & Adaptation Regimes (M1–M4)

| Mode | Regime | Actor Input | Gradient Horizon | Updates per Epoch / Pass | Ground Truth Used? |
|---|---|---|---|---|---|
| **M1** | Offline Sequence | Full sequence $`z_{1:T} \in \mathbb{R}^{Tm}`$ | Full sequence $`T`$ | $`1`$ / epoch | Never |
| **M2** | Offline Step | Step observation $`z_k \in \mathbb{R}^{m}`$ | Full sequence $`T`$ | $`1`$ / epoch | Never |
| **M3** | Offline Windowed | Step observation $`z_k \in \mathbb{R}^{m}`$ | TBPTT window $`w`$ | $`\lceil T / w \rceil`$ / epoch | Never |
| **M4** | Online Non-overlapping Window | Step observation $`z_k \in \mathbb{R}^{m}`$ | Successive non-overlapping windows of length $`w`$ (1 pass) | $`\lceil T / w \rceil`$ / pass | Never |

In M3 and M4, $`(\hat{x}_k^+, P_k^+)`$ are detached at window boundaries (truncated backpropagation through time) so computational cost remains $`O(w)`$ per update while preserving state continuity across windows. Offline checkpoint selection (`best_val`) uses **only unsupervised validation NLL**, never test data or ground truth.

## 5. 21-State Loosely-Coupled GNSS/INS Extension

In `akf.systems.navigation`, the error state vector is:

$$
\delta x = \begin{bmatrix} \delta p^n & \delta v^n & \phi^n & b_g & b_a & s_g & s_a \end{bmatrix}^\top \in \mathbb{R}^{21},
$$

propagated at IMU rate (50–200 Hz) via WGS-84 strapdown mechanization with two-sample coning/sculling compensation, and updated at GNSS rate (1 Hz) with lever-arm-compensated NED position residuals $`H = [I_3, 0, -[C_b^n l^b]_\times, 0] \in \mathbb{R}^{3\times 21}`$. Two process-noise mappings are implemented:
- `driving_18d`: predicts an 18-dimensional IMU driving spectral density mapped into 21-state space via $`G Q_c G^\top \Delta t`$ (endpoint or trapezoidal integration across each GNSS interval).
- `direct_21d`: predicts the 21-state segment process covariance directly.

Note on linearization and covariance propagation: in the Lorenz-63 benchmark, the default reference (`Oracle IEKF`) uses pseudo-linearization (`linearization="pseudo"`, evaluating the state-dependent transition matrix $`F(\hat{x}_{k-1}^+)`$ at detached state estimates without an iterative measurement loop, matching the learned filter's propagation; full analytic Jacobian linearization `linearization="full_jacobian"` is also provided in `akf.systems.lorenz`). In the 21-state GNSS/INS runner, neural process covariance is applied via a single-endpoint lumped $`Q\,\Delta t`$ segment update between accepted GNSS updates and initialized with physically scaled 7-block prior variances (`q_block_var`) when `init_q_scale=None`.
