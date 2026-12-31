# Contributing to Adaptive-Kalman-Filtering

Thank you for your interest in contributing to this project.

## Development Setup

```bash
git clone https://github.com/AJ1E/Adaptive-Kalman-Filtering.git
cd Adaptive-Kalman-Filtering
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Code Quality & Testing

Before opening a pull request, please make sure unit tests and linting pass:

```bash
pytest
ruff check src tests experiments examples scripts
```

## Scientific Integrity Guidelines

When adding new filters, baselines, or experimental benchmarks:
1. **No ground-truth leakage**: Unsupervised adaptive filters must only consume observations and prior physics during adaptation and model selection.
2. **Explicit protocol separation**: Clearly distinguish canonical algorithmic formulations from stabilized or constrained variants (e.g., full Cholesky vs. diagonal parameterization, standard vs. Joseph covariance update).
3. **Report failures transparently**: Record numerical failures (`NaN`, non-SPD covariance) and seed dispersion (`mean ± std` or 95% CI) rather than cherry-picking seeds.
4. **Reproducible configs**: Provide fixed seeds and YAML configuration files for every reported experiment.
