# Tiered reproduction levels

Run commands from the repository root. Python 3.10 or newer is required. The examples use Python 3.12, CPU PyTorch and the development dependencies in [pyproject.toml](../pyproject.toml). Only the optional GPU timing row requires a CUDA-capable GPU and a compatible PyTorch build.

| Level | Scope | Approximate time after installation | Data and hardware |
| --- | --- | --- | --- |
| 1. Quick Start | One short Lorenz demonstration | ~5 s | CPU, generated data |
| 2. Smoke Test | Tests, archived artifact checks and a short navigation run | A few minutes | CPU, no external datasets |
| 3. Standard Reproduction | Five-seed pilot, noise grid, architecture and timing runs, full synthetic test | Allow tens of minutes | Multicore CPU, optional CUDA, no external datasets |
| 4. Full Reproduction | Level 3 plus 30-seed inference, matched initialization, tuning, D2/D3 and gate sweep | Allow several hours | Multicore CPU, ~45 MB public D2/D3 download |

These are planning estimates. The [compute timings](../results/metrics/lorenz_compute_benchmark.csv) were measured on a Core Ultra 9 275HX with 32 GB RAM and an RTX 5080 Laptop GPU. Recorded method times sum to about 27 minutes for the pilot, 4.17 hours for the confirmatory run and 1.74 hours for the initialization grid. These sums include concurrent work and exclude some setup costs. The sequential D2/D3 runs and gate sweep total about 33 minutes. Actual wall time varies with worker count, processor, numerical libraries and load.

## Environment setup

Choose one setup block. The subsequent commands use the same syntax in **Windows PowerShell and Linux Bash**. For the GPU benchmark, substitute the appropriate CUDA build of PyTorch for the CPU installation line.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

**Linux Bash**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
```

The commands below keep reruns under `outputs/` so the [archived metrics](../results/metrics/) remain available for comparison. The experiment runners normally write to `results/metrics/` when `--out-dir` is omitted.

## Level 1 Quick Start

Generate 30 trajectories of length 300 matching [quickstart.yaml](../configs/lorenz/quickstart.yaml), print error metrics and save a plot:

```sh
python examples/quickstart_lorenz.py --config configs/lorenz/quickstart.yaml --save-plot outputs/quickstart_lorenz.png
```

Equivalent explicit CLI options (`--seed 42 --num-traj 30 --seq-len 300 --save-plot outputs/quickstart_lorenz.png`) run the same demonstration (use explicit flags if running a script build that does not parse `--config`).

Check that the terminal reports ARMSE and that `outputs/quickstart_lorenz.png` exists.

## Level 2 Smoke Test

Run the test suite, verify the shipped artifacts offline and exercise the synthetic 21-state navigation pipeline on a short interval.

```sh
python -m pytest -q
python scripts/verify_reproducibility.py --repo-root .
python experiments/navigation/run_synthetic_gins.py --config configs/navigation/synthetic_demo.yaml --tuned-config configs/navigation/tuned_baselines.yaml --duration 30 --out-dir outputs/smoke
```

The [verifier](../scripts/verify_reproducibility.py) checks CSV structure, recomputes the two unit-noise summaries from raw rows to an absolute tolerance of $`10^{-6}`$, resolves relative documentation links and checks figure headers. Select `--check-metrics`, `--check-links` or `--check-figures` to isolate a failure. It does not rerun filters or validate every reported statistic.

The smoke run ends before the configured 50–70 s outage. Empty outage and recovery fields are expected in `outputs/smoke/gins_synthetic_summary.csv`. Use Level 3 for the published synthetic comparison.

## Level 3 Standard Reproduction

The Lorenz generator uses a state-dependent matrix exponential (`expm`), while the IEKF and learned filters use a fifth-order Taylor approximation (`taylor5`) with $`\Delta t=0.02`$ s. `Oracle UKF` defaults to `propagator="expm"`, and the 30-seed propagator control in [lorenz_propagator_controls_30seed.csv](../results/metrics/lorenz_propagator_controls_30seed.csv) confirms that `Oracle UKF (taylor5)` (`1.348844 ± 0.001511`) matches `Oracle UKF (expm)` (`1.348844 ± 0.001511`) to 6 decimal places (max per-seed difference $`< 10^{-7}`$), ruling out propagator advantage. The runs use `float64`, $`x_0=(1,1,1)^\top`$, $`P_0=100I_3`$, $`H=I_3`$ and seeds `42, 1024, 2025, 3407, 7777`.

```sh
python experiments/lorenz/run_unit_noise.py --config configs/lorenz/unit_noise.yaml --workers 5 --out-dir outputs/repro/results/metrics
python experiments/lorenz/run_noise_grid.py --config configs/lorenz/noise_grid_5x5.yaml --workers 4 --out-dir outputs/repro/results/metrics
python experiments/lorenz/run_arch_and_bench.py --workers 4 --out-dir outputs/repro/results/metrics
python experiments/navigation/run_synthetic_gins.py --config configs/navigation/synthetic_demo.yaml --tuned-config configs/navigation/tuned_baselines.yaml --out-dir outputs/repro/results/metrics
python scripts/verify_reproducibility.py --repo-root outputs/repro --check-metrics
```

- The [pilot](../configs/lorenz/unit_noise.yaml) trains M1–M3 for 500 epochs on 70 of 100 length-100 sequences. Validation NLL selects the checkpoint on 15 more, leaving 15 for testing. M3 uses a 20-step window. Online M4 uses a five-step window on 100 length-2,000 trajectories. Expect 16 summary rows plus seed-42 traces and training curves.
- The [noise grid](../configs/lorenz/noise_grid_5x5.yaml) varies both true variances from 0.001 to 10. Each of the 25 cells uses five seeds, 50 trajectories and 1,000 steps. Expect 150 method–cell summaries.
- The architecture runner defines eight architectures and two variants in code. Its `--workers` option controls the ablation. The separate timing loop always tests 1, 4, 8 and 12 CPU workers, then CUDA if available.
- The [synthetic test](../configs/navigation/synthetic_demo.yaml) uses seed 42, 120 s of motion, a 50 Hz IMU, 1 Hz GNSS and [frozen validation settings](../configs/navigation/tuned_baselines.yaml). Expect 14 methods and the full outage and recovery metrics.

## Level 4 Full Reproduction

Run Level 3 first. The next commands add the confirmatory and robustness experiments, regenerate the validation search in the output directory and use those frozen parameters for all three navigation tests. The synthetic command replaces the Level 3 synthetic rerun in that directory. Keep the settings fixed after validation.

```sh
python experiments/lorenz/run_multiseed_stats.py --config configs/lorenz/multiseed_30.yaml --workers 5 --out-dir outputs/repro/results/metrics
python experiments/lorenz/run_init_robustness.py --config configs/lorenz/init_robustness.yaml --workers 5 --out-dir outputs/repro/results/metrics
python experiments/navigation/tune_nav_baselines.py --workers 4 --out-csv outputs/repro/results/metrics/gins_baseline_tuning.csv --out-yaml outputs/repro/configs/navigation/tuned_baselines.yaml
python experiments/navigation/run_synthetic_gins.py --config configs/navigation/synthetic_demo.yaml --tuned-config outputs/repro/configs/navigation/tuned_baselines.yaml --out-dir outputs/repro/results/metrics
python scripts/download_i2nav_data.py --subset d2_d3 --out-dir data/raw/i2nav
python experiments/navigation/run_i2nav_gins.py --config configs/navigation/i2nav_datasets.yaml --tuned-config outputs/repro/configs/navigation/tuned_baselines.yaml --data-dir data/raw/i2nav --datasets D2 D3 --run-gate-ablation --out-dir outputs/repro/results/metrics
python scripts/verify_reproducibility.py --repo-root outputs/repro --check-metrics
```

To regenerate Figures 2–10 from the archived metrics without downloading navigation data, use the following command. For a complete Level 4 rerun, substitute `outputs/repro/results/metrics` for `results/metrics`.

```sh
python scripts/generate_figures.py --metrics-dir results/metrics --out-dir outputs/figures --expect-count 9
```

To compile the standalone architecture schematic (Figure 1) from [fig1_architecture.typ](../assets/figures/fig1_architecture.typ), run:

```sh
typst compile assets/figures/fig1_architecture.typ assets/figures/fig1_architecture.pdf
```

### What to compare

1. [Confirmatory blocks](../configs/lorenz/multiseed_30.yaml) use seeds 101–130 with offsets of 10,000 for offline data and 20,000 for actor initialization. The runner and the noise grid inherit defaults from the pilot YAML. Expect 600 raw rows, 20 summaries and 18 paired comparisons. The two single-stream variants and two matched references score the same first ten trajectories per seed. The runner also generates [lorenz_propagator_controls_30seed.csv](../results/metrics/lorenz_propagator_controls_30seed.csv) (propagator/linearization controls) unless `--skip-propagator-controls` is passed.
2. [Initialization robustness](../configs/lorenz/init_robustness.yaml) fixes $`q^2=r^2=1`$ and crosses five process and five measurement starting scales. Expect 875 raw rows and 175 method–cell summaries. Check the failure counts and all three attainment criteria in [results](results.md).
3. [Validation tuning](../experiments/navigation/tune_nav_baselines.py) generates 66 candidates on seed 101, with a 60–85 s outage on a 150 s trajectory. Compare the four selected `candidate_id` values in the regenerated YAML with the frozen file before interpreting the navigation scores.
4. [D2 and D3](../configs/navigation/i2nav_datasets.yaml) use 353 s and 736 s windows. The combined summary has 30 rows (15 D2 + 15 D3, including the `M4 (21d, r0=0.25)` diagnostic control). The D3 sweep adds 18 rows for six methods with no gate, a 5.0 m gate and a 2.0 m gate. The main D3 evaluation uses 5.0 m.

`tune_nav_baselines.py` lets `--out-dir` override both `--out-csv` and `--out-yaml`, so the Level 4 block passes explicit `--out-csv` and `--out-yaml` paths to write the frozen YAML to `outputs/repro/configs/navigation/tuned_baselines.yaml`. Both navigation runners read that regenerated file via `--tuned-config`, and `verify_reproducibility.py --repo-root outputs/repro --check-metrics` checks `gins_baseline_tuning.csv` against that exact `<repo-root>/configs/navigation/tuned_baselines.yaml` location.

If a Level 4 rerun is promoted into the repository archive (or used to refresh archived metrics in `results/metrics/`), regenerate [reproducibility_manifest.json](../results/metrics/reproducibility_manifest.json) from the repository root afterwards:

```sh
python scripts/verify_reproducibility.py --repo-root . --write-manifest
```

Compare rows by method, regime, seed and grid coordinates or dataset as applicable. The output-directory check verifies internal consistency. Compare the new metrics with the [published tables](results.md) separately. Timing fields and parallel output ordering can differ.

## Troubleshooting

- **Import or activation error.** Run from the repository root with the interpreter that installed `.[dev]`. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` for installation and all later commands. On Bash the equivalent is `.venv/bin/python`.
- **Worker memory pressure.** Reduce `--workers` to 1 or 2 where supported. The fixed compute scaling loop still creates up to 12 processes. A CPU-only installation skips the GPU row.
- **Interrupted initialization grid.** Append `--resume` to the same initialization command. The runner checks the configuration identifier and resumes complete cell–seed groups. Use another output directory when changing settings.
- **Missing D2/D3 files or checksum mismatch.** Re-run the downloader with the same directory. It reuses files whose SHA-256 hashes match. See [data preparation](data_preparation.md) for the expected layout. Without the recordings, all synthetic and Lorenz commands remain available.
- **Missing or shortened results.** Confirm that the smoke and reproduction directories differ. Flags such as `--duration`, `--num-seeds` and `--skip-offline` change the protocol. A shortened run can retain the full experiment’s filenames.
