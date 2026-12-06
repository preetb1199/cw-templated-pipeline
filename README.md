# `cw-templated-pipeline`

[![CI](https://github.com/preetb1199/cw-templated-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/preetb1199/cw-templated-pipeline/actions/workflows/ci.yml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![DOI](https://img.shields.io/badge/DOI-10.1088%2F1361--6382%2Fae7adb-0f3d75.svg)](https://doi.org/10.1088/1361-6382/ae7adb)
[![arXiv](https://img.shields.io/badge/arXiv-2601.09918-b31b1b.svg)](https://arxiv.org/abs/2601.09918)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproducible scientific computing framework for **coherent frequency-domain templated matched filtering** and **LIGO O4 continuous-wave (CW) hardware-injection verification** — recovering strain amplitude ($h_0$), four-quadrant phase residual ($\Delta\phi$), and microsecond-level interferometer timing offset ($\Delta t = \Delta\phi / 2\pi f_0$) across isolated and binary pulsar waveforms in both `Ungated` and `Gated` strain streams.

> **Data & Provenance Notice:** This repository contains **zero proprietary LIGO datasets, cluster paths, or restricted injection files**. All figures and demo outputs shown below are **100% synthetic**, deterministically generated via the standalone `AnalyticCWSimulatorBackend`. Researchers with authorized IGWN access can switch to `LALPulsarTemplateBackend` for production LALSuite SFT archives.

---

## Research & Publication

This package provides the clean, publicly distributable implementation of the **Templated Matched-Filter Method** developed for LIGO O4 continuous-wave hardware-injection monitoring and published in:

> **Preet Baxi**, Jessica Leviton, Eilam Morag, Matthew Pitkin, and Keith Riles,  
> *"Monitoring of continuous-wave hardware injections in LIGO interferometers during the O4 observing run"*,  
> ***Classical and Quantum Gravity*** **43** (13), 135019 (July 2026).  
> **DOI:** [10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb) | **Preprint:** [arXiv:2601.09918](https://arxiv.org/abs/2601.09918)

### Relationship Between Published Research & This Repository

| Layer | Scope & Provenance | Included Here? |
| :--- | :--- | :---: |
| **1. Operational O4 Cluster Pipeline** | Caltech/IGWN cron monitoring over proprietary LIGO `H1`/`L1` SFTs, official O4 hardware-injection `.cfg` files, and JPL DE405 ephemerides. | No (restricted data/infrastructure) |
| **2. Templated Matched-Filter Package (`cw_templated`)** | Publicly released, strictly typed implementation of Preet Baxi's templated matched-filter estimator, segment indexing, `.npz` archive auditor/backfill, and reporting suite. | **Yes** |
| **3. Standalone Synthetic Simulator (`AnalyticCWSimulatorBackend`)** | NumPy-only physics simulator (JKS98 antenna patterns, numerical Kepler solver, analytic O4 ASD, time-domain transient glitches + inverse-Tukey gating) for local verification and demonstration. | **Yes** (clearly labeled synthetic) |
| **4. External Comparison Methods** | Frequentist $\mathcal{F}$-statistic and Bayesian (`CWInPy`) reconstructions compared alongside the templated method in Baxi et al. (2026). | No (external methods by collaborators) |

---

## Architecture & Methodology

Instead of discarding phase via incoherent power-excess statistics, the **Templated Matched-Filter Method** synthesizes a phase-coherent noiseless Short Fourier Transform (SFT) template $\tilde{h}_n(f)$ for each active 1800 s science epoch $n$, identifies its minimal contiguous **99%-power spectral support** $[b_{\min}, b_{\max}]$, computes the zero-lag complex inner product $P_{0,n}$ against the detector spectrum $\tilde{x}_n(f)$ on a verified aligned frequency grid, estimates local non-stationary noise from $2K$ disjoint off-source frequency sidebands, and combines quadrature estimates ($\hat{h}_{0,\cos}, \hat{h}_{0,\sin}$) across all $N$ epochs via **$O(N)$ vectorized inverse-variance weighting**.

```mermaid
flowchart LR
    A["Narrowband SFT Shards<br/>(.npz, allow_pickle=False)<br/>+ O(N log M) SegmentIndex"] --> C
    B["TemplateBackend Protocol<br/>AnalyticCWSimulatorBackend (Local)<br/>LALPulsarTemplateBackend (IGWN)"] --> C
    C["TemplatedMatchedFilter<br/>Grid Validation → 99% Support<br/>2K Sidebands → O(N) IVW"] --> D["Calibration & Reporting<br/>δh0/h0, Δφ, Δt [μs], χ²_ν<br/>PNG/SVG Plots & Static HTML5 Portal"]
```

For full derivations—including SFT normalization, finite-sideband inverse-$\chi^2$ pull statistics ($\operatorname{std}(z) = \sqrt{\nu/(\nu-4)}$), phase/timing sign conventions, low-SNR Ricean limits, and exact Keplerian binary delays—see [docs/mathematical_formulation.md](docs/mathematical_formulation.md).

---

## Synthetic Showcase Gallery

All figures below are deterministically reproduced from **100% synthetic data** (`python scripts/generate_showcase_assets.py`, `seed = 2026`) across 12 synthetic pulsars (10 isolated + 2 binary, including an eccentric binary $e = 0.12$) with controlled paired time-domain transient glitches excised by smooth inverse-Tukey gating windows:

### Multi-Pulsar Coherent Calibration Overview (Synthetic `H1 Gated`)
![Synthetic H1 Gated Ensemble Calibration Overview](docs/assets/h1_gated_ensemble_overview.png)

### Controlled Paired Gated vs. Ungated Recovery & Statistical Validation (Synthetic)
| Controlled Inverse-Tukey Gating vs. Ungated | Monte Carlo Pull Calibration & $\sqrt{N_{\text{SFT}}}$ SNR Scaling |
| :---: | :---: |
| ![Synthetic Gated vs Ungated](docs/assets/h1_gated_vs_ungated.png) | ![Synthetic Monte Carlo Validation](docs/assets/monte_carlo_validation.png) |

### Single-Pulsar Coherent Quadrature & Binary SNR Evolution (Synthetic)
| Isolated Pulsar 04 Quadrature & Phase | Binary Pulsar 10 Cumulative Coherent SNR |
| :---: | :---: |
| ![Synthetic Quadrature Phase](docs/assets/h1_pulsar_04_quadrature_phase.png) | ![Synthetic Binary SNR](docs/assets/h1_pulsar_10_cumulative_snr.png) |

---

## Principal Technical Contributions

- **Mathematically Verified Matched-Filter Core (`matched_filter.py`):** Explicit DFT bin & frequency-grid alignment checks, boundary-safe 99%-power support, configurable `sideband_ddof` (`1` unbiased default; `0` legacy O4 parity), median-scaled $O(N)$ `cumsum` IVW combination (up to ~900x faster than $O(N^2)$ prefix summation at $N=10{,}000$), singularity-free phase error propagation, and low-SNR Ricean flagging.
- **Physics-Based Standalone Simulator (`templates.py`):** JKS98 sidereal antenna patterns, exact Newton-Raphson Kepler solver (`< 1e-13 rad` residual, validated against `scipy.optimize.brentq`), and controlled paired time-domain transient burst injection with smooth inverse-Tukey gating windows (zero bias on clean epochs).
- **Resumable, Pickle-Free Archive Engine (`pipeline.py`, `segments.py`):** Coalesced $O(N \log M)$ `SegmentIndex` (713x–1,313x faster than brute-force scan), compressed `.npz` shards written with `allow_pickle=False` via unique temporary files + POSIX `os.replace` (+ optional `fsync`), timestamp-level `audit-archive` state machine, and idempotent `backfill-archive`.
- **Complete CLI & Portable Reporting (`cli.py`, `reporting.py`, `plotting.py`):** Eight subcommands (`demo`, `validate-config`, `simulate`, `audit-archive`, `backfill-archive`, `analyze`, `report`, `benchmark`), static zero-JS HTML5 portal with per-pulsar subpages, TSV/CSV/JSON exports, and publication PNG+SVG plots.
- **Strict Quality Engineering:** PEP 561 `py.typed`, strict `mypy` passing with zero `# type: ignore` suppressions across Python 3.10–3.13, Ruff linting, Monte Carlo validation, measured local benchmarks, and automated repository privacy sanitization tests.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/preetb1199/cw-templated-pipeline.git
cd cw-templated-pipeline
pip install -e ".[viz,dev]"
```

*(For IGWN cluster environments with LALSuite SFTs, install `pip install -e ".[igwn]"` — see [docs/igwn_integration.md](docs/igwn_integration.md).)*

### 2. Run the Standalone Synthetic Showcase

```bash
cw-templated demo --output-dir ./demo_output --epochs 96 --workers 2 --seed 2026
```

This runs controlled paired `Ungated` vs. `Gated` synthetic observations for `H1` and `L1`, prints calibration summaries, exports TSV/CSV/JSON tables, renders labeled synthetic figures, and builds `./demo_output/index.html`.

### 3. Run the Full Standalone Archive Workflow or Benchmarks

```bash
# Generate a local synthetic .npz archive + segments + config, then audit & analyze it
cw-templated simulate --output-dir ./synthetic_ws --epochs 24 --seed 2026
cw-templated audit-archive --config ./synthetic_ws/pipeline.toml --catalog ./synthetic_ws/catalog.json
cw-templated analyze --config ./synthetic_ws/pipeline.toml --catalog ./synthetic_ws/catalog.json --synthetic-label

# Run reproducible local performance benchmarks
cw-templated benchmark --output-dir ./benchmark_output --seed 2026
```

### 4. Run Verification Tests

```bash
ruff check src tests scripts
mypy src
pytest -v --cov=cw_templated --cov-report=term-missing
```

---

## Documentation

Complete technical documentation resides under [`docs/`](docs/index.md):

- [Scientific Background & Provenance](docs/scientific_background.md)
- [Mathematical Formulation](docs/mathematical_formulation.md)
- [Software Architecture](docs/architecture.md)
- [Data Formats & Output Schemas](docs/data_formats.md)
- [Configuration & CLI Reference](docs/configuration.md)
- [End-to-End Synthetic Tutorial](docs/tutorial.md) & [Tutorial Notebook](notebooks/synthetic_cw_tutorial.ipynb)
- [Statistical Validation (Monte Carlo & Reference Checks)](docs/validation.md)
- [Measured Local Performance Benchmarks](docs/benchmarks.md)
- [Reproducibility Guide](docs/reproducibility.md)
- [IGWN / LALSuite Integration](docs/igwn_integration.md)
- [Scope, Assumptions & Limitations](docs/limitations.md)

---

## Citation

If you use `cw-templated-pipeline` or its methods in your research, please cite the associated publication (also available in machine-readable [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{Baxi_2026_CQG_O4_CW_HWInj,
  author        = {Baxi, Preet and Leviton, Jessica and Morag, Eilam and Pitkin, Matthew and Riles, Keith},
  title         = {Monitoring of continuous-wave hardware injections in {LIGO} interferometers during the {O4} observing run},
  journal       = {Classical and Quantum Gravity},
  year          = {2026},
  month         = jul,
  volume        = {43},
  number        = {13},
  pages         = {135019},
  doi           = {10.1088/1361-6382/ae7adb},
  eprint        = {2601.09918},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM}
}
```

## Acknowledgments & Attribution

- The operational O4 continuous-wave hardware-injection monitoring effort was carried out with collaborators at the University of Michigan, CEDAR Audio Ltd, and the University of Glasgow, using LIGO Laboratory / IGWN computing infrastructure and the open-source [LALSuite](https://git.ligo.org/lscsoft/lalsuite) software library.
- The frequentist $\mathcal{F}$-statistic and Bayesian parameter-estimation comparison methods discussed in Baxi et al. (2026) are external comparison frameworks developed independently and are not included in this package.

## License

Released under the [MIT License](LICENSE).
