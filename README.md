# `cw-templated-pipeline`

### Coherent Frequency-Domain Templated Matched-Filter Pipeline for LIGO O4 Continuous-Wave Hardware-Injection Verification

[![CI](https://github.com/preetb1199/cw-templated-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/preetb1199/cw-templated-pipeline/actions/workflows/ci.yml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Typed: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-brightgreen.svg)](https://mypy-lang.org/)
[![CQG DOI](https://img.shields.io/badge/CQG%202026-10.1088%2F1361--6382%2Fae7adb-006699.svg)](https://doi.org/10.1088/1361-6382/ae7adb)
[![arXiv:2601.09918](https://img.shields.io/badge/arXiv-2601.09918-b31b1b.svg)](https://arxiv.org/abs/2601.09918)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-yellow.svg)](LICENSE)

**`cw-templated-pipeline`** is the open-source research software package implementing the **Coherent Frequency-Domain Templated Matched-Filter Method** developed during my Ph.D. research at the University of Michigan for daily and cumulative verification of continuous-wave (CW) gravitational-wave hardware injections in the **Advanced LIGO Hanford (H1) and Livingston (L1)** interferometers during the **O4 observing run**.

> **Associated Peer-Reviewed Publication (Gold Open Access — CC BY 4.0):**
> P. Baxi, J. Leviton, E. Morag, M. Pitkin, and K. Riles, *"Monitoring of continuous-wave hardware injections in LIGO interferometers during the O4 observing run"*, ***Classical and Quantum Gravity* 43 (13), 135019 (2026)**.
> **DOI:** [10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb) | **Preprint:** [arXiv:2601.09918](https://arxiv.org/abs/2601.09918)

---

## Published LIGO O4a Research Results

> **Operational Pipeline vs. Public Package:** The peer-reviewed LIGO O4a quantitative measurements and Figures 1–9, 17, and 19 below were produced using the **original operational LIGO O4 cluster pipeline** operating on authorized H1/L1 SFT archives and LALSuite templates. This public repository (`cw_templated`) is the **refactored, standalone, typed Python re-implementation** of the templated matched-filter methodology, verified locally and in CI on 100% synthetic workloads, Monte Carlo calibration tests, and mocked LALSuite interface tests (live LALSuite/IGWN SFT ingestion is optional and skipped in standard CI environments where `lalpulsar` is not installed).

During the LIGO **O4a** observing epoch (`2023-05-24` to `2024-01-16`), **18 simulated CW neutron-star sources** (`16` isolated + `2` Scorpius X-1-like circular binaries spanning `12.43–2991.09 Hz` and `h_0 ∈ [3.2 × 10⁻²⁶, 2.65 × 10⁻²⁴]`) were continuously actuated onto the H1 and L1 test masses via photon calibrators. By coherently projecting narrowband `1800 s` Short Fourier Transforms (SFTs) onto phase- and amplitude-modulated signal templates, the templated method validates broadband strain calibration, self-gating integrity, and microsecond timing coherence over **tens of billions of signal cycles** (up to $\sim 10^{11}$ cycles across full observing runs).

### Ensemble Calibration Accuracy & Microsecond Timing Verification (Published Figs. 6 & 8)

![Published LIGO O4a Fractional Amplitude Deviation in H1 and L1](docs/assets/published_results/o4a_h1_l1_fractional_amplitude_residual.png)

*`[Published LIGO O4 Research Result]` — **Figure 6** of Baxi et al., Class. Quantum Grav. **43** (2026) 135019 (CC BY 4.0). Fractional amplitude residuals $\delta h_0 / h_0$ across all 18 O4a hardware injections in H1 (left, weighted mean **`−0.017 ± 0.005`**) and L1 (right, weighted mean **`−0.0227 ± 0.0045`**), cleanly within the `< ~5%` pre-run photon-calibrator actuation uncertainty.*

![Published LIGO O4a Equivalent Timing Offset in H1 and L1](docs/assets/published_results/o4a_h1_l1_timing_offset_18_injections.png)

*`[Published LIGO O4 Research Result]` — **Figure 8** of Baxi et al., Class. Quantum Grav. **43** (2026) 135019 (CC BY 4.0). Equivalent interferometer timing offsets $\Delta t = \Delta\phi / (2\pi f)$ across all 18 O4a injections in H1 (left, **`−3.1 ± 0.8 µs`**) and L1 (right, **`−5.8 ± 0.7 µs`**), well within the `< 15 µs` actuation timing budget and an order of magnitude below one `~61 µs` LIGO controls/DAQ clock cycle.*

### Head-to-Head Comparison Across All Three LIGO O4a Monitoring Pipelines (Published Table 3)

Because the templated method incorporates known injection polarizations $(\cos\iota, \psi)$ directly in the coherent template rather than fitting four correlated parameters, it eliminates the $(h_0, |\cos\iota|)$ anti-correlation and $(\phi_0, \psi)$ near-degeneracy for nearly circularly polarized sources—delivering **~1.8× tighter amplitude uncertainty** and **~1.5×–2.3× tighter timing precision** across O4a (reproduced verbatim from **Table 3** of Baxi et al. 2026):

| Monitoring Method | Free Params | H1 Fractional $h_0$ Error | L1 Fractional $h_0$ Error | H1 Timing Offset ($\mu\text{s}$) | L1 Timing Offset ($\mu\text{s}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Templated Matched Filter** *(this package)* | `2` | **`−0.017 ± 0.005`** | **`−0.023 ± 0.005`** | **`−3.1 ± 0.8`** | **`−5.8 ± 0.7`** |
| **$\mathcal{F}$-statistic** *(isolated, `ComputeFstatistic_v2`)* | `4` | `+0.008 ± 0.009` | `−0.036 ± 0.009` | `−4.1 ± 1.8` | `−12.2 ± 1.6` |
| **Bayesian (`CWInPy`)** *(heterodyned nested sampling)* | `4` | `−0.030 ± 0.009` | `−0.036 ± 0.009` | `−4.6 ± 1.2` | `−8.4 ± 1.1` |

![Published LIGO O4a Three-Method Relative Amplitude Precision Comparison](docs/assets/published_results/o4a_three_method_h0_comparison_magnified.png)

*`[External Comparison Result]` — **Figure 17** of Baxi et al. (2026, CC BY 4.0; co-authored with J. Leviton, E. Morag, M. Pitkin, and K. Riles). Magnified comparison of recovered relative $h_0$ errors across H1 (top) and L1 (bottom) for Templated (green circles), $\mathcal{F}$-statistic (blue triangles), and Bayesian `CWInPy` (red inverted triangles).*

> **Explore the Complete Published O4a Results & All 17 Categorized Figures:**
> - **[Published LIGO O4a Research Results](docs/research_results.md)** — Full verified quantitative findings, strong vs. weak signal convergence (Inj. 6 vs. Inj. 8), gated vs. ungated validation (Fig. 9), and physical caveats.
> - **[Scientific Figure Gallery](docs/figure_gallery.md)** — Annotated gallery of all 11 published CQG O4a figures (Figs. 1–9, 17, 19), pipeline architecture, synthetic demonstrations, Monte Carlo validation, and local benchmarks.
> - **[Figure Provenance & Excluded-Asset Log](docs/figure_provenance.md)** — Licensing (CC BY 4.0 vs. MIT), original plotting script mappings, reproducibility status, and excluded-figures rationale.

---

## Pipeline Architecture & Core Engineering Contributions

![CW Templated Matched-Filter Pipeline Architecture](docs/assets/architecture/pipeline_architecture.png)

*`[Pipeline Architecture]` — Vector SVG archived at [`docs/assets/architecture/pipeline_architecture.svg`](docs/assets/architecture/pipeline_architecture.svg) (reproducible via `python scripts/generate_architecture_diagram.py`).*

### Scientific & Computational Highlights

- **Coherent Frequency-Domain Matched Filtering (`matched_filter.py`):**
  - Explicit DFT bin-index and frequency-grid alignment validation between detector and template SFTs, plus `NaN`/`inf` and zero-power guards.
  - Greedy adaptive **99%-power spectral support** selection (`find_spectral_support`) around the Doppler-shifted instantaneous signal peak.
  - Separate in-phase ($\Re\{P[k]\}$) and quadrature ($\Im\{P[k]\}$) projections normalized by $\Lambda_k = \sum |s_T[i]|^2 / h_{\text{inj}}^2$, with empirical noise variances from **$2K = 10$ adjacent off-source control bands** ($m = \pm 1, \dots, \pm 5$, configurable `sideband_ddof`).
  - **Median-scaled $O(N)$ vectorized `cumsum`** inverse-variance accumulation avoiding float64 overflow/underflow at $10^{-25}$ strain scales, singularity-free first-order uncertainty propagation, and low-SNR Ricean regime flagging (`SNR < 3.0`, `LOW_SNR_WARNING_THRESHOLD = 3.0`).
- **Isolated & Binary Waveform Synthesis (`templates.py`):**
  - Strategy-pattern `TemplateBackend` protocol supporting an optional **LALSuite / IGWN** adapter (`LALPulsarTemplateBackend`: `CWSimulator` + `Makefakedata_v5`, verified via mocked unit tests in CI; live `lalpulsar` execution requires an IGWN environment) alongside a zero-LALSuite standalone simulator (`AnalyticCWSimulatorBackend`) with JKS98 sidereal antenna patterns, circular-orbit solar Rømer shifts, and a **vectorized Newton-Raphson Kepler solver** (`solve_kepler_equation`, `< 10⁻¹³ rad` residual) for arbitrary orbital eccentricities (see [Scope & Limitations](docs/limitations.md) for differences vs. full JPL DE405 relativistic barycentering).
  - Controlled **paired baseband time-domain transient glitch injection and smooth inverse-Tukey gating** (`build_inverse_tukey_gate`, `simulate_paired_observation_datasets`) on identical synthetic signal+noise realizations for algorithmic gated-vs-ungated verification.
- **Research Software Engineering (`segments.py`, `pipeline.py`, `reporting.py`, `cli.py`):**
  - Coalesced **$O(N \log M)$ `SegmentIndex`** interval bisection replacing brute-force segment scans.
  - **Pickle-free, atomic `.npz` archive persistence** (`allow_pickle=False` + unique temp files + POSIX `os.replace` + optional `fsync`), timestamp-level archive auditing, idempotent daily backfill, and `ProcessPoolExecutor` parallelism.
  - Zero-JS responsive **HTML5 monitoring portal** with per-pulsar detail subpages and machine-readable JSON/TSV/CSV exports.
  - Strictly typed (`mypy --strict`, zero `# type: ignore`, PEP 561 `py.typed`), standards-compliant TOML configuration (`tomllib`/`tomli`), and CI-verified on synthetic and mocked tests across **Python 3.10, 3.11, 3.12, and 3.13** on Linux and macOS.

---

## Quickstart & Standalone Synthetic Demonstration

Because actual LIGO O4 strain SFTs are not redistributed in public repositories, `cw-templated-pipeline` includes a **100% synthetic standalone workflow** so any researcher can install, run, validate, and benchmark the complete matched-filter, gating, plotting, and HTML5 portal pipeline locally in seconds.

### Installation

```bash
# Clone the repository
git clone https://github.com/preetb1199/cw-templated-pipeline.git
cd cw-templated-pipeline

# Install core package + publication visualization dependencies
pip install -e ".[viz]"

# Optional: developer & test toolchain (pytest, ruff, mypy, scipy)
pip install -e ".[viz,dev]"

# Optional: IGWN / LALSuite adapter dependencies (for authorized LIGO SFT archives; not verified live in standard CI)
pip install -e ".[viz,igwn]"
```

### One-Command Synthetic End-to-End Demo

```bash
# Run deterministic 100%-synthetic paired H1/L1 Gated & Ungated pipeline
cw-templated demo --output-dir ./demo_output --epochs 120 --seed 2026 --glitch-rate 0.25
```

This generates compressed `.npz` archives, per-pulsar diagnostics, ensemble calibration plots, gated-vs-ungated comparisons, JSON/TSV/CSV tables, and an interactive static HTML5 portal at `./demo_output/portal/index.html`—all unmistakably tagged `[SYNTHETIC]`:

| `[Synthetic Demonstration]` Ensemble Overview (`seed = 2026`) | `[Statistical Validation]` 200-Trial Monte Carlo Pull Calibration |
| :---: | :---: |
| ![Synthetic Ensemble Calibration Overview](docs/assets/synthetic_validation/h1_gated_ensemble_overview.png) | ![Synthetic Monte Carlo Statistical Validation](docs/assets/synthetic_validation/monte_carlo_validation.png) |

*Strictly synthetic local outputs (zero real LIGO data). Left: 12 synthetic pulsars (`10` isolated + `2` binary, `120` SFTs, smooth inverse-Tukey gating; $\langle \delta h_0/h_0 \rangle = +0.0013 \pm 0.0044$, $\chi^2_\nu = 1.18$). Right: 200-trial independent Gaussian Monte Carlo verifying unbiased pulls ($\bar{z} \in [-0.10, -0.06]$, $s_z \in [0.98, 1.01]$ vs. large-$N$ asymptotic dispersion $\sqrt{49/45} \approx 1.04$) and coherent $\mathrm{SNR} \propto \sqrt{N_{\text{SFT}}}$ scaling. See [Statistical Validation](docs/validation.md).*

### CLI Subcommands (`cw-templated`)

| Command | Purpose |
| :--- | :--- |
| `cw-templated demo` | End-to-end 100%-synthetic paired H1/L1 Gated & Ungated showcase + HTML5 portal |
| `cw-templated validate-config` | Validate TOML pipeline configuration and print resolved parameters |
| `cw-templated simulate` | Generate deterministic synthetic `.npz` real/template SFT archives + catalog JSON |
| `cw-templated audit-archive` | Audit `.npz` daily archive completeness at individual GPS-epoch granularity |
| `cw-templated backfill-archive` | Idempotently synthesize missing template epochs in an existing archive |
| `cw-templated analyze` | Execute coherent matched-filter recovery on an `.npz` archive and export JSON/TSV/CSV |
| `cw-templated report` | Render publication plots (PNG + SVG) and static HTML5 monitoring portal from analysis outputs |
| `cw-templated benchmark` | Run local computational & memory scaling benchmarks (`docs/benchmarks.md`) |

---

## Measured Local Computational Performance

All local scaling benchmarks (`cw-templated benchmark --seed 2026`, Apple Silicon `arm64`, Python `3.12.8`, NumPy `2.5.5`) are strictly separated from LIGO production-cluster execution and documented in [Performance Benchmarks](docs/benchmarks.md):

![Measured Local Performance Benchmarks](docs/assets/benchmarks/benchmark_scaling.png)

- **Vectorized $O(N)$ `cumsum` IVW:** **`900×`** speedup over naive $O(N^2)$ prefix loops at $N = 10{,}000$ SFTs (`0.16 ms` vs. `146 ms`).
- **Coalesced $O(N \log M)$ `SegmentIndex`:** **`1,313×`** speedup over brute-force segment scans at $N = 5{,}000$ queries (`0.31 ms` vs. `412 ms`).
- **Matched-Filter Throughput & Footprint:** **`~0.79 ms/SFT`** (~`1,260 SFTs/s` single-core) with **`< 0.2 MB`** peak traced working memory.

---

## Documentation Map

| Topic | Documentation |
| :--- | :--- |
| **Published LIGO O4a Research** | [Research Results](docs/research_results.md) · [Scientific Figure Gallery](docs/figure_gallery.md) · [Publications & Attribution](docs/publications.md) · [Figure Provenance](docs/figure_provenance.md) |
| **Physics & Mathematics** | [Scientific Background](docs/scientific_background.md) · [Mathematical Formulation](docs/mathematical_formulation.md) · [Scope & Limitations](docs/limitations.md) |
| **Engineering & Usage** | [Software Architecture](docs/architecture.md) · [Configuration Reference](docs/configuration.md) · [Data Formats](docs/data_formats.md) · [Tutorial](docs/tutorial.md) · [Notebook](notebooks/synthetic_cw_tutorial.ipynb) |
| **Verification & IGWN** | [Statistical Validation](docs/validation.md) · [Performance Benchmarks](docs/benchmarks.md) · [Reproducibility](docs/reproducibility.md) · [IGWN / LALSuite Integration](docs/igwn_integration.md) |

---

## Citation, Acknowledgments & Licensing

If you use this software or reference the coherent templated matched-filter results, please cite:

```bibtex
@article{Baxi2026CQG,
  author        = {Baxi, Preet and Leviton, Jessica and Morag, Eilam and Pitkin, Matthew and Riles, Keith},
  title         = {Monitoring of continuous-wave hardware injections in {LIGO} interferometers during the {O4} observing run},
  journal       = {Classical and Quantum Gravity},
  year          = {2026},
  volume        = {43},
  number        = {13},
  pages         = {135019},
  doi           = {10.1088/1361-6382/ae7adb},
  url           = {https://doi.org/10.1088/1361-6382/ae7adb},
  eprint        = {2601.09918},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM}
}
```

- **Acknowledgments:** This research was supported in part by National Science Foundation Awards **`PHY-2110181`** and **`PHY-2408883`**, and is based upon work supported by NSF's LIGO Laboratory (`PHY-0757058`, `PHY-0823459`). See [Publications & Attribution](docs/publications.md) for complete facility and collaborator acknowledgments.
- **Licensing:** Source code, tests, documentation, and synthetic/benchmark assets are released under the **MIT License** ([`LICENSE`](LICENSE)). Published LIGO O4a figures in `docs/assets/published_results/` are unmodified excerpts from Baxi et al. (*Class. Quantum Grav.* **43**, 135019, 2026) licensed under **CC BY 4.0** ([creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Privacy & Data Governance:** Zero proprietary LIGO strain data, SFTs, calibration files, restricted injection `.cfg` catalogs, unpublished dissertation chapters, or cluster paths are included in this repository (enforced automatically in CI).
