# `cw-templated-pipeline`

### Coherent Frequency-Domain Templated Matched-Filter Pipeline for LIGO O4 Continuous-Wave Hardware-Injection Verification

[![CI](https://github.com/preetb1199/cw-templated-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/preetb1199/cw-templated-pipeline/actions/workflows/ci.yml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Typed: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-brightgreen.svg)](https://mypy-lang.org/)
[![CQG DOI](https://img.shields.io/badge/CQG%202026-10.1088%2F1361--6382%2Fae7adb-006699.svg)](https://doi.org/10.1088/1361-6382/ae7adb)
[![arXiv:2601.09918](https://img.shields.io/badge/arXiv-2601.09918-b31b1b.svg)](https://arxiv.org/abs/2601.09918)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-yellow.svg)](LICENSE)
[![Project Webpage](https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg)](https://www.preet-baxi.com/cw-templated-pipeline/)

<p align="center">
  <a href="https://www.preet-baxi.com/cw-templated-pipeline/">Project Webpage</a> &middot;
  <a href="docs/LIGO_CW_RESEARCH_OVERVIEW.pdf">1-Page Research Overview (PDF)</a> &middot;
  <a href="docs/mathematical_formulation.md">Mathematical Foundations</a> &middot;
  <a href="docs/architecture.md">Architecture</a> &middot;
  <a href="docs/figure_gallery.md">17-Figure Gallery</a>
</p>

**`cw-templated-pipeline`** is an open-source, strictly typed Python scientific software package implementing the **Coherent Frequency-Domain Templated Matched-Filter Method** for verifying continuous-wave (CW) gravitational-wave hardware injections in Advanced LIGO (**H1** Hanford and **L1** Livingston). By coherently projecting narrowband `1800 s` Short Fourier Transforms (SFTs) onto phase- and amplitude-modulated isolated and binary templates, the pipeline measures strain-amplitude calibration accuracy, self-gating integrity, and microsecond interferometer timing coherence across tens of billions of signal cycles.

> **Peer-Reviewed Publication (Gold Open Access — CC BY 4.0):**  
> P. Baxi, J. Leviton, E. Morag, M. Pitkin, and K. Riles, *"Monitoring of continuous-wave hardware injections in LIGO interferometers during the O4 observing run,"* ***Classical and Quantum Gravity* 43 (13), 135019 (2026)**.  
> **DOI:** [10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb) · **Preprint:** [arXiv:2601.09918](https://arxiv.org/abs/2601.09918)

### Verified Headline LIGO O4a Research Results (Baxi et al. 2026, Table 3)

| Detector (18 O4a Injections: 16 Isolated + 2 Binary) | Weighted Fractional $h_0$ Error | Weighted Timing Offset $\Delta t$ | Precision Gain vs. 4-Param Methods |
| :--- | :---: | :---: | :--- |
| **LIGO Hanford (`H1`)** | **`−0.017 ± 0.005`** *(within `< ~5%` PCal budget)* | **`−3.1 ± 0.8 µs`** *(within `< 15 µs` budget)* | **~1.8×** tighter $h_0$, **~1.5×–2.3×** tighter $\Delta t$ |
| **LIGO Livingston (`L1`)** | **`−0.023 ± 0.005`** *(within `< ~5%` PCal budget)* | **`−5.8 ± 0.7 µs`** *(within `< 15 µs` budget)* | **~1.8×** tighter $h_0$, **~1.6×–2.3×** tighter $\Delta t$ |

![CW Templated Matched-Filter Pipeline Architecture](docs/assets/architecture/pipeline_architecture.png)

*`[Pipeline Architecture]` — End-to-end architecture of `cw_templated` (vector SVG at [`docs/assets/architecture/pipeline_architecture.svg`](docs/assets/architecture/pipeline_architecture.svg); reproducible via `python scripts/generate_architecture_diagram.py`).*

### 60-Second Quickstart (Clean Virtual Environment, 100% Synthetic)

No proprietary LIGO strain data or LALSuite installation is required to install, verify, and run the complete pipeline locally:

```bash
git clone https://github.com/preetb1199/cw-templated-pipeline.git
cd cw-templated-pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[viz]"

# Fast first-time synthetic demonstration (~15 s): paired H1/L1 Gated & Ungated recovery
cw-templated demo --output-dir ./demo_output --epochs 24 --workers 1 --seed 2026
# Open ./demo_output/index.html in any browser
```

For exact third-party version pinning matching the verified `v1.1.1` release environment (without tightening flexible runtime bounds in `pyproject.toml`), install with `-c constraints-verified.txt`.

---

## Individual Scientific & Computational Contributions

To keep authorship and software provenance completely transparent across the published LIGO O4a collaboration paper and this public software release:

- **My Individual Research Contributions (First Author, University of Michigan Ph.D.):** Conceived, developed, validated, and operated the **Coherent Frequency-Domain Templated Matched-Filter pipeline** for LIGO O4 CW hardware-injection monitoring across both **isolated and binary** sources (`18` O4a injections in H1 & L1), including adaptive 99%-power spectral support selection, in-phase/quadrature projection, off-source sideband noise estimation, cumulative inverse-variance combination, gated-vs-ungated verification, daily automated O4 monitoring reports, and lead manuscript authorship (Baxi et al., *CQG* 2026).
- **Collaborative & Shared Paper Findings:** Joint calibration interpretation, timing-budget cross-checks, and three-method precision comparisons across H1 and L1 conducted with co-authors J. Leviton, E. Morag, M. Pitkin, and K. Riles (NSF LIGO Laboratory & University of Michigan).
- **External Comparison Methods (Not Bundled Here):** The $\mathcal{F}$-statistic (`lalpulsar_ComputeFstatistic_v2`) and Bayesian heterodyned nested-sampling (`CWInPy`, M. Pitkin) comparison pipelines referenced in Table 3 and Figs. 17 & 19 belong to their respective external frameworks and authors.
- **Public Software Refactoring (`cw_templated` v1.1.1):** This repository is a clean, standalone, strictly typed Python re-implementation of the templated matched-filter methodology — adding vectorized $O(N)$ accumulation, coalesced $O(N \log M)$ segment indexing, pickle-free atomic `.npz` archives with provenance checks, exact 3D ECEF antenna patterns, an eccentric Keplerian synthetic simulator, strict RFC 8259 JSON/HTML reporting, and CI verification. See [Original O4 Parity Mapping](docs/original_research_parity.md) for a component-by-component comparison.

---

## Published LIGO O4a Research Results

> **Operational Pipeline vs. Public Package:** The peer-reviewed LIGO O4a measurements and Figures 1–9, 17, and 19 below were produced by the **original operational LIGO O4 cluster pipeline** on authorized H1/L1 SFT archives and LALSuite templates. This public package (`cw_templated`) is the refactored, standalone Python implementation verified continuously in CI on 100% synthetic workloads, Monte Carlo calibration suites, and mocked LALSuite interfaces — and additionally verified locally (`pytest -m igwn`) against live `lalsuite 8.0.1.1` (`lal.ComputeDetAMResponse`, `CWSimulator`, and `lalpulsar_Makefakedata_v5` with JPL DE405 ephemerides). End-to-end real LIGO strain archive ingestion requires an authorized IGWN environment.

During LIGO **O4a** (`2023-05-24` to `2024-01-16`), **18 simulated CW neutron-star sources** (`16` isolated + `2` Scorpius X-1-like circular binaries spanning `12.43–2991.09 Hz` and `h_0 ∈ [3.2 × 10⁻²⁶, 2.65 × 10⁻²⁴]`) were continuously actuated onto the H1 and L1 test masses via photon calibrators.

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

## Core Engineering & Scientific Capabilities

- **Coherent Frequency-Domain Matched Filtering (`matched_filter.py`):**
  - Full single-grid and cross-grid DFT validation (contiguous non-negative integer bin indices, $f_b = b/T_{\text{SFT}}$, matching embedded `gps_epoch` and `tsft_sec`, `NaN`/`inf` and zero-power guards).
  - Greedy peak-centered **99%-power spectral support** selection (`find_spectral_support`) matching the O4 pipeline convention.
  - In-phase ($\Re\{P_k\}$) and quadrature ($\Im\{P_k\}$) projections normalized by $\Lambda_k = \sum |s_T[i]|^2 / h_{\text{inj}}^2$, with empirical noise variances from **$2K = 10$ adjacent off-source control bands** ($m = \pm 1, \dots, \pm 5$, configurable `sideband_ddof = 1` default or `0` legacy parity).
  - **Median-scaled $O(N)$ vectorized `cumsum`** inverse-variance accumulation with a running-minimum fallback for extreme heteroscedastic weight spreads ($> 10^{150}$), unit-vector first-order uncertainty propagation with explicit undefined-phase handling at exact zero amplitude ($r = 0 \implies \Delta\phi = \mathrm{NaN}, \sigma_{\hat{h}_0} > 0$), and low-SNR Ricean regime flagging (`SNR < 3.0`, `LOW_SNR_WARNING_THRESHOLD = 3.0`).
- **Isolated & Binary Waveform Synthesis (`templates.py`):**
  - Strategy-pattern `TemplateBackend` protocol supporting **`LALPulsarTemplateBackend`** (`CWSimulator` + `lalpulsar_Makefakedata_v5`, reading authoritative SFT headers; verified via mocked tests in CI and live locally with `lalsuite 8.0.1.1` + JPL DE405 ephemerides) alongside standalone **`AnalyticCWSimulatorBackend`**.
  - Exact 3D ECEF detector-tensor antenna patterns (`Detector.response_tensor` + IAU 1982 GMST + historical GPS leap seconds, verified `< 5 × 10⁻⁷` vs. `lal.ComputeDetAMResponse`), J2000-aligned circular-orbit solar Rømer delay, exact `Decimal` mod-1 multi-year carrier-phase reduction, and a **vectorized Newton-Raphson + bisection Kepler solver** (`solve_kepler_equation`, `< 10⁻¹¹ rad` vs. `scipy.optimize.brentq` up to $e = 0.999$).
  - Controlled **paired baseband time-domain transient glitch injection and oracle-location smooth inverse-Tukey gating** (`build_inverse_tukey_gate`, `simulate_paired_observation_datasets`) on identical synthetic signal+noise realizations.
- **Research Software Engineering (`segments.py`, `pipeline.py`, `reporting.py`, `cli.py`):**
  - Coalesced **$O(N \log M)$ `SegmentIndex`** interval bisection with $\pm 1$-day UTC midnight-crossing directory margin and strict malformed-file checks.
  - **Pickle-free, atomic `.npz` archive persistence** (`allow_pickle=False`, versioned UTF-8 JSON `__meta__.npy` metadata, duplicate-ZIP rejection, POSIX `os.replace` + optional file & parent-directory `fsync`), authoritative vs. self-consistency archive auditing, provenance/grid-conflict-aware daily backfill, and `ProcessPoolExecutor` parallelism.
  - Strict RFC 8259 JSON (`allow_nan=False`), HTML-escaped zero-JS **HTML5 monitoring portal** with explicit 3-state provenance banners, per-pulsar detail subpages, and TSV/CSV exports.
  - Strictly typed (`mypy --strict`, zero `# type: ignore`, PEP 561 `py.typed`), strict TOML validation (`tomllib`/`tomli`), and CI-verified across **Python 3.10, 3.11, 3.12, and 3.13** on Linux and macOS.

---

## Standalone Synthetic Workflows & CLI Reference

### Installation Options

```bash
# Create an isolated virtual environment
python3 -m venv .venv && source .venv/bin/activate

# Core package + publication visualization dependencies
pip install -e ".[viz]"

# Developer & verification toolchain (pytest, ruff, mypy, build, scipy)
pip install -e ".[viz,dev]"

# Optional reproducible third-party dependency snapshot (verified v1.1.1 environment)
pip install -c constraints-verified.txt -e ".[viz,dev]"

# Optional IGWN / LALSuite adapter dependencies (requires authorized data & ephemerides for real LIGO archives)
pip install -e ".[viz,igwn]"
```

### Synthetic End-to-End Demonstration

```bash
# Full 120-epoch deterministic synthetic H1/L1 Gated & Ungated showcase (matches figures below)
cw-templated demo --output-dir ./demo_output --epochs 120 --seed 2026 --glitch-rate 0.25
```

`cw-templated demo` generates per-pulsar diagnostics, ensemble calibration plots, gated-vs-ungated comparisons, strict JSON/TSV/CSV tables, and a self-contained static HTML5 portal at **`./demo_output/index.html`**—all unmistakably tagged `[SYNTHETIC]` (to generate compressed `.npz` archive shards, segment files, `catalog.json`, `simulation_manifest.json`, and `pipeline.toml` on disk, use `cw-templated simulate`):

| `[Synthetic Demonstration]` Ensemble Overview (`seed = 2026`) | `[Statistical Validation]` 200-Trial Monte Carlo Pull Calibration |
| :---: | :---: |
| ![Synthetic Ensemble Calibration Overview](docs/assets/synthetic_validation/h1_gated_ensemble_overview.png) | ![Synthetic Monte Carlo Statistical Validation](docs/assets/synthetic_validation/monte_carlo_validation.png) |

*Strictly synthetic local outputs (zero real LIGO data). Left: 12 synthetic pulsars (`10` isolated + `2` eccentric binary, `120` SFTs, oracle-location smooth inverse-Tukey gating; $\langle \delta h_0/h_0 \rangle = +0.0085 \pm 0.0040$, $\langle \Delta t \rangle = -0.78 \pm 1.13\,\mu\text{s}$, $\chi^2_\nu(\Delta\phi) = 0.54$). Right: 200-trial independent Gaussian Monte Carlo verifying unbiased pulls ($\bar{z} \in [-0.05, +0.02]$, $s_z \in [0.94, 0.99]$ vs. large-$N$ asymptotic dispersion $\sqrt{49/45} \approx 1.04$, $1\sigma$ coverage `68.0%–69.5%`) and coherent $\mathrm{SNR} \propto \sqrt{N_{\text{SFT}}}$ scaling. See [Statistical Validation](docs/validation.md).*

### CLI Subcommands (`cw-templated`)

| Command | Purpose |
| :--- | :--- |
| `cw-templated demo` | End-to-end 100%-synthetic paired H1/L1 Gated & Ungated showcase + HTML5 portal (`<output-dir>/index.html`) |
| `cw-templated validate-config` | Strictly validate TOML pipeline configuration and print resolved parameters |
| `cw-templated simulate` | Generate deterministic synthetic `.npz` real/template SFT archives, segments, `catalog.json`, `simulation_manifest.json`, and `pipeline.toml` |
| `cw-templated audit-archive` | Audit `.npz` daily archive completeness (`self_consistency` mode or `authoritative` mode via `--manifest`) |
| `cw-templated backfill-archive` | Idempotently synthesize missing template epochs with provenance/grid conflict detection (`--backend lalsuite` or `--backend analytic`) |
| `cw-templated analyze` | Execute coherent matched-filter recovery on a prepared `.npz` archive and emit TSV/CSV/JSON/plots/HTML portal |
| `cw-templated report` | Validate and rebuild HTML-escaped portable HTML5, TSV, and CSV reports from an existing `calibration_summary.json` |
| `cw-templated benchmark` | Run local computational & memory scaling benchmarks (`docs/benchmarks.md`) |

---

## Measured Local Computational Performance

All local scaling benchmarks (`cw-templated benchmark --seed 2026`, Apple Silicon `arm64`, Python `3.12.8`, NumPy `2.5.5`, numerical equivalence verified prior to timing, wall-clock measured separately from `tracemalloc`) are strictly separated from LIGO production-cluster execution and documented in [Performance Benchmarks](docs/benchmarks.md):

![Measured Local Performance Benchmarks](docs/assets/benchmarks/benchmark_scaling.png)

- **Vectorized $O(N)$ `cumsum` IVW:** **`837×`** speedup over naive $O(N^2)$ prefix loops at $N = 10{,}000$ SFTs (`0.36 ms` vs. `305 ms`).
- **Coalesced $O(N \log M)$ `SegmentIndex`:** **`1,504×`** speedup over brute-force segment scans at $N = 15{,}000$ queries (`1.51 ms` vs. `2,268 ms`).
- **Matched-Filter Throughput & Footprint:** **`~0.37 ms/SFT`** (~`2,675 SFTs/s` single-core at $N = 320$) with **`0.26 MB`** peak traced working memory (`508 MiB` process peak RSS).

---

## Documentation Map

| Topic | Documentation |
| :--- | :--- |
| **Published LIGO O4a Research** | [Research Results](docs/research_results.md) · [Scientific Figure Gallery](docs/figure_gallery.md) · [Publications & Attribution](docs/publications.md) · [Figure Provenance](docs/figure_provenance.md) |
| **Physics & Mathematics** | [Scientific Background](docs/scientific_background.md) · [Original O4 Parity Mapping](docs/original_research_parity.md) · [Mathematical Formulation](docs/mathematical_formulation.md) · [Scope & Limitations](docs/limitations.md) |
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
- **Licensing:** Source code, tests, documentation, and synthetic/benchmark assets are released under the **MIT License** ([`LICENSE`](LICENSE)). Published LIGO O4a figures in `docs/assets/published_results/` are unmodified excerpts from Baxi et al. (*Class. Quantum Grav.* **43**, 135019, 2026) licensed separately under **CC BY 4.0** (see [`docs/assets/published_results/LICENSE_CC_BY_4.0.md`](docs/assets/published_results/LICENSE_CC_BY_4.0.md)).
- **Privacy & Data Governance:** Zero proprietary LIGO strain data, SFTs, calibration files, restricted injection `.cfg` catalogs, JPL ephemeris binaries, unpublished dissertation chapters, or cluster paths are included in this repository (enforced automatically in CI).
