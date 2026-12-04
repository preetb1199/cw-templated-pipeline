# Coherent Frequency-Domain Templated Matched-Filter Pipeline for O4 Continuous-Wave Verification

[![CI](https://github.com/preetb1199/cw-templated-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/preetb1199/cw-templated-pipeline/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Typed: Strict](https://img.shields.io/badge/typing-mypy%20strict-informational.svg)](pyproject.toml)

A modular, high-throughput scientific computing framework implementing the **Coherent Frequency-Domain Templated Matched-Filter Method** used to verify Continuous-Wave (CW) pulsar injections across the LIGO **O4 Observing Run** (`H1` Hanford & `L1` Livingston, isolated and binary neutron-star waveforms, `Ungated` vs. `Gated` glitch-mitigated strain streams).

> **Data & Reproducibility Note:** This repository contains **zero proprietary interferometer datasets**. It ships with a standalone, physics-based `AnalyticCWSimulatorBackend` (modeling WGS84 interferometer antenna patterns $F_+(t), F_\times(t)$, Earth orbital Doppler modulation, binary Keplerian Rømer delays, O4-scale noise ASD, and non-Gaussian transient glitches) alongside a production `LALPulsarTemplateBackend` adapter for IGWN SFT archives. Every plot and benchmark below can be reproduced on any laptop in seconds with `cw-templated demo`.

---

## Why the Templated Matched-Filter Method?

Continuous gravitational waves from rapidly spinning non-axisymmetric neutron stars are quasi-monochromatic signals with strain amplitudes $h_0 \sim 10^{-25}\text{--}10^{-23}$ buried orders of magnitude beneath the instantaneous interferometer noise floor. Over a multi-month observing run, the signal frequency is continuously modulated by:
1. **Intrinsic pulsar spin-down** $\dot{f}_1 (t - t_{\text{ref}})$,
2. **Earth's sidereal rotation** via time-varying beam-pattern functions $F_+(t; \alpha, \delta, \psi)$ and $F_\times(t; \alpha, \delta, \psi)$,
3. **Solar-system barycentric Rømer Doppler shifts** $\vec{v}_\oplus(t)\cdot\hat{n}/c$, and
4. **Relativistic / Keplerian binary orbital motion** for pulsars in binary systems.

Rather than relying on incoherent power-excess statistics that discard phase information, the **Templated Method** synthesizes an exact, noiseless, phase-coherent Short Fourier Transform (SFT) signal template $\tilde{h}_n(f)$ for every active science epoch $n$ and performs complex inner-product matched filtering against narrowband detector SFTs $\tilde{x}_n(f)$. This achieves:
- **Optimal coherent $\sqrt{T_{\text{obs}}}$ SNR accumulation** across thousands of 1800-second SFTs,
- **Simultaneous amplitude & phase calibration** via in-phase ($\hat{h}_{0,\cos}$) and quadrature ($\hat{h}_{0,\sin}$) decomposition,
- **Sub-microsecond interferometer timing verification** ($\Delta t = \Delta\phi / 2\pi f_0$), and
- **Local non-stationary noise resilience** via sliding off-source sideband PSD estimation and inverse-Tukey glitch gating.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph Ingestion["1. SFT Ingestion & Segment Indexing"]
        SFT["Upstream 1800s SFTs<br/>(H1 / L1, Gated & Ungated)"]
        SEG["Active Injection Segments<br/>O(N log M) Coalesced Index"]
        NB["Narrowband Slicer (±1 Hz)<br/>Atomic .npz Shards"]
        SFT --> NB
        SEG --> NB
    end

    subgraph Synthesis["2. Coherent Template Synthesis"]
        ISO["Isolated CW Engine<br/>Spin-down + Sidereal F+, Fx + Barycenter"]
        BIN["Binary CW Engine<br/>Keplerian Orbital Rømer Modulation"]
        TMPL["Noiseless Template SFTs h̃_n(f)"]
        ISO --> TMPL
        BIN --> TMPL
    end

    subgraph MatchedFilter["3. Templated Matched-Filter Core"]
        SUP["99%-Power Spectral Support<br/>Adaptive [b_min, b_max]"]
        XCORR["Complex Inner Product P_0<br/>+ 2K Off-Source Noise Sidebands"]
        IVW["O(N) Vectorized Inverse-Variance<br/>Quadrature Estimator (cos / sin)"]
        TMPL --> SUP --> XCORR --> IVW
        NB --> XCORR
    end

    subgraph Outputs["4. Calibration & Reporting"]
        MET["Ensemble Calibration Metrics<br/>δh0/h0, Δφ, Δt [μs], χ²_ν"]
        PLT["Publication Plots &<br/>Static HTML5 Portal"]
        IVW --> MET --> PLT
    end
```

---

## Mathematical Formulation

For each valid SFT epoch $n \in \{1, \dots, N\}$ of duration $T_{\text{SFT}} = 1800\,\text{s}$ ($\Delta f = 1/T_{\text{SFT}}$):

### 1. Adaptive 99%-Power Spectral Support
Within each narrowband template spectrum $\tilde{h}_n(b)$, Doppler drift and finite-window Dirichlet leakage spread signal energy across several DFT bins. Starting from $b_{\text{peak}} = \arg\max_b |\tilde{h}_n(b)|^2$, `find_spectral_support` greedily expands $[b_{\min}, b_{\max}]$ in $O(B)$ time until at least $\eta = 99\%$ of the template power is captured:

$$\frac{\sum_{b=b_{\min}}^{b_{\max}} |\tilde{h}_n(b)|^2}{\sum_{b} |\tilde{h}_n(b)|^2} \ge 0.99$$

### 2. Frequency-Domain Matched Filter & Off-Source PSD Estimation
With Fourier normalization $w = 2 / T_{\text{SFT}}$ and injected reference strain $h_{0,\text{inj}} = A_+ + \sqrt{A_+^2 - A_\times^2}$, the zero-lag complex cross-correlation $P_{0,n}$ and template sensitivity norm $\Lambda_n$ are:

$$P_{0,n} = w^2 \sum_{b=b_{\min}}^{b_{\max}} \tilde{h}_n^*(b)\,\tilde{x}_n(b), \qquad \Lambda_n = \frac{w^2}{h_{0,\text{inj}}^2} \sum_{b=b_{\min}}^{b_{\max}} |\tilde{h}_n(b)|^2$$

To capture non-stationary detector noise without signal contamination, the template is cross-correlated against $2K$ disjoint adjacent frequency sidebands ($k \in \{-K, \dots, -1, +1, \dots, +K\}$, $L_n = b_{\max} - b_{\min} + 1$):

$$P_{k,n} = w^2 \sum_{b=b_{\min}}^{b_{\max}} \tilde{h}_n^*(b)\,\tilde{x}_n(b + k L_n)$$

yielding empirical per-epoch quadrature estimators and uncertainties:

$$\hat{h}_{0,\cos,n} = \frac{\operatorname{Re}(P_{0,n})}{\Lambda_n h_{0,\text{inj}}}, \qquad \sigma_{\cos,n} = \frac{\operatorname{std}_{k \neq 0}\!\left[\operatorname{Re}(P_{k,n})\right]}{\Lambda_n h_{0,\text{inj}}}$$

$$\hat{h}_{0,\sin,n} = \frac{\operatorname{Im}(P_{0,n})}{\Lambda_n h_{0,\text{inj}}}, \qquad \sigma_{\sin,n} = \frac{\operatorname{std}_{k \neq 0}\!\left[\operatorname{Im}(P_{k,n})\right]}{\Lambda_n h_{0,\text{inj}}}$$

### 3. $O(N)$ Coherent Inverse-Variance Accumulation & Calibration Observables
Across all $N$ epochs, cumulative minimum-variance unbiased linear combinations are computed in $O(N)$ vectorized time:

$$\hat{h}_{0,\cos}^{\text{cum}} = \frac{\sum_{m=1}^{n} \hat{h}_{0,\cos,m}\,\sigma_{\cos,m}^{-2}}{\sum_{m=1}^{n} \sigma_{\cos,m}^{-2}}, \qquad \sigma_{\cos}^{\text{cum}} = \left(\sum_{m=1}^{n} \sigma_{\cos,m}^{-2}\right)^{-1/2}$$

(and identically for $\hat{h}_{0,\sin}^{\text{cum}}, \sigma_{\sin}^{\text{cum}}$), from which the recovered strain amplitude, phase residual, interferometer timing offset, and SNR follow directly:

$$\hat{h}_0 = \sqrt{\left(\hat{h}_{0,\cos}^{\text{cum}}\right)^2 + \left(\hat{h}_{0,\sin}^{\text{cum}}\right)^2}, \qquad \Delta\phi = \operatorname{atan2}\!\left(\hat{h}_{0,\sin}^{\text{cum}},\, \hat{h}_{0,\cos}^{\text{cum}}\right), \qquad \Delta t = \frac{\Delta\phi}{2\pi f_0}$$

---

## Synthetic Showcase Gallery

All figures below are deterministically generated from 100% synthetic data (`scripts/generate_showcase_assets.py`) simulating 12 pulsars (10 isolated + 2 binary systems across $18.5\text{--}910.5\,\text{Hz}$) in O4-scale colored Gaussian noise plus transient instrumental glitches:

### 1. Multi-Pulsar Coherent Calibration Dashboard (`H1 Gated`)
![Ensemble Calibration Overview](docs/assets/h1_gated_ensemble_overview.png)

### 2. Glitch Mitigation: Gated vs. Ungated Recovery & SNR Gain
![Gated vs Ungated Comparison](docs/assets/h1_gated_vs_ungated.png)

### 3. Single-Pulsar Coherent Quadrature Decomposition & Binary SNR Growth
| Coherent Quadrature ($\hat{h}_{0,\cos}, \hat{h}_{0,\sin}, \Delta\phi$) | Binary Pulsar Cumulative SNR ($\propto \sqrt{T_{\text{obs}}}$) |
| :---: | :---: |
| ![Quadrature Phase](docs/assets/h1_pulsar_04_quadrature_phase.png) | ![Binary Cumulative SNR](docs/assets/h1_pulsar_10_cumulative_snr.png) |

---

## Software Engineering Highlights

| Subsystem | Design & Algorithmic Implementation | Module |
| :--- | :--- | :--- |
| **Vectorized Matched Filter** | Replaces $O(N^2)$ iterative prefix re-summation with $O(N)$ vectorized `numpy.cumsum` inverse-variance estimators, BLAS inner products, and singularity-free phase error propagation. | `src/cw_templated/matched_filter.py` |
| **Coalesced Segment Tree** | Merges overlapping GPS science intervals on construction and executes vectorized `numpy.searchsorted` containment queries in $O(N \log M)$ time instead of $O(N \cdot M)$ nested loops. | `src/cw_templated/segments.py` |
| **Strategy-Pattern Backends** | Clean `TemplateBackend` `Protocol` decoupling downstream analysis from waveform generation (`AnalyticCWSimulatorBackend` for zero-dependency execution vs. `LALPulsarTemplateBackend` for `simulateCW` / `Makefakedata_v5`). | `src/cw_templated/templates.py` |
| **Crash-Safe Atomic Archive** | Resumable day-level SFT audit state machine (`MISSING`, `PARTIAL`, `COMPLETE`, `CORRUPT`) using PID-scoped atomic `.npz` writes (`os.replace`) with `allow_pickle=False` security. | `src/cw_templated/pipeline.py` |
| **Log-Safe Visualization & Portal** | Asymmetric positive-clipped logarithmic error bars, collision-free frequency callouts, and a zero-JS responsive static HTML5 dashboard + JSON/TSV exporters. | `src/cw_templated/plotting.py`, `src/cw_templated/reporting.py` |

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/preetb1199/cw-templated-pipeline.git
cd cw-templated-pipeline
pip install -e ".[viz,dev]"
```

*(For LIGO IGWN cluster environments with LALSuite SFT archives, install `pip install -e ".[igwn]"`.)*

### 2. Run the Standalone Synthetic O4 Showcase
```bash
cw-templated demo --output-dir ./demo_output --epochs 96 --workers 4
```
This synthesizes `H1` and `L1` observations across both `Ungated` and `Gated` streams, runs parallel templated matched filtering across 12 isolated and binary pulsars, prints calibration summary tables to the terminal, and writes publication PNG plots plus `./demo_output/index.html`.

### 3. Run the Test & Verification Suite
```bash
pytest -v
# or with zero third-party test dependencies:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Repository Structure

```text
cw-templated-pipeline/
├── .github/workflows/ci.yml          # Matrix CI (Python 3.10–3.12, Ruff, Mypy, Pytest, Demo)
├── configs/example_pipeline.toml     # Environment-agnostic declarative pipeline config
├── docs/assets/                      # Synthetic showcase plots rendered for README
├── scripts/
│   └── generate_showcase_assets.py   # Deterministic synthetic figure generator
├── src/cw_templated/
│   ├── __init__.py                   # Public typed API surface
│   ├── cli.py                        # `cw-templated` subcommand CLI
│   ├── config.py                     # Immutable TOML & programmatic configuration
│   ├── matched_filter.py             # Core O(N) coherent templated matched-filter engine
│   ├── models.py                     # Frozen dataclasses (PulsarInjection, SFTBandSlice, ...)
│   ├── pipeline.py                   # Atomic .npz shard I/O, auditor & parallel orchestrator
│   ├── plotting.py                   # Publication-grade Matplotlib visualization suite
│   ├── reporting.py                  # Static HTML5 portal, TSV table & JSON exporters
│   ├── segments.py                   # O(N log M) coalesced GPS interval index
│   └── templates.py                  # Standalone NumPy & LALPulsar template backends
├── tests/
│   ├── test_matched_filter.py        # Quadrature algebra, binary Doppler & gating SNR tests
│   └── test_pipeline_and_segments.py # Interval tree, atomic backfill & sanitization tests
├── LICENSE                           # MIT License
└── pyproject.toml                    # PEP 621 build, Ruff & strict Mypy configuration
```

## License

Released under the [MIT License](LICENSE).
