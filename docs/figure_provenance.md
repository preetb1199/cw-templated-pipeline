# Figure Provenance, Licensing & Reproducibility Mapping

This audit document records the exact origin, license, category, original plotting workflow, modern package equivalent, and reproducibility requirements for **every visual asset included in this repository**, as well as an explicit log of **excluded figures** that were intentionally withheld to uphold copyright, attribution, privacy, and data-governance standards.

---

## 1. Included Visual Assets Inventory

### A. Published LIGO O4a Research Results (`docs/assets/published_results/`)

All files below were extracted losslessly at native resolution from the peer-reviewed Gold Open Access Version of Record of **P. Baxi et al., *Class. Quantum Grav.* 43 (2026) 135019** ([DOI: 10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb)) under **CC BY 4.0** (`© 2026 The Author(s). Published by IOP Publishing Ltd`; dedicated license notice at [`docs/assets/published_results/LICENSE_CC_BY_4.0.md`](assets/published_results/LICENSE_CC_BY_4.0.md)). No scientific pixels, data points, error bars, or axis values were altered.

| Repository Asset | Paper Ref. | Category | Original Research Workflow | Refactored Package Equivalent (`src/cw_templated/`) | Reproducibility Status |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `o4a_inj06_inj08_cumulative_snr.png` | Fig. 1 | `Published LIGO O4 Research Result` | O4a per-detector publication plotting script (`H1`/`L1` cumulative SNR panel) | `plotting.plot_pulsar_diagnostics` (`*_cumulative_snr.png`) | Requires authorized LIGO O4a SFTs + LALSuite; synthetic equivalent via `cw-templated demo` |
| `o4a_inj06_inj08_h0_convergence.png` | Fig. 2 | `Published LIGO O4 Research Result` | O4a per-detector publication plotting script (`h0` SFT-weighted average panel) | `plotting.plot_pulsar_diagnostics` (`*_weighted_h0.png`) | Requires authorized LIGO O4a SFTs + LALSuite; synthetic equivalent via `cw-templated demo` |
| `o4a_inj06_inj08_quadrature_phase.png` | Fig. 3 | `Published LIGO O4 Research Result` | O4a per-detector publication plotting script (3-panel cos/sin/phase stack) | `plotting.plot_pulsar_diagnostics` (`*_quadrature_phase.png`) | Requires authorized LIGO O4a SFTs + LALSuite; synthetic equivalent via `cw-templated demo` |
| `o4a_inj06_inj08_phase_evolution.png` | Fig. 4 | `Published LIGO O4 Research Result` | O4a per-detector publication plotting script (magnified degree phase panel) | `plotting.plot_pulsar_diagnostics` (`*_phase_evolution.png`) | Requires authorized LIGO O4a SFTs + LALSuite; synthetic equivalent via `cw-templated demo` |
| `o4a_h1_l1_strain_spectrum_18_injections.png` | Fig. 5 | `Published LIGO O4 Research Result` | O4a ensemble summary script (`h0` weighted average by pulsar) | `plotting.plot_ensemble_summary_suite` (Panel A) | Requires authorized LIGO O4a SFTs + LALSuite; synthetic equivalent via `cw-templated demo` |
| `o4a_h1_l1_fractional_amplitude_residual.png` | Fig. 6 | `Published LIGO O4 Research Result` | O4a revised peer-review ensemble summary script (corrected `sigma_h0` weighting) | `plotting.plot_ensemble_summary_suite` (Panel B) | Requires authorized LIGO O4a SFTs + LALSuite; synthetic equivalent via `cw-templated demo` |
| `o4a_h1_l1_phase_residual_18_injections.png` | Fig. 7 | `Published LIGO O4 Research Result` | O4a ensemble summary script (weighted average relative phase by pulsar) | `plotting.plot_ensemble_summary_suite` (Panel C) | Requires authorized LIGO O4a SFTs + LALSuite; synthetic equivalent via `cw-templated demo` |
| `o4a_h1_l1_timing_offset_18_injections.png` | Fig. 8 | `Published LIGO O4 Research Result` | O4a revised peer-review ensemble summary script (equivalent timing offset in $\mu\text{s}$) | `plotting.plot_ensemble_summary_suite` (Panel D) | Requires authorized LIGO O4a SFTs + LALSuite; synthetic equivalent via `cw-templated demo` |
| `o4a_h1_l1_gated_vs_ungated_h0.png` | Fig. 9 | `Published LIGO O4 Research Result` | O4a gated-vs-ungated summary plotting script | `plotting.plot_gated_vs_ungated_comparison` | Requires authorized LIGO O4a gated & ungated SFTs; paired synthetic equivalent via `cw-templated demo` |
| `o4a_three_method_h0_comparison_magnified.png` | Fig. 17 | `External Comparison Result` | Joint CQG Section 5 comparison across Templated, $\mathcal{F}$-statistic, and `CWInPy` | N/A (multi-pipeline comparison; attributed to all 5 co-authors under CC BY 4.0) | Requires authorized LIGO O4a data + LALSuite `ComputeFstatistic_v2` + `CWInPy` |
| `o4a_three_method_phase_comparison_magnified.png` | Fig. 19 | `External Comparison Result` | Joint CQG Section 5 comparison across Templated, $\mathcal{F}$-statistic, and `CWInPy` | N/A (multi-pipeline comparison; attributed to all 5 co-authors under CC BY 4.0) | Requires authorized LIGO O4a data + LALSuite `ComputeFstatistic_v2` + `CWInPy` |

### B. Pipeline Architecture (`docs/assets/architecture/`)

| Repository Asset | Category | License | Generator Script | Reproducibility Status |
| :--- | :--- | :---: | :--- | :--- |
| `pipeline_architecture.{png,svg}` | `Pipeline Architecture` | MIT | `scripts/generate_architecture_diagram.py` | **100% locally reproducible** |

### C. Synthetic Demonstrations & Statistical Validation (`docs/assets/synthetic_validation/`)

| Repository Asset | Category | License | Generator Command | Reproducibility Status |
| :--- | :--- | :---: | :--- | :--- |
| `monte_carlo_validation.{png,svg}` | `Statistical Validation Experiment` | MIT | `python scripts/generate_showcase_assets.py` (`seed=2026`) | **100% locally reproducible** |
| `h1_gated_ensemble_overview.{png,svg}` | `Synthetic Demonstration` | MIT | `cw-templated demo --seed 2026` / `scripts/generate_showcase_assets.py` | **100% locally reproducible** |
| `h1_gated_vs_ungated.{png,svg}` | `Synthetic Demonstration` | MIT | `cw-templated demo --seed 2026` / `scripts/generate_showcase_assets.py` | **100% locally reproducible** |
| `h1_pulsar_04_quadrature_phase.{png,svg}` | `Synthetic Demonstration` | MIT | `cw-templated demo --seed 2026` / `scripts/generate_showcase_assets.py` | **100% locally reproducible** |
| `h1_pulsar_10_cumulative_snr.{png,svg}` | `Synthetic Demonstration` | MIT | `cw-templated demo --seed 2026` / `scripts/generate_showcase_assets.py` | **100% locally reproducible** |

### D. Local Computational Benchmarks (`docs/assets/benchmarks/`)

| Repository Asset | Category | License | Generator Command | Reproducibility Status |
| :--- | :--- | :---: | :--- | :--- |
| `benchmark_scaling.{png,svg}` | `Local Computational Benchmark` | MIT | `cw-templated benchmark --seed 2026` / `scripts/generate_showcase_assets.py` | **100% locally reproducible** (timings hardware-dependent) |

---

## 2. How Original O4 Plotting Scripts Map to `src/cw_templated/`

During operational LIGO O4 monitoring, per-detector plotting scripts generated individual pulsar time series (`Cumulative_SNR`, `h0_Weighted_Avg_SFT`, `Cos_Sin_Phase`, `Phase`), ensemble calibration summaries (`SUM_h0_WAvgbyPulsar`, `SUM_FractionalDifference`, `SUM_PhasebyPulsar`, `SUM_TimeOffset`), gated-vs-ungated overlays, and daily HTML web pages using hardcoded cluster directories and pickled `.npy` dictionary caches.

In this public release, **all scientific plotting and reporting capabilities of those original scripts have been refactored into clean, strictly typed, cluster-agnostic library APIs**:

- Per-pulsar 4-figure diagnostic suite → `cw_templated.plotting.plot_pulsar_diagnostics`
- Ensemble 4-panel calibration overview → `cw_templated.plotting.plot_ensemble_summary_suite`
- Gated vs. ungated strain comparison → `cw_templated.plotting.plot_gated_vs_ungated_comparison`
- Daily monitoring HTML5 portal & summary tables → `cw_templated.reporting.build_html_dashboard`, `export_calibration_tsv`, `export_calibration_csv`, `export_summary_json`

Raw cluster scripts containing internal observatory paths, pickled `.npy` assumptions, or hardcoded calibration directories are intentionally **not** uploaded verbatim (enforced automatically by `TestRepositorySanitization` in `tests/test_pipeline_and_segments.py`).

---

## 3. Excluded Figures & Materials Log

The following items were audited during release preparation and **intentionally excluded** from this public repository:

| Material / Figure | Reason for Exclusion | Public Alternative / Link |
| :--- | :--- | :--- |
| **Baxi et al. (2026), Figs. 10–13** ($\mathcal{F}$-statistic-only plots) | Produced by collaborator-maintained `lalpulsar_ComputeFstatistic_v2` pipeline rather than this templated package; excluded to avoid implying sole authorship and to keep repo focused. | View in official CC BY 4.0 article: [DOI: 10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb); quantitative summary in Table 3 ([Research Results](research_results.md)). |
| **Baxi et al. (2026), Figs. 14–15** (Bayesian `CWInPy`-only violin plots) | Produced by collaborator-maintained `CWInPy` Bayesian pipeline (M. Pitkin); excluded to respect clear method ownership boundaries. | View in official CC BY 4.0 article: [DOI: 10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb); quantitative summary in Table 3 ([Research Results](research_results.md)). |
| **Baxi et al. (2026), Figs. 16 & 18** (full-scale three-method comparisons) | Redundant with magnified companions **Figs. 17 & 19** (included), which better resolve the precision differences while minimizing repo binary footprint. | View in official CC BY 4.0 article: [DOI: 10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb). |
| **`arXiv:2601.09918v1` (Jan 2026) pre-revision PNGs** | Superseded by the peer-reviewed CQG Version of Record (May–July 2026), which corrected ensemble fractional-$h_0$ uncertainty weighting in Fig. 6 and added Table 3 & Figs. 16–19. | Superseded by official CQG VoR figures in `docs/assets/published_results/`. |
| **Full publisher article PDF (`cqg_vor.pdf`)** | Repository avoids redistributing complete journal PDFs when official open-access DOI and arXiv links are permanently hosted. | Read/download directly from [IOPscience (CC BY 4.0)](https://doi.org/10.1088/1361-6382/ae7adb) or [arXiv:2601.09918](https://arxiv.org/abs/2601.09918). |
| **Unpublished Ph.D. dissertation chapters / figures & post-O4a (O4b/O4c) plots** | Not yet publicly deposited or cleared for open redistribution; O4b/O4c results are outside the published O4a scope of Baxi et al. (2026). | Will be added only after formal public deposit/approval; see [Publications](publications.md#4-doctoral-dissertation-status). |
| **Proprietary LIGO SFTs, raw strain frames, JPL ephemeris binaries, cluster `.cfg` files** | Restricted collaboration / cluster artifacts; must never be distributed in public Git repositories. | Use authorized IGWN/GWOSC data locally with `LALPulsarTemplateBackend` ([IGWN Integration](igwn_integration.md)) or run standalone synthetic workflows (`cw-templated demo`). |
