# Changelog

All notable changes to `cw-templated-pipeline` are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

## [1.1.2] - 2026-12-06

### Targeted Closure Hardening
- **Authoritative Manifest Contract (`pipeline.py`, `cli.py`, `docs/data_formats.md`):** Explicitly separated calendar dates confirmed empty in `expected_epochs_by_date` (`manifest[day] == []` → `AuditMode.AUTHORITATIVE`, `DayAuditStatus.EMPTY_UPSTREAM`) from dates absent from the manifest (`AuditMode.SELF_CONSISTENCY`, `DayAuditStatus.UNVERIFIED_EMPTY`, or `ValueError` via `require_complete_manifest=True` / `--require-complete-manifest`). `cw-templated simulate` now populates every calendar date in `[start_date, end_date]` inside `simulation_manifest.json`.
- **Legacy Archive Partial-Backfill Provenance Protection (`pipeline.py`):** Hardened `backfill_day_templates` and `_check_template_metadata_compatibility` so partial backfills of legacy template shards lacking `__meta__.npy` (or missing `backend`/`pulsar_fingerprint`) refuse by default rather than silently attributing the newly selected backend and pulsar fingerprint to untouched legacy templates; passing `overwrite_conflicts=True` regenerates the full shard cleanly with truthful provenance.
- **Strain-Scale Test Tolerances (`tests/`):** Added explicit `abs=0.0` / `atol=0.0` to strain-scale and sub-`1e-12` assertions (`test_audit_regressions.py`, `test_pipeline_and_segments.py`, `test_matched_filter.py`) so default absolute tolerances (`1e-12` / `1e-8`) cannot mask errors on `O(10^-24)` strain amplitudes, and added targeted regression tests for both the authoritative manifest contract and legacy partial-backfill provenance protection.

## [1.1.1] - 2026-12-06

### Scientific, Mathematical & Physical Correctness Hardening
- **Exact 3D ECEF Detector-Tensor Antenna Patterns (`models.py`, `templates.py`):** Replaced the approximate JKS98 angle formula in `compute_antenna_patterns` (which omitted `GMST(J2000.0)` and had an arm-azimuth convention mismatch) with exact 3D ECEF detector-tensor contraction (`Detector.response_tensor`), IAU 1982 GMST (`compute_gmst_rad`), and a historical GPS-UTC leap-second table (`gps_leap_seconds`). Verified to `< 5 × 10⁻⁷` against live `lal.ComputeDetAMResponse` for both H1 and L1.
- **Solar Orbital Phase & Multi-Decade Carrier-Phase Precision (`templates.py`):** Added J2000.0 Earth mean longitude (`EARTH_L0_J2000_RAD`) to `_barycentric_time_delay` and exact `Decimal` mod-1 multi-year carrier-phase reduction (`_exact_cycles_mod1`), verified to `< 10⁻¹⁴` cycles over 30-year spans.
- **Kepler Solver Robustness (`templates.py`):** Added convergence residual verification, guaranteed bracketed bisection fallback for extreme eccentricities (verified to `< 10⁻¹¹ rad` vs. `scipy.optimize.brentq` up to $e = 0.999$), empty-array handling, and input validation.
- **Exact Zero-Amplitude & Undefined-Phase Semantics (`matched_filter.py`, `models.py`):** At exact quadrature cancellation ($r = 0$), `phase_rad` and `sigma_phase_rad` are explicitly `NaN`, `phase_defined = False`, `sigma_h0` uses the strictly positive quadrature RMS scale $\sqrt{\frac{1}{2}(\sigma_x^2 + \sigma_y^2)}$, and `EnsembleCalibrationSummary` excludes undefined-phase pulsars from ensemble timing averages while returning `NaN` (JSON `null`) for fitted-mean $\chi^2_\nu$ when $N \le 1$.
- **Extreme IVW Spread & Single-Grid SFT Integrity (`matched_filter.py`, `models.py`):** Added `_cumulative_ivw` with a running-minimum rescaling fallback for variance spreads exceeding $10^{150}$, single-grid integrity validation (finite strictly increasing contiguous non-negative bins, $f_b = b/T_{\text{SFT}}$, matching embedded `gps_epoch` and `tsft_sec`), read-only NumPy arrays on frozen data models, duplicate `pulsar_id` rejection, and required binary orbital parameter validation.
- **Live Local LALSuite Verification (`templates.py`, `tests/test_audit_regressions.py`):** Hardened `LALPulsarTemplateBackend` to read authoritative `sft.f0`, `sft.deltaF`, and `sft.epoch` from returned SFT headers, check executables/ephemerides, and enforce subprocess timeouts. Verified live locally with `lalsuite 8.0.1.1` and JPL DE405 ephemerides for both isolated (`CWSimulator`) and eccentric binary (`lalpulsar_Makefakedata_v5`) synthesis and matched-filter recovery (`@pytest.mark.igwn`, skipped in standard CI where `lalsuite` is unavailable).

### Operational Durability, Security, Plotting & Benchmarks
- **Archive Audits & Provenance Safety (`pipeline.py`, `cli.py`):** Introduced `AuditMode` (`AUTHORITATIVE` via `--manifest` vs. `SELF_CONSISTENCY` with `DayAuditStatus.UNVERIFIED_EMPTY`), versioned pickle-free `__meta__.npy` shard metadata (`ARCHIVE_FORMAT_VERSION = "1.1"`), duplicate-ZIP-member rejection, POSIX parent-directory `fsync`, backfill provenance & bin-grid conflict checks (`--overwrite-conflicts`), strict/permissive `load_and_analyze_archive`, and an analytic-backfill guard on non-synthetic configs.
- **Segment & Config Hardening (`segments.py`, `config.py`):** Added direct `SegmentIndex` constructor validation, `strict` mode + warning logging on malformed segment files, a $\pm 1$-day UTC midnight-crossing directory margin, strict TOML unknown-key and non-integral float/bool rejection, and explicit `DataProvenance` (`synthetic` / `observational` / `unknown`).
- **Strict RFC 8259 JSON, HTML Security & CLI UX (`reporting.py`, `cli.py`):** Unified `cw-templated report` onto `render_report_from_summary_json` with strict enum/schema validation, path-traversal containment, full HTML escaping, and `allow_nan=False` (`NaN -> null`); added clean exit code `2` validation and `--overwrite` workspace protection to `demo`/`simulate`.
- **Plotting & Benchmark Methodology (`plotting.py`, `benchmarks.py`):** Fixed `logsafe_asymmetric_yerr` for arbitrary positive magnitudes (`y < 1e-32`), isolated Matplotlib style via `plt.rc_context` + `try/finally: plt.close(fig)`, used exact historical `gps_leap_seconds`, added pre-timing numerical equivalence checks, warm-up + median/IQR timings, wall-clock timing separated from `tracemalloc`, and process peak RSS metadata.

### Documentation, Licensing & CI
- Polished `README.md` first-screen presentation, added verified individual scientific contributions section, fixed demo portal path (`./demo_output/index.html`) and `demo` vs. `simulate` archive description, and refined numerical claims.
- Added dedicated [`docs/assets/published_results/LICENSE_CC_BY_4.0.md`](docs/assets/published_results/LICENSE_CC_BY_4.0.md), [`docs/original_research_parity.md`](docs/original_research_parity.md), and reproducible dependency snapshot [`constraints-verified.txt`](constraints-verified.txt).
- Hardened `.github/workflows/ci.yml` with explicit `permissions: contents: read`, automated relative Markdown link & `CITATION.cff` validation, and tutorial notebook execution smoke testing.

## [1.1.0] - 2026-12-05

### Scientific & Mathematical Improvements
- **Frequency-Grid Alignment Validation**: `TemplatedMatchedFilter.analyze` now validates matching DFT bin indices and frequency coordinates (within configurable `freq_alignment_tol_bins`) between detector and template SFTs in addition to array lengths.
- **Exact Numerical Kepler Solver**: Replaced the first-order eccentricity approximation (`E ~ M + e sin M`) in `AnalyticCWSimulatorBackend` with a vectorized Newton-Raphson solver (`solve_kepler_equation`, `< 1e-13 rad` residual) and exact eccentric binary Rømer delay (`compute_binary_roemer_delay`), verified against `scipy.optimize.brentq`.
- **Time-Domain Transient Glitches & Inverse-Tukey Gating**: Replaced phenomenological noise inflation and global amplitude attenuation with actual baseband time-domain transient burst injection and smooth inverse-Tukey gating windows (`build_inverse_tukey_gate`, `simulate_paired_observation_datasets`) on strictly controlled, paired signal+noise realizations. Clean epochs now have identical Ungated and Gated spectra (`w(t) == 1`).
- **Statistical Transparency**: Made off-source sideband `sideband_ddof` configurable (`1` unbiased sample std by default; `0` reproduces original O4 NumPy default), added low-SNR Ricean-bias indicator (`low_snr_regime`, flagged below `LOW_SNR_WARNING_THRESHOLD = 3.0`), added internal consistency reduced chi-squared metrics about the fitted weighted mean (`dof = N - 1`) alongside zero-bias null $\chi^2_\nu$ (`dof = N`), and documented the finite-sample Student-$t_\nu$ ($N=1$) vs. large-$N$ asymptotic inverse-$\chi^2$ pull dispersion $\sqrt{\nu/(\nu-4)}$ along with its independence and Gaussian noise assumptions.
- **Numerical Hygiene**: Added non-finite (`NaN`/`inf`) input guards with optional `skip_invalid_epochs=True`, median-scale normalized inverse-variance weights to avoid float64 overflow/underflow at $10^{-25}$ strain scales, and `wrap_phase_rad` utility.

### Typing, Packaging & CI Fixes
- Fixed all strict Mypy errors across Python 3.10–3.13 (`segments.py`, `templates.py`, `pipeline.py`, `plotting.py`) with zero `# type: ignore` suppressions.
- Added PEP 561 `py.typed` marker.
- Replaced the ad hoc Python 3.10 TOML parser with standard `tomli>=2.0.1; python_version < "3.11"`.
- Upgraded `atomic_save_epoch_shard` to write pickle-free `.npz` archives via unique same-directory temporary files with optional `fsync=True` durability and automatic temporary-file cleanup on failure.
- Expanded GitHub Actions CI to cover Python 3.10, 3.11, 3.12, and 3.13, formatting checks, Ruff, strict Mypy, pytest with coverage, wheel/sdist build verification, clean wheel installation, and end-to-end synthetic CLI verification.

### CLI, Reporting, Benchmarks & Documentation
- Expanded `cw-templated` CLI from 2 to 8 subcommands: `demo`, `validate-config`, `simulate`, `audit-archive`, `backfill-archive`, `analyze`, `report`, and `benchmark`.
- Upgraded static HTML5 portal (`reporting.py`) with explicit synthetic/archive provenance banners, per-pulsar diagnostic detail subpages, and downloadable JSON/TSV/CSV exports using strictly relative paths.
- Added reproducible local benchmark suite (`benchmarks.py`) and Monte Carlo statistical validation suite (`tests/test_monte_carlo_validation.py`).
- Rebuilt all synthetic showcase figures with unmistakable `[SYNTHETIC]` labels and companion SVG vector outputs under `docs/assets/synthetic_validation/` and `docs/assets/benchmarks/`.
- Integrated 11 verified, unaltered peer-reviewed LIGO O4a published figures from the *Classical and Quantum Gravity* Version of Record (Baxi et al. 2026, CC BY 4.0) under `docs/assets/published_results/`, plus a deterministic vector pipeline architecture diagram (`docs/assets/architecture/`).
- Added dedicated research and provenance documentation: `docs/research_results.md` (verified CQG Table 3 quantitative O4a findings), `docs/figure_gallery.md` (17 categorized figures), `docs/publications.md`, and `docs/figure_provenance.md` (asset mapping & excluded-figures log), alongside `CITATION.cff`, `CONTRIBUTING.md`, and an executable synthetic tutorial notebook.

## [1.0.0] - 2026-12-03

### Added
- Initial public release of the coherent frequency-domain templated matched-filter package (`cw_templated`), standalone `AnalyticCWSimulatorBackend`, `LALPulsarTemplateBackend`, coalesced `SegmentIndex`, `.npz` archive auditor/backfill, plotting suite, static HTML5 portal, and initial unit tests.
