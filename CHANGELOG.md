# Changelog

All notable changes to `cw-templated-pipeline` are documented in this file.
This project follows [Semantic Versioning](https://semver.org/).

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
