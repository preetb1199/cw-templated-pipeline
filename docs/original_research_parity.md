# Original O4 Research Pipeline vs. Public Package Parity

This document maps the scientific algorithms and operational workflows of the **original LIGO O4 cluster pipeline** (used to produce the peer-reviewed O4a measurements in Baxi et al., *Class. Quantum Grav.* **43**, 135019, 2026) to this **refactored public Python package** (`cw_templated`, v1.1.1).

Every component is classified explicitly into one of five parity categories so researchers and reviewers can see exactly what matches bit-for-bit, what has been scientifically hardened, what is synthetic-only, and what remains specific to operational LIGO computing clusters.

---

## 1. Exact Mathematical Parity (Core Estimator)

| Component | Original Operational O4 Pipeline | Public Package (`cw_templated`) | Parity Notes |
| :--- | :--- | :--- | :--- |
| **Narrowband SFT slicing** | `2 Hz` band centered on instantaneous pulsar frequency using `1800 s` SFTs (`df = 1/1800 Hz`) | `slice_narrowband_spectrum` (`SFTConfig.tsft_seconds = 1800`, `narrowband_hz = 2.0`) | Identical bin-grid geometry and `df = 1/T_SFT`; guards against `np.arange` endpoint overshoot. |
| **99%-power spectral support** | Greedy peak-centered bin expansion around the maximum template power bin until $\ge 99\%$ total band power is captured | `find_spectral_support` (`power_capture_threshold = 0.99`) | Identical greedy peak-centered algorithm; explicitly prevents negative-index wraparound near band boundaries. |
| **Complex coherent matched filter** | In-phase $\Re\{P_k\}$ and quadrature $\Im\{P_k\}$ projections of detector SFT onto complex-conjugated template normalized by $\Lambda_k = \sum |s_T|^2 / h_{\text{inj}}^2$ | `TemplatedMatchedFilter.analyze` (`matched_filter.py`) | Exact algebraic identity; verified against independent closed-form monochromatic references and live LALSuite templates. |
| **Off-source sideband noise estimation** | $2K = 10$ adjacent non-overlapping off-source control bands ($m = \pm 1, \dots, \pm 5$) of identical bin width $B_k$ | `SFTConfig(off_source_sidebands=5, sideband_ddof=1)` | Exact sideband geometry. Passing `sideband_ddof=0` reproduces the legacy NumPy population-std scaling verbatim; `sideband_ddof=1` (default) applies Bessel's unbiased sample-variance correction. |
| **Equivalent interferometer timing offset** | $\Delta t = \Delta\phi / (2\pi f_0)$ converted to microseconds | `PulsarRecoverySeries.time_offset_us` | Exact sign and scaling convention verified across all four phase quadrants. |
| **Isolated & binary LALSuite template dispatch** | `lalpulsar.simulateCW.CWSimulator` for isolated sources; `lalpulsar_Makefakedata_v5` for binary sources using JPL DE405 ephemerides | `LALPulsarTemplateBackend.synthesize_sft` (`templates.py`) | Identical LALSuite synthesis backends; verified live locally with `lalsuite 8.0.1.1` and DE405 ephemerides (and via mocked interface tests in standard CI). |

---

## 2. Scientifically & Numerically Improved in the Public Package

| Component | Original O4 Implementation | v1.1.1 Public Package Hardening | Why It Matters |
| :--- | :--- | :--- | :--- |
| **Cumulative IVW accumulation** | $O(N^2)$ prefix re-summation loop | Vectorized $O(N)$ median-scaled `cumsum` with overflow/underflow-safe running-minimum fallback (`_cumulative_ivw`) | Exact algebraic equivalence to $< 10^{-12}$ relative error with ~900× speedup at $N = 10{,}000$ SFTs and resilience across extreme variance spreads. |
| **Zero-amplitude / undefined-phase propagation** | Standard division by $\hat{h}_0$ could yield `0/0` or degenerate zero errors at exact cancellation | `_propagate_amplitude_and_phase` sets `phase_rad = NaN`, `sigma_phase_rad = NaN`, `phase_defined = False`, and positive RMS `sigma_h0` when $\hat{h}_0 = 0$; excludes undefined-phase pulsars from ensemble timing averages | Prevents spurious zero-error phase measurements or `NaN` propagation into JSON/HTML calibration summaries. |
| **DFT grid & metadata validation** | Assumed equal-length real and template narrowband arrays shared the same bins | Validates embedded `gps_epoch`, `tsft_sec`, finite strictly increasing contiguous non-negative bins, $f_b = b/T_{\text{SFT}}$, and cross-grid alignment within `freq_alignment_tol_bins` | Eliminates silent bin-shift or frequency-drift bugs that would bias phase and timing estimates. |
| **Sideband variance estimator** | NumPy default `ddof=0` | Configurable `sideband_ddof=1` (default unbiased sample variance) with explicit `ddof=0` parity switch | Reduces systematic finite-sample uncertainty underestimation by $\sqrt{\nu/(\nu+1)}$ while keeping exact legacy reproducibility. |
| **Ensemble goodness-of-fit diagnostics** | Zero-bias null $\chi^2_\nu$ only | Reports both zero-bias null $\chi^2_\nu$ ($\text{dof}=N$) and internal consistency $\chi^2_\nu$ about the weighted mean ($\text{dof}=N-1$, `NaN`/JSON `null` for $N \le 1$) | Separates global calibration offset from inter-pulsar scatter cleanly. |
| **Active segment filtering** | Brute-force per-epoch scan over daily text files | Coalesced $O(N \log M)$ binary-search `SegmentIndex` with $\pm 1$-day UTC midnight-crossing margin and strict malformed-file validation | Exact containment parity with >1,000× speedup and no dropped segments spanning UTC midnight. |
| **LALSuite SFT frequency grid reading** | Assumed fixed `f0` grid from requested command arguments | Reads authoritative `sft.f0`, `sft.deltaF`, and `sft.epoch` directly from the returned LALSuite SFT struct | Prevents bin misalignment if LALSuite snaps the requested band edge to DFT bin boundaries. |

---

## 3. Generalized & Refactored Research Software Architecture

- **Archive persistence (`pipeline.py`):** Pickle-free (`allow_pickle=False`) compressed `.npz` daily shards written atomically via unique same-directory temporary files + POSIX `os.replace` + optional file & parent-directory `fsync`, carrying versioned UTF-8 JSON provenance metadata (`__meta__.npy`, format `1.1`) and duplicate-ZIP-member rejection.
- **Audit & backfill state machine (`pipeline.py`):** Distinguishes `AuditMode.AUTHORITATIVE` (against an explicit upstream SFT epoch manifest) from `AuditMode.SELF_CONSISTENCY` (`UNVERIFIED_EMPTY` vs. confirmed `EMPTY_UPSTREAM`), detects template parameter/backend/bin-grid provenance conflicts before reuse, and refuses accidental `--backend analytic` backfill on non-synthetic configs unless explicitly overridden.
- **Configuration, provenance & reporting (`config.py`, `reporting.py`, `cli.py`):** Strict TOML validation rejecting unknown sections/keys and non-integral floats, explicit 3-state `DataProvenance` (`synthetic` / `observational` / `unknown`), RFC 8259 strict JSON (`allow_nan=False`), HTML-escaped zero-JS dashboards with path-traversal containment, and 8 composable CLI subcommands.

---

## 4. Synthetic-Only Components (Public Standalone Verification)

These modules exist strictly so external users and CI runners can exercise and validate the full matched-filter, gating, plotting, and reporting pipeline without proprietary LIGO strain data or LALSuite installations:

- **`AnalyticCWSimulatorBackend` (`templates.py`):** Baseband narrowband CW synthesizer using exact 3D ECEF detector-tensor antenna patterns (`Detector.response_tensor` + IAU 1982 GMST + historical GPS leap seconds, verified to `< 5 × 10⁻⁷` against `lal.ComputeDetAMResponse`), circular-orbit solar Rømer delay aligned to J2000.0, vectorized Newton-Raphson + bisection Kepler solver (`solve_kepler_equation`, `< 10⁻¹² rad` residual up to $e = 0.999$), exact `Decimal` multi-decade carrier-phase reduction, and modeled O4-scale colored Gaussian noise.
- **Paired synthetic gating demonstration (`simulate_paired_observation_datasets`):** Injects localized baseband time-domain transient glitches and applies smooth inverse-Tukey gating windows (`build_inverse_tukey_gate`) at known (oracle) glitch locations on identical underlying signal + noise realizations. In real LIGO data, self-gating triggers are produced upstream by observatory time-domain conditioning rather than known synthetic timestamps.
- **`generate_synthetic_o4_catalog`:** Generates a 12-pulsar synthetic catalog (10 isolated + 2 eccentric binaries) with fixed PRNG seed (`2026`). Real O4 injection `.cfg` catalogs are not redistributed here.

---

## 5. Operational LIGO Cluster Components Excluded from the Public Repository

To respect LIGO data-governance, security, and publication policies, the following operational cluster artifacts are intentionally **not** bundled:

- Raw or calibrated LIGO H1/L1 strain SFTs (O4a, O4b, O4c) and real observatory gating metadata.
- Proprietary/internal hardware-injection `.cfg` files and cluster filesystem paths.
- Automated cluster cron/HTCondor submission scripts, LIGO server webroot upload hooks, and cluster-specific daily segment queries.
- JPL DE405 ephemeris binary archives (`earth00-40-DE405.dat.gz`, `sun00-40-DE405.dat.gz` — provided by IGWN/LALSuite distributions).
- Unpublished doctoral dissertation figures and restricted full-O4 / O4b / O4c results (archived privately offline; see [`docs/figure_provenance.md`](figure_provenance.md)).
