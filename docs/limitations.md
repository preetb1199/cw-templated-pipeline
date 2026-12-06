# Scope, Assumptions & Limitations

Scientific software must clearly state what it models, what it approximates, and where its operational boundaries lie.

## 1. Synthetic Simulator vs. LALSuite (`AnalyticCWSimulatorBackend` vs. `LALPulsarTemplateBackend`)

`AnalyticCWSimulatorBackend` is **not** an exact drop-in replacement for LALSuite (`lalpulsar`) or the operational LIGO O4 cluster pipeline:

| Aspect | `AnalyticCWSimulatorBackend` (Standalone) | `LALPulsarTemplateBackend` (IGWN Production) |
| :--- | :--- | :--- |
| **Detector antenna response** | Exact 3D ECEF detector-tensor contraction (`Detector.response_tensor` + IAU 1982 GMST + historical GPS leap seconds; verified `< 5 × 10⁻⁷` vs. `lal.ComputeDetAMResponse`) | `XLALComputeDetAMResponse` via `lalpulsar` |
| **Solar-system ephemeris** | Circular heliocentric Earth orbit ($v_\oplus/c = 9.936 \times 10^{-5}$, J2000 obliquity & orbital longitude) | Full JPL DE405 Earth/Sun ephemerides (`earth00-40-DE405.dat.gz`, `sun00-40-DE405.dat.gz`) |
| **Relativistic timing** | Geometric solar + exact numerical Keplerian binary Rømer delay (Newton-Raphson + bisection fallback, `< 10⁻¹² rad`) | Full barycentric Rømer, Einstein, and Shapiro delays |
| **Detector noise** | Analytic smooth O4-scale colored Gaussian ASD | Real non-stationary interferometer strain with spectral lines, violin modes, and environmental artifacts |
| **Transient glitches & gating** | Localized baseband Gaussian bursts excised by smooth time-domain inverse-Tukey windows at **known (oracle) synthetic glitch locations** | Real interferometer instrumental glitches detected and excised by full-band O4 self-gating pipelines |
| **Bandwidth synthesis** | Complex heterodyned baseband FFT over narrowband slice (exact `Decimal` mod-1 multi-year carrier-phase reduction) | Full-band `CWSimulator` / `lalpulsar_Makefakedata_v5` SFT generation |

Accordingly, `AnalyticCWSimulatorBackend` should be used for algorithmic verification, Monte Carlo testing, benchmarking, and demonstration—**not** for analyzing real LIGO strain SFTs (which require `LALPulsarTemplateBackend` with matching JPL ephemerides).

## 2. Statistical Estimator Assumptions & Regimes

1. **Finite-Sideband IVW Dispersion:** Under idealized locally white, mutually independent Gaussian off-source sidebands and independent SFT epochs, random per-epoch sample variances in $w_n = 1/s_n^2$ ($\nu = 2K - 1$ for `ddof = 1`) inflate the standardized pull dispersion from exact Student-$t_\nu$ ($\sqrt{\nu/(\nu - 2)}$ at $N = 1$) up to the large-epoch ($N \to \infty$) asymptotic limit $\sqrt{\nu/(\nu - 4)}$ for $\nu > 4$. At the O4 default $K = 5$ ($\nu = 9$), this gives $\approx 1.320$ at $N = 24$ ($2\sigma$ coverage $\approx 87.1\%$) and $\sqrt{9/5} \approx 1.342$ asymptotically ($2\sigma \approx 86.4\%$). Increasing `off_source_sidebands` (e.g., $K = 25 \implies \operatorname{std}_\infty(z) \approx 1.0435$, $2\sigma \approx 94.5\%$) reduces this finite-DOF inflation when the local noise PSD is smooth across a wider band.
2. **Low-SNR Ricean Bias:** Because $\hat{h}_0 = \sqrt{\hat{h}_{0,\cos}^2 + \hat{h}_{0,\sin}^2} \ge 0$, amplitude estimates become positively biased and linearized phase uncertainties lose validity at low SNR (flagged automatically below `LOW_SNR_WARNING_THRESHOLD = 3.0` via `low_snr_regime = True`).
3. **Locally Flat Off-Source Background:** Off-source sideband noise estimation assumes adjacent shifted bands share the same local PSD as the signal support and are free of narrow spectral lines (e.g., power-mains harmonics or calibration lines).
4. **Quadrature Independence:** Uncertainty propagation assumes uncorrelated real and imaginary noise projections ($\operatorname{Cov}(\hat{h}_{0,\cos}, \hat{h}_{0,\sin}) = 0$), which holds for circularly symmetric stationary noise.
5. **Greedy Peak-Centered Spectral Support:** `find_spectral_support` expands greedily outward from the peak template bin to match the operational O4 pipeline convention; for unimodal Doppler-broadened CW lines this closely tracks the compact signal support, though for pathological multi-modal spectra it is not guaranteed to equal the globally shortest interval capturing $\ge 99\%$ power.

## 3. External Comparison Methods Not Included

In Baxi et al. (*Class. Quantum Grav.* **43**, 135019, 2026), the Templated Matched-Filter Method is compared against two independent methods: a frequentist $\mathcal{F}$-statistic pipeline and a Bayesian parameter-estimation pipeline. Those comparison implementations belong to their respective external frameworks and authors and are **not** bundled in this repository.

## 4. Operational & Storage Boundaries

- **Concurrency:** `atomic_save_epoch_shard` provides atomic directory-entry replacement (`os.replace`) and optional `fsync=True` durability, but does not implement inter-process file locking; parallel archive builders must partition writes across disjoint `(detector, gating_mode, pulsar_id, date)` shards.
- **LALSuite Verification:** Optional LALSuite integration tests (`pytest -m igwn`) are skipped automatically in environments where `lalpulsar` is not installed; live cluster SFT ingestion cannot be verified outside an authorized IGWN environment.
