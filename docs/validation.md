# Scientific & Statistical Verification

All quantitative verification experiments below are executed deterministically on **100% synthetic data** (`pytest -v` and `python scripts/generate_showcase_assets.py`). Machine-readable Monte Carlo metrics are persisted at [`docs/assets/synthetic_validation/monte_carlo_metrics.json`](assets/synthetic_validation/monte_carlo_metrics.json).

## 1. Monte Carlo Uncertainty Calibration & Coherent SNR Scaling

![Synthetic Monte Carlo Statistical Validation](assets/synthetic_validation/monte_carlo_validation.png)

*Figure 1 (Synthetic): Standardized pull calibration ($N_{\text{trials}} = 200$, $N_{\text{SFT}} = 32$, $K = 25$ off-source sidebands, `seed = 2026`) and coherent $\mathrm{SNR} \propto \sqrt{N_{\text{SFT}}}$ scaling.*

### Measured Monte Carlo Summary (`seed = 2026`, `N_trials = 200`, `N_SFT = 32`, `K = 25`, `ddof = 1`)

| Estimator | Mean Pull $\bar{z}$ (ideal `0.00`) | Pull Std $s_z$ (large-$N$ asymp. $\sqrt{49/45} \approx 1.04$) | $1\sigma$ Coverage (ideal `68.3%`) | $2\sigma$ Coverage (asymp. `~94.5%`) |
| :--- | ---: | ---: | ---: | ---: |
| In-phase $\hat{h}_{0,\cos}$ | `+0.02` | `0.99` | `68.0%` | `96.5%` |
| Quadrature $\hat{h}_{0,\sin}$ | `-0.05` | `0.94` | `69.5%` | `98.5%` |
| Phase residual $\Delta\phi$ | `-0.05` | `0.94` | `69.5%` | `98.5%` |

### Finite-Sideband Inverse-$\chi^2$ Behavior (`K = 5` vs. `K = 25`)

As derived in [Mathematical Formulation](mathematical_formulation.md#5-on-cumulative-inverse-variance-accumulation), under locally white, mutually independent Gaussian off-source sidebands and independent SFT epochs, weighting by random per-epoch sample variances $w_n = 1 / s_n^2$ ($\nu = 2K - 1$ degrees of freedom for `ddof = 1`) yields an unbiased scale-mixture-of-Gaussians pull whose variance interpolates from exact Student-$t_\nu$ ($\nu / (\nu - 2)$ at $N = 1$) up to the large-epoch ($N \to \infty$) asymptotic dispersion $\sqrt{\nu / (\nu - 4)}$ for $\nu > 4$:

- **Default O4 configuration (`K = 5`, $\nu = 9$):** Interpolates from $\sqrt{9/7} \approx 1.134$ ($N = 1$) through $\approx 1.320$ ($N = 24$, $2\sigma$ coverage $\approx 87.1\%$) to the large-$N$ asymptotic limit $\sqrt{9/5} \approx 1.342$ ($2\sigma$ coverage $\approx 86.4\%$). Verified empirically in `tests/test_monte_carlo_validation.py` (`seed = 202604`, 120 trials, $N = 24$).
- **Large-sideband regime (`K = 25`, $\nu = 49$):** Finite-$N$ ($N = 32$: $\approx 1.043$) and large-$N$ asymptotic ($\sqrt{49/45} \approx 1.0435$, $2\sigma$ coverage $\approx 94.5\%$) agree closely. Verified empirically in both `tests/test_monte_carlo_validation.py` (`seed = 202605`) and Figure 1 above.

## 2. Controlled Paired Time-Domain Inverse-Tukey Gating Verification

Using identical underlying signal, colored O4-scale Gaussian noise, and time-domain transient burst realizations across 12 synthetic pulsars (10 isolated + 2 eccentric binary, 120 SFTs, `glitch_rate = 0.25`, `seed = 2026`, with exact 3D ECEF detector-tensor antenna patterns and oracle-location inverse-Tukey gating windows):

| Synthetic Stream (`H1`) | Weighted $\langle \delta h_0 / h_0 \rangle$ | $\chi^2_\nu(h_0)$ | Weighted $\langle \Delta t \rangle$ [$\mu$s] | $\chi^2_\nu(\Delta\phi)$ |
| :--- | ---: | ---: | ---: | ---: |
| `H1 Ungated` (time-domain glitches unexcised) | `+0.0070 +/- 0.0045` | `2.38` | `-1.34 +/- 1.27` | `0.71` |
| `H1 Gated` (smooth inverse-Tukey window) | `+0.0085 +/- 0.0040` | `2.03` | `-0.78 +/- 1.13` | `0.54` |

- **Null Control Test (`glitch_rate = 0.0`):** `test_paired_gating_null_case_is_bit_identical` verifies that when no glitches occur, $w_{\text{gate}}(t) \equiv 1$ and Ungated and Gated SFTs are bit-for-bit identical (zero artificial bias).
- **Window Duty Integral:** `test_inverse_tukey_gate_window_exact_properties` verifies the exact closed-form integral $\frac{1}{T_{\text{SFT}}}\int_0^{T_{\text{SFT}}}(1 - w_{\text{gate}}(t))\,dt = (2 h_{\text{core}} + t_{\text{taper}}) / T_{\text{SFT}}$.
- **Per-Pulsar SNR Recovery:** Across all 12 synthetic pulsars in H1, inverse-Tukey gating improves matched-filter SNR by `1.07x`–`1.16x` (mean `1.12x`) and reduces ensemble amplitude and timing uncertainties by `~11%`.

## 3. Independent Reference & Live LALSuite Cross-Checks (`pytest`)

- **3D Detector-Tensor Antenna Patterns vs. Live `lal.ComputeDetAMResponse`:** `compute_antenna_patterns` (`Detector.response_tensor` + IAU 1982 GMST + historical GPS leap-second table) matches live `lal.ComputeDetAMResponse` (`lalsuite 8.0.1.1`) to `2.8 × 10⁻⁷` (H1) and `4.6 × 10⁻⁷` (L1), and is cross-checked against an independent 3D polarization-tensor contraction in `tests/test_audit_regressions.py`.
- **Live LALSuite Template Synthesis & Recovery (`@pytest.mark.igwn`):** Verified locally in an isolated `lalsuite 8.0.1.1` environment with JPL DE405 ephemerides (`CW_EARTH_EPHEM`, `CW_SUN_EPHEM`) for both an isolated pulsar (`CWSimulator`) and an eccentric binary pulsar (`lalpulsar_Makefakedata_v5`), recovering injected amplitude and phase cleanly (skipped in standard CI where `lalsuite` is not installed).
- **Numerical Kepler Solver:** `solve_kepler_equation` (Newton-Raphson + guaranteed bracketed bisection fallback) verified to `< 1e-11 rad` against independent `scipy.optimize.brentq` root-finding across $e \in \{0.0, 0.05, 0.25, 0.50, 0.65, 0.92, 0.99, 0.999\}$.
- **Multi-Decade Carrier Phase Precision:** `_exact_cycles_mod1` verified to `< 1e-14` cycles against exact arbitrary-precision `Decimal` arithmetic over a 30-year baseline at `1512 Hz`.
- **Independent Monochromatic Dirichlet Reference:** `test_independent_analytic_monochromatic_reference_and_timing_sign` constructs a direct analytic $\operatorname{sinc}$-leaked narrowband spectrum (independent of `AnalyticCWSimulatorBackend`) and verifies exact $h_0$, four-quadrant $\Delta\phi$, and timing-offset sign ($\Delta t = -25.0\,\mu\text{s}$).
- **Zero-Amplitude, Grid Integrity & Security Regressions:** `tests/test_audit_regressions.py` verifies exact `r = 0` undefined-phase handling (`NaN`/JSON `null`), extreme IVW weight spread (`> 1e240`), internally malformed SFT grids, archive provenance/conflict audits, strict TOML/CLI validation, HTML XSS/path-traversal protection, log-safe error bars for `y = 1e-100`, and end-to-end execution of `notebooks/synthetic_cw_tutorial.ipynb`.
