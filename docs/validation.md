# Scientific & Statistical Verification

All quantitative verification experiments below are executed deterministically on **100% synthetic data** (`pytest -v` and `python scripts/generate_showcase_assets.py`).

## 1. Monte Carlo Uncertainty Calibration & Coherent SNR Scaling

![Synthetic Monte Carlo Statistical Validation](assets/synthetic_validation/monte_carlo_validation.png)

*Figure 1 (Synthetic): Standardized pull calibration ($N_{\text{trials}} = 200$, $N_{\text{SFT}} = 32$, $K = 25$ off-source sidebands, `seed = 2026`) and coherent $\mathrm{SNR} \propto \sqrt{N_{\text{SFT}}}$ scaling.*

### Measured Monte Carlo Summary (`seed = 2026`, `N_trials = 200`, `N_SFT = 32`, `K = 25`, `ddof = 1`)

| Estimator | Mean Pull $\bar{z}$ (ideal `0.00`) | Pull Std $s_z$ (large-$N$ asymp. $\sqrt{49/45} \approx 1.04$) | $1\sigma$ Coverage (ideal `68.3%`) | $2\sigma$ Coverage (asymp. `~94.5%`) |
| :--- | ---: | ---: | ---: | ---: |
| In-phase $\hat{h}_{0,\cos}$ | `-0.10` | `0.98` | `71.0%` | `94.5%` |
| Quadrature $\hat{h}_{0,\sin}$ | `-0.06` | `1.01` | `70.5%` | `94.5%` |
| Phase residual $\Delta\phi$ | `-0.06` | `1.01` | `70.5%` | `93.0%` |

### Finite-Sideband Inverse-$\chi^2$ Behavior (`K = 5` vs. `K = 25`)

As derived in [Mathematical Formulation](mathematical_formulation.md#5-on-cumulative-inverse-variance-accumulation), under locally white, mutually independent Gaussian off-source sidebands and independent SFT epochs, weighting by random per-epoch sample variances $w_n = 1 / s_n^2$ ($\nu = 2K - 1$ degrees of freedom for `ddof = 1`) yields an unbiased scale-mixture-of-Gaussians pull whose variance interpolates from exact Student-$t_\nu$ ($\nu / (\nu - 2)$ at $N = 1$) up to the large-epoch ($N \to \infty$) asymptotic dispersion $\sqrt{\nu / (\nu - 4)}$ for $\nu > 4$:

- **Default O4 configuration (`K = 5`, $\nu = 9$):** Interpolates from $\sqrt{9/7} \approx 1.134$ ($N = 1$) through $\approx 1.320$ ($N = 24$, $2\sigma$ coverage $\approx 87.1\%$) to the large-$N$ asymptotic limit $\sqrt{9/5} \approx 1.342$ ($2\sigma$ coverage $\approx 86.4\%$). Verified empirically in `tests/test_monte_carlo_validation.py` (`seed = 202604`, 120 trials, $N = 24$).
- **Large-sideband regime (`K = 25`, $\nu = 49$):** Finite-$N$ ($N = 32$: $\approx 1.043$) and large-$N$ asymptotic ($\sqrt{49/45} \approx 1.0435$, $2\sigma$ coverage $\approx 94.5\%$) agree closely. Verified empirically in both `tests/test_monte_carlo_validation.py` (`seed = 202605`) and Figure 1 above.

## 2. Controlled Paired Time-Domain Inverse-Tukey Gating Verification

Using identical underlying signal, colored O4-scale Gaussian noise, and time-domain transient burst realizations across 12 synthetic pulsars (10 isolated + 2 binary, 120 SFTs, `glitch_rate = 0.25`, `seed = 2026`):

| Synthetic Stream (`H1`) | Weighted $\langle \delta h_0 / h_0 \rangle$ | $\chi^2_\nu(h_0)$ | Weighted $\langle \Delta t \rangle$ [$\mu$s] | $\chi^2_\nu(\Delta\phi)$ |
| :--- | ---: | ---: | ---: | ---: |
| `H1 Ungated` (time-domain glitches unexcised) | `+0.0026 +/- 0.0049` | `1.87` | `-3.56 +/- 1.66` | `1.00` |
| `H1 Gated` (smooth inverse-Tukey window) | `+0.0013 +/- 0.0044` | `1.18` | `-2.16 +/- 1.48` | `0.83` |

- **Null Control Test (`glitch_rate = 0.0`):** `test_paired_gating_null_case_is_bit_identical` verifies that when no glitches occur, $w_{\text{gate}}(t) \equiv 1$ and Ungated and Gated SFTs are bit-for-bit identical (zero artificial bias).
- **Window Duty Integral:** `test_inverse_tukey_gate_window_exact_properties` verifies the exact closed-form integral $\frac{1}{T_{\text{SFT}}}\int_0^{T_{\text{SFT}}}(1 - w_{\text{gate}}(t))\,dt = (2 h_{\text{core}} + t_{\text{taper}}) / T_{\text{SFT}}$.

## 3. Independent Reference Cross-Checks (`pytest`)

- **Numerical Kepler Solver:** `solve_kepler_equation` verified to `< 1e-11 rad` against independent `scipy.optimize.brentq` root-finding across $e \in \{0.0, 0.05, 0.25, 0.65, 0.92\}$.
- **Independent Monochromatic Dirichlet Reference:** `test_independent_analytic_monochromatic_reference_and_timing_sign` constructs a direct analytic $\operatorname{sinc}$-leaked narrowband spectrum (independent of `AnalyticCWSimulatorBackend`) and verifies exact $h_0$, four-quadrant $\Delta\phi$, and timing-offset sign ($\Delta t = -25.0\,\mu\text{s}$).
- **Grid Alignment & Robustness:** Explicitly verified rejection of 1-bin shifted frequency grids, drifted frequency coordinates, `NaN`/`inf` spectra (plus `skip_invalid_epochs=True` recovery), zero-power templates, insufficient sidebands, and low-SNR Ricean positive bias flagging.
