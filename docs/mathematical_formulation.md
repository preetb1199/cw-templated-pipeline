# Mathematical Formulation

This document records the exact mathematical definitions implemented in `cw_templated`, their statistical assumptions, sign conventions, and verified edge-case behavior.

---

## 1. SFT Convention and Normalization

Let $x_n(t)$ denote the real interferometer strain time series during Short Fourier Transform (SFT) epoch $n \in \{1, \dots, N\}$ of duration $T_{\text{SFT}} = 1800\,\text{s}$ and frequency resolution $\Delta f = 1 / T_{\text{SFT}} \approx 5.556 \times 10^{-4}\,\text{Hz}$.

Following the LALSuite SFT continuous-time Fourier convention:

$$\tilde{x}_n(f_b) = \Delta t \sum_{j=0}^{M-1} x_n(t_j)\, e^{-i 2\pi f_b t_j}, \qquad f_b = b\,\Delta f$$

For stationary Gaussian detector noise with single-sided strain power spectral density $S_h(f)$ (amplitude spectral density $\text{ASD}(f) = \sqrt{S_h(f)}$ in $\text{Hz}^{-1/2}$), the real and imaginary parts of each positive-frequency DFT bin are independent zero-mean Gaussian random variables with standard deviation:

$$\sigma_{\operatorname{Re}}(\tilde{n}_b) = \sigma_{\operatorname{Im}}(\tilde{n}_b) = \frac{1}{2}\sqrt{T_{\text{SFT}}\, S_h(f_b)}$$

The templated matched filter retains the Fourier window normalization factor $w = 2 / T_{\text{SFT}}$ from the operational O4 implementation:

$$w = \frac{2}{T_{\text{SFT}}}$$

Note that $w^2$ cancels algebraically in the dimensionless ratio defining $\hat{h}_{0,\cos,n}$, $\hat{h}_{0,\sin,n}$, $\sigma_{\cos,n}$, and $\sigma_{\sin,n}$, while keeping intermediate quantities $P_{0,n}$ and $\Lambda_n$ in strain-squared units consistent with the original O4 analysis code.

---

## 2. Polarization Parameterization

For a triaxial neutron star emitting continuous waves with characteristic strain amplitude $h_0 > 0$ and spin-axis inclination $\iota$, the plus and cross polarization amplitudes are:

$$A_+ = \frac{1}{2} h_0 \left(1 + \cos^2\iota\right), \qquad A_\times = h_0 \cos\iota$$

Given $(A_+, A_\times)$ with $|A_\times| \le A_+$, the inverse mapping implemented in `PulsarInjection.h0` and `PulsarInjection.cosi` is:

$$h_{0,\text{inj}} = A_+ + \sqrt{A_+^2 - A_\times^2}, \qquad \cos\iota = \frac{A_\times}{h_{0,\text{inj}}}$$

---

## 3. Adaptive 99%-Power Spectral Support

Within a narrowband SFT slice of width $\Delta F_{\text{band}}$ (default $2.0\,\text{Hz}$, $\sim 3601$ bins) centered on $f(t_n) = f_0 + \dot{f}_1 (t_n - t_{\text{ref}})$, Doppler frequency drift and finite-window Dirichlet leakage distribute the template's energy across a narrow contiguous band around $b_{\text{peak}} = \arg\max_b |\tilde{h}_n(b)|^2$.

`find_spectral_support` greedily expands $[b_{\min}, b_{\max}]$ one bin left or right (choosing the larger neighbor $|\tilde{h}_n(b_{\min}-1)|^2$ vs. $|\tilde{h}_n(b_{\max}+1)|^2$, clamped to array boundaries `[0, B - 1]`) until:

$$\frac{\sum_{b=b_{\min}}^{b_{\max}} |\tilde{h}_n(b)|^2}{\sum_{b=0}^{B-1} |\tilde{h}_n(b)|^2} \ge \eta$$

with default $\eta = 0.99$. Let $L_n = b_{\max} - b_{\min} + 1$ denote the support width.

Before computing inner products, `TemplatedMatchedFilter.analyze` explicitly verifies that detector slice $\tilde{x}_n$ and template slice $\tilde{h}_n$ share identical lengths, identical integer DFT bin indices `bin_indices`, aligned frequencies (`|f_real - f_tmpl| <= tol_bins * df`), and strictly finite complex values.

---

## 4. Complex Matched Filter & Off-Source Sideband Noise Estimation

Define the zero-lag complex matched-filter inner product $P_{0,n}$ and template sensitivity normalization $\Lambda_n$:

$$P_{0,n} = w^2 \sum_{b=b_{\min}}^{b_{\max}} \tilde{h}_n^*(b)\,\tilde{x}_n(b), \qquad \Lambda_n = \frac{w^2}{h_{0,\text{inj}}^2} \sum_{b=b_{\min}}^{b_{\max}} |\tilde{h}_n(b)|^2$$

To measure the local, potentially non-stationary detector noise floor without signal contamination, the template window is shifted across $2K$ disjoint adjacent off-source frequency bands ($k \in \{-K, \dots, -1, +1, \dots, +K\}$, default $K = 5 \implies M = 2K = 10$ sidebands):

$$P_{k,n} = w^2 \sum_{b=b_{\min}}^{b_{\max}} \tilde{h}_n^*(b)\,\tilde{x}_n(b + k L_n)$$

(Sidebands whose shifted bounds exit `[0, B - 1]` are excluded; at least $\max(2, \text{ddof}+1)$ valid sidebands are required.)

Letting $D_n = \Lambda_n h_{0,\text{inj}}$, the per-epoch in-phase (cosine) and quadrature (sine) strain estimators and empirical standard deviations are:

$$\hat{h}_{0,\cos,n} = \frac{\operatorname{Re}(P_{0,n})}{D_n}, \qquad \sigma_{\cos,n} = \frac{\operatorname{std}_{\text{ddof}}\!\left[\{\operatorname{Re}(P_{k,n})\}_{k \neq 0}\right]}{D_n}$$

$$\hat{h}_{0,\sin,n} = \frac{\operatorname{Im}(P_{0,n})}{D_n}, \qquad \sigma_{\sin,n} = \frac{\operatorname{std}_{\text{ddof}}\!\left[\{\operatorname{Im}(P_{k,n})\}_{k \neq 0}\right]}{D_n}$$

### Sideband Degrees-of-Freedom Convention (`sideband_ddof`)
- **Default (`sideband_ddof = 1`):** Unbiased sample variance estimator ($\nu = M - 1$ degrees of freedom).
- **Legacy parity (`sideband_ddof = 0`):** Population standard deviation matching NumPy's default `np.std(...)` used in the original O4 analysis script. For $M = 10$ valid sidebands, $\sigma_{\text{ddof}=0} = \sqrt{9/10}\,\sigma_{\text{ddof}=1}$.

---

## 5. $O(N)$ Cumulative Inverse-Variance Accumulation

Across $N$ valid epochs, cumulative inverse-variance weighted linear combinations of each quadrature component are computed in $O(N)$ vectorized time using `numpy.cumsum` (replacing the $O(N^2)$ nested prefix loop of the prototype code):

$$\hat{h}_{0,\cos}^{\text{cum}}[n] = \frac{\sum_{m=1}^{n} \hat{h}_{0,\cos,m}\,\sigma_{\cos,m}^{-2}}{\sum_{m=1}^{n} \sigma_{\cos,m}^{-2}}, \qquad \sigma_{\cos}^{\text{cum}}[n] = \left(\sum_{m=1}^{n} \sigma_{\cos,m}^{-2}\right)^{-1/2}$$

and identically for $\hat{h}_{0,\sin}^{\text{cum}}[n]$ and $\sigma_{\sin}^{\text{cum}}[n]$. To keep squared weight ratios well-scaled across wide heteroscedastic dynamic ranges (for example, $1/\sigma_m^2 \sim 10^{50}$ at $10^{-25}$ strain scales, or extreme synthetic/corrupt variance spreads exceeding $10^{150}$), weights are rescaled internally by the median epoch scale $s_{\text{med}} = \operatorname{median}_m(\sigma_m)$: $\tilde{w}_m = (s_{\text{med}} / \sigma_m)^2$, with an exact running-minimum rescaling fallback (`_cumulative_ivw`) if extreme spread would otherwise overflow or underflow `cumsum`. Note that inverse-variance weighting is minimum-variance linear unbiased (Gauss–Markov optimal) only when true epoch variances $\sigma_m^2$ are known; substituting empirical finite-DOF sideband variances $s_m^2$ preserves unbiasedness under symmetric noise but introduces finite-sample dispersion inflation as quantified below.

### Finite-Sideband Inverse-$\chi^2$ Pull Statistics (Finite-$N$ vs. Large-$N$ Asymptotic Behavior)

Consider the idealized Gaussian noise baseline satisfying three assumptions: (i) locally white, circularly symmetric stationary Gaussian noise across the signal window and all $M = 2K$ disjoint off-source control bands (no narrow spectral lines or adjacent-band leakage), (ii) mutual statistical independence among the $2K$ sideband projections and the on-source projection $P_{0,m}$, so that $\nu s_m^2 / \sigma_m^2 \sim \chi^2_\nu$ with $\nu = M - 1 = 2K - 1$ for `ddof = 1` independently of $\hat{h}_{0,\cos,m}$, and (iii) statistical independence across SFT epochs $m = 1, \dots, N$.

Under these assumptions, writing random weights $w_m = 1 / s_m^2$, the standardized cumulative pull $z = (\hat{h}_{0,\cos}^{\text{cum}} - h_{0,\text{true}}) / \sigma_{\cos}^{\text{cum}}$ conditioned on $\{w_m\}$ satisfies:

$$z \mid \{w_m\} \sim \mathcal{N}\!\left(0,\; V_N\right), \qquad V_N = \frac{\sum_{m=1}^{N} w_m^2 \sigma_m^2}{\sum_{m=1}^{N} w_m}$$

Because $z$ is a zero-mean scale mixture of Gaussians, it remains **unbiased** ($\mathbb{E}[z] = 0$), while its dispersion depends on both the sideband degrees of freedom $\nu$ and the number of accumulated epochs $N$:

- **Single-epoch exact finite-sample limit ($N = 1$, $\nu > 2$):** $V_1 = w_1 \sigma_1^2 = \nu / U_1$ with $U_1 \sim \chi^2_\nu$, so $z$ follows an exact **Student-$t_\nu$** distribution with variance $\operatorname{Var}(z) = \nu / (\nu - 2)$ (e.g., $\operatorname{std}(z) = \sqrt{9/7} \approx 1.134$ and $2\sigma$ coverage $92.3\%$ for $K = 5, \nu = 9$).
- **Large-epoch asymptotic limit ($N \to \infty$ at fixed $\nu > 4$):** For homoscedastic noise (or bounded heteroscedastic weights whose mean inverse variance stabilizes), the Law of Large Numbers yields:
  $$V_N \xrightarrow{p} \frac{\nu^2\,\mathbb{E}[U^{-2}]}{\nu\,\mathbb{E}[U^{-1}]} = \frac{\nu}{\nu - 4}, \qquad z \xrightarrow{d} \mathcal{N}\!\left(0,\; \frac{\nu}{\nu - 4}\right) \quad (\nu > 4)$$
  giving the large-$N$ asymptotic pull dispersion $\operatorname{std}_{\infty}(z) = \sqrt{\nu / (\nu - 4)}$ and asymptotic Gaussian $2\sigma$ coverage $\operatorname{erf}\!\left(\sqrt{2(\nu - 4)/\nu}\right)$:
  - At the O4 default $K = 5$ ($M = 10, \nu = 9$): large-$N$ asymptotic $\operatorname{std}_{\infty}(z) = \sqrt{9/5} \approx 1.342$ ($2\sigma$ coverage $\approx 86.4\%$); for finite $N = 24$, $\sqrt{\mathbb{E}[V_{24}]} \approx 1.320$ ($2\sigma$ coverage $\approx 87.1\%$).
  - At $K = 25$ ($M = 50, \nu = 49$): large-$N$ asymptotic $\operatorname{std}_{\infty}(z) = \sqrt{49/45} \approx 1.0435$ ($2\sigma$ coverage $\approx 94.5\%$), closely matched at finite $N = 32$ ($\sqrt{\mathbb{E}[V_{32}]} \approx 1.043$, $2\sigma \approx 94.5\%$).
- **Finite-$N$ interpolation & real-data caveat:** For finite $N > 1$, $\mathbb{E}[V_N]$ increases monotonically from $\nu/(\nu - 2)$ toward $\nu/(\nu - 4)$ as $N$ grows, and $z$ retains slightly heavier tails than a pure Gaussian. In real LIGO strain data, non-stationary noise, narrow spectral lines contaminating sidebands, or window leakage can further violate the idealized i.i.d. Gaussian baseline.

Both regimes are verified empirically in `tests/test_monte_carlo_validation.py` and [validation.md](validation.md).

---

## 6. Amplitude, Phase, Timing Offset, and Uncertainty Propagation

Under circularly symmetric stationary Gaussian noise, $\operatorname{Re}(P_{k,n})$ and $\operatorname{Im}(P_{k,n})$ are uncorrelated ($\operatorname{Cov}(\hat{h}_{0,\cos}, \hat{h}_{0,\sin}) = 0$). Writing $x = \hat{h}_{0,\cos}^{\text{cum}}$, $y = \hat{h}_{0,\sin}^{\text{cum}}$, $\sigma_x = \sigma_{\cos}^{\text{cum}}$, $\sigma_y = \sigma_{\sin}^{\text{cum}}$, and $r = \sqrt{x^2 + y^2}$:

$$\hat{h}_0 = \sqrt{x^2 + y^2}, \qquad \sigma_{\hat{h}_0} = \frac{\sqrt{x^2 \sigma_x^2 + y^2 \sigma_y^2}}{r}$$

$$\Delta\phi = \operatorname{atan2}(y, x) \in (-\pi, \pi], \qquad \sigma_{\Delta\phi} = \frac{\sqrt{x^2 \sigma_y^2 + y^2 \sigma_x^2}}{r^2}$$

Note that $\sigma_{\Delta\phi}$ is algebraically identical to the prototype expression $\frac{|y/x|}{1 + (y/x)^2}\sqrt{(\sigma_y/y)^2 + (\sigma_x/x)^2}$ for $r > 0$, while avoiding removable `0/0` divisions along the coordinate axes $x = 0$ or $y = 0$ via unit-vector normalization $(u_x, u_y) = (x/r, y/r)$. At the genuine polar-coordinate singularity $r = 0$, phase is physically undefined: `TemplatedMatchedFilter` explicitly sets $\Delta\phi = \mathrm{NaN}$, $\sigma_{\Delta\phi} = \mathrm{NaN}$, `phase_defined = False`, and assigns the strictly positive quadrature RMS uncertainty $\sigma_{\hat{h}_0} = \sqrt{\tfrac{1}{2}(\sigma_x^2 + \sigma_y^2)}$ (so $\mathrm{SNR} = 0$ and undefined-phase pulsars are excluded from ensemble timing averages rather than assigned fabricated zero errors).

### Phase & Timing-Offset Sign Convention
If the detector signal carries a constant phase offset $+\Delta\phi$ relative to the noiseless template ($\tilde{x}_n = \tilde{h}_n e^{+i\Delta\phi} + \tilde{n}_n$), then:

$$P_{0,n} = w^2 \sum \tilde{h}_n^* \tilde{x}_n = \Lambda_n h_{0,\text{inj}}^2 e^{+i\Delta\phi} + \text{noise}$$

so $\hat{h}_{0,\cos} \approx h_0 \cos\Delta\phi$, $\hat{h}_{0,\sin} \approx h_0 \sin\Delta\phi$, and $\operatorname{atan2}(\hat{h}_{0,\sin}, \hat{h}_{0,\cos}) = \Delta\phi$. Converting to an equivalent interferometer timing offset at carrier frequency $f_0$:

$$\Delta t = \frac{\Delta\phi}{2\pi f_0}, \qquad \sigma_{\Delta t} = \frac{\sigma_{\Delta\phi}}{2\pi f_0}$$

A positive $\Delta t > 0$ corresponds to a positive phase lead $\Delta\phi = +2\pi f_0 \Delta t$.

### Signal-to-Noise Ratio & Low-SNR Ricean Regime
The recovered and expected matched-filter SNRs are defined as:

$$\mathrm{SNR}_{\text{rec}} = \frac{\hat{h}_0}{\sigma_{\hat{h}_0}}, \qquad \mathrm{SNR}_{\text{exp}} = \frac{h_{0,\text{inj}}}{\sigma_{\hat{h}_0}}$$

At low SNR ($\mathrm{SNR} \lesssim 3$), $\hat{h}_0 = \sqrt{x^2 + y^2}$ follows a Rice distribution with positive amplitude bias ($\mathbb{E}[\hat{h}_0] = \sqrt{\pi/2}\,\sigma \approx 1.253\,\sigma$ when $h_0 = 0$), and linearized uncertainty propagation for $\sigma_{\hat{h}_0}$ and $\sigma_{\Delta\phi}$ loses accuracy. `PulsarRecoverySeries.low_snr_regime` flags any pulsar with $\mathrm{SNR} < 3.0$.

---

## 7. Ensemble Calibration Metrics & Reduced Chi-Squared

Across an ensemble of $N_p$ pulsars with fractional residuals $\delta_i = (\hat{h}_{0,i} - h_{0,\text{inj},i}) / h_{0,\text{inj},i}$ and uncertainties $\sigma_{\delta,i} = \sigma_{\hat{h}_0,i} / h_{0,\text{inj},i}$:

$$\langle \delta h_0 / h_0 \rangle = \frac{\sum_{i=1}^{N_p} \delta_i \sigma_{\delta,i}^{-2}}{\sum_{i=1}^{N_p} \sigma_{\delta,i}^{-2}}, \qquad \sigma_{\langle \delta h_0 / h_0 \rangle} = \left(\sum_{i=1}^{N_p} \sigma_{\delta,i}^{-2}\right)^{-1/2}$$

and identically for $\langle \Delta t \rangle$ and $\sigma_{\langle \Delta t \rangle}$. Two reduced chi-squared diagnostics are reported:
- **Against zero-bias null hypothesis ($\nu = N_p$):**
  $$\chi^2_\nu(h_0) = \frac{1}{N_p}\sum_{i=1}^{N_p}\left(\frac{\delta_i}{\sigma_{\delta,i}}\right)^2, \qquad \chi^2_\nu(\Delta\phi) = \frac{1}{N_p}\sum_{i=1}^{N_p}\left(\frac{\Delta\phi_i}{\sigma_{\Delta\phi,i}}\right)^2$$
- **Internal inter-pulsar consistency about the fitted weighted mean ($\nu = N_p - 1$, for $N_p > 1$):**
  $$\chi^2_{\nu,\text{mean}}(h_0) = \frac{1}{N_p - 1}\sum_{i=1}^{N_p}\left(\frac{\delta_i - \langle \delta h_0/h_0 \rangle}{\sigma_{\delta,i}}\right)^2$$

---

## 8. Standalone Simulator Waveform & Gating Physics

### Antenna Patterns & Barycentric Delay
- Sidereal beam patterns $F_+(t), F_\times(t)$ follow Jaranowski, Krolak & Schutz (1998), *Phys. Rev. D* **58**, 063001, using public WGS84 vertex coordinates and X-arm azimuths for `H1` and `L1`.
- Solar-system Rømer delay uses a circular heliocentric Earth orbit ($v_\oplus/c = 9.936 \times 10^{-5}$, J2000 obliquity $23.439^\circ$).
- For binary pulsars, Kepler's equation $M(t) = E(t) - e\sin E(t)$ is solved numerically via Newton-Raphson iteration (`solve_kepler_equation`, residual $< 10^{-13}\,\text{rad}$) for arbitrary $0 \le e < 1$, yielding the exact Keplerian binary Rømer delay:
  $$\Delta t_{\text{bin}}(t) = -a\sin i \left[(\cos E - e)\sin\omega + \sqrt{1 - e^2}\sin E \cos\omega\right]$$

### Time-Domain Transient Glitches & Inverse-Tukey Gating
In `simulate_paired_observation_datasets`, complex baseband noise is generated with exact SFT variance $\frac{1}{4} T_{\text{SFT}} S_h(f)$ and transformed into the time domain. On glitched epochs, localized Gaussian-envelope broadband transient bursts are injected into $z_{\text{ungated}}(t) = z_{\text{sig}}(t) + z_{\text{noise}}(t) + z_{\text{glitch}}(t)$. The paired gated stream applies an actual smooth inverse-Tukey window $w_{\text{gate}}(t) \in [0, 1]$ (zeroing the glitch core with half-cosine tapers of width $t_{\text{taper}}$):

$$z_{\text{gated}}(t) = w_{\text{gate}}(t)\,z_{\text{ungated}}(t)$$

On clean epochs, $w_{\text{gate}}(t) \equiv 1$ identically, ensuring zero artificial bias between Ungated and Gated modes.

---

## 9. Computational Complexity

Let $N$ be the number of SFT epochs, $B_{\text{band}}$ the narrowband bin count ($\sim 3601$), $B_{\text{supp}}$ the 99%-power support width (typically $1\text{--}15$ bins), $K$ the sideband half-count (default $5$), and $M$ the number of coalesced active segments:

| Stage | Complexity | Prototype Cost |
| :--- | :--- | :--- |
| Segment coalescing | $O(M \log M)$ | $O(M)$ unsorted list |
| Segment containment ($N$ epochs) | $O(N \log M)$ | $O(N \cdot M)$ nested loop |
| Per-epoch spectral matched filtering | $O(N \cdot (B_{\text{band}} + B_{\text{supp}} \cdot K))$ | $O(N \cdot (B_{\text{band}} + B_{\text{supp}} \cdot K))$ |
| Cumulative IVW combination | $O(N)$ | $O(N^2)$ prefix re-summation |
