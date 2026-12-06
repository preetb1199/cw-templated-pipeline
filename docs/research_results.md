# Published LIGO O4a Research Results

> **Provenance Notice:** Every numerical measurement and figure on this page comes exclusively from the peer-reviewed published Version of Record — **P. Baxi, J. Leviton, E. Morag, M. Pitkin, and K. Riles**, *"Monitoring of continuous-wave hardware injections in LIGO interferometers during the O4 observing run"*, *Classical and Quantum Gravity* **43** (13), 135019 (2026), DOI: [10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb) ([arXiv:2601.09918](https://arxiv.org/abs/2601.09918)), licensed under **CC BY 4.0**. Those published O4a results were produced using the **original operational LIGO O4 cluster pipeline** on authorized LIGO SFTs and LALSuite templates. This repository (`cw_templated`) provides the refactored, standalone Python implementation of the same templated matched-filter methodology, verified locally and in CI on synthetic workloads (kept strictly separate in [Statistical Validation](validation.md)).

---

## 1. Scientific Scope & Observing Campaign

During Advanced LIGO's fourth observing run (**O4**), continuous-wave (CW) hardware injections were actuated continuously into the LIGO Hanford (**H1**) and LIGO Livingston (**L1**) interferometers via photon calibrators (auxiliary intensity-modulated lasers exerting radiation pressure on test-mass mirrors). The published O4a analysis spans **`2023-05-24` to `2024-01-16`** (~8 months of observing data) across **18 simulated CW neutron-star sources** spanning **`12.43 Hz` to `2991.09 Hz`** and nearly three decades of strain amplitude ($h_0 \in [3.20 \times 10^{-26},\, 2.65 \times 10^{-24}]$):

- **16 isolated spinning neutron stars** (Injections `0`–`15`) with constant frequency spin-down $\dot{f}$, varying sky locations, inclinations $\cos\iota$, and polarization angles $\psi$.
- **2 circular-orbit binary neutron stars** (Injections `16` at `234.567 Hz` and `17` at `890.123 Hz`) with Scorpius X-1-like orbital parameters ($T_{\text{orb}} = 83\,941.2\,\text{s}$, $a \sin i = 2.35\,\text{lt}\cdot\text{s}$, $e = 0.0$).
- **6 high-amplitude daily-monitoring sources** (Injections `1, 4, 5, 6, 10, 14`) detectable in a single UTC day of coherent integration to catch abrupt calibration or timing anomalies (e.g., following Tuesday maintenance periods), plus **12 weaker sources** for multi-month sensitivity and calibration tracking.
- **Phase coherence validated over tens of billions of cycles in O4a** (and up to $\sim 10^{11}$ signal cycles across full observing runs).

---

## 2. Principal Quantitative Findings (Published CQG Table 3)

By projecting narrowband Short Fourier Transforms ($T_{\text{SFT}} = 1800\,\text{s}$) onto exact coherent signal templates within an adaptive 99%-power spectral support and estimating local noise variance empirically from $2K = 10$ adjacent off-source control bands ($m = \pm 1, \dots, \pm 5$), the templated matched-filter method fixes the known stellar orientation parameters $(\cos\iota, \psi)$ and solves solely for the two calibration observables $(h_0, \Delta\phi)$.

### Head-to-Head Comparison Across All Three LIGO O4a Monitoring Methods

All figures below reproduce **Table 3** of Baxi et al. (*Class. Quantum Grav.* **43**, 135019, 2026) — weighted mean fractional strain-amplitude errors $\langle \delta h_0 / h_0 \rangle$ and equivalent interferometer timing offsets $\langle \Delta t \rangle$ averaged over all monitored O4a injections:

| Monitoring Method | Free Parameters | H1 Fractional $h_0$ Error | L1 Fractional $h_0$ Error | H1 Timing Offset ($\mu\text{s}$) | L1 Timing Offset ($\mu\text{s}$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Templated Matched Filter** *(this package)* | $2$ ($h_0, \Delta\phi$) | **`−0.017 ± 0.005`** | **`−0.023 ± 0.005`** *(Fig. 6: `−0.0227 ± 0.0045`)* | **`−3.1 ± 0.8`** | **`−5.8 ± 0.7`** |
| **$\mathcal{F}$-statistic** *(isolated injections, `lalpulsar_ComputeFstatistic_v2`)* | $4$ ($h_0, \cos\iota, \phi_0, \psi$) | `+0.008 ± 0.009` | `−0.036 ± 0.009` | `−4.1 ± 1.8` | `−12.2 ± 1.6` |
| **Bayesian (`CWInPy`)** *(heterodyned nested sampling)* | $4$ ($h_0, \cos\iota, \Phi_0, \psi$) | `−0.030 ± 0.009` | `−0.036 ± 0.009` | `−4.6 ± 1.2` | `−8.4 ± 1.1` |

> *Note on manuscript versions:* The peer-reviewed *Classical and Quantum Gravity* Version of Record (revised 6 May 2026, accepted 9 June 2026, published 7 July 2026) supersedes the earlier January 2026 preprint (`arXiv:2601.09918v1`) and introduces Table 3 along with the three-method comparison plots (Figures 16–19). All numbers reported in this repository match the authoritative CQG Version of Record.

### Key Scientific & Metrological Conclusions

1. **Broadband Amplitude Calibration Verified Within Pre-Run Budget:**
   The ensemble fractional amplitude deviations of **`−1.7% ± 0.5%` (H1)** and **`−2.3% ± 0.5%` (L1)** lie comfortably within the *a priori* O4a photon-calibrator actuation uncertainty (**better than `~5%`**), validating absolute strain calibration across nearly three decades of frequency (`12–2991 Hz`) and strain amplitude.
2. **Microsecond Interferometer Timing Verification:**
   Converting recovered phase residuals $\Delta\phi$ into equivalent timing offsets $\Delta t = \Delta\phi / (2\pi f)$ yields ensemble timing offsets of **`−3.1 ± 0.8 µs` (H1)** and **`−5.8 ± 0.7 µs` (L1)**. Both lie well inside the *a priori* actuation timing uncertainty (**better than `15 µs`**) and roughly an order of magnitude below a single LIGO controls/data-acquisition (DAQ) clock cycle (**`~61 µs`**).
3. **1.5×–2.3× Tighter Calibration Precision Than 4-Parameter Methods:**
   - **Strain amplitude uncertainty:** **`±0.005`** vs. **`±0.009`** for both the $\mathcal{F}$-statistic and Bayesian methods (**~1.8× tighter**, a 44% reduction in uncertainty).
   - **Timing-offset uncertainty:** **`±0.8 µs` (H1) / `±0.7 µs` (L1)** vs. **`±1.8 µs` / `±1.6 µs`** for the $\mathcal{F}$-statistic (**~2.3× tighter**) and **`±1.2 µs` / `±1.1 µs`** for Bayesian inference (**~1.5× tighter**).
   - **Physical origin:** For nearly circularly polarized injections ($|\cos\iota| \approx 1$, e.g., Injections `0, 2, 7, 10, 16, 17`), four-parameter estimators exhibit strong $(h_0, |\cos\iota|)$ anti-correlation and $(\phi_0, \psi)$ near-degeneracy. The templated matched filter eliminates these degeneracies by incorporating the known injection polarizations directly in the coherent template, while also seamlessly covering the two binary injections (`16` and `17`).

---

## 3. Highlighted Published LIGO O4a Figures

All figures below are reproduced verbatim from **Baxi et al., *Class. Quantum Grav.* 43 (2026) 135019** ([DOI: 10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb)) under **CC BY 4.0**. See the complete 11-figure annotated showcase in the [Scientific Figure Gallery](figure_gallery.md).

### Ensemble Amplitude Calibration — All 18 O4a Injections (Published Fig. 6)

![Published LIGO O4a Fractional Amplitude Deviation in H1 and L1](assets/published_results/o4a_h1_l1_fractional_amplitude_residual.png)

*Category: **Published LIGO O4 Research Result** — Fig. 6 of Baxi et al. (2026), CC BY 4.0. Fractional amplitude residuals $(\hat{h}_0 - h_{0,\text{inj}})/h_{0,\text{inj}}$ across all 18 O4a injections (`12.43–2991.09 Hz`) in H1 (left, weighted mean `−0.017 ± 0.005`) and L1 (right, weighted mean `−0.0227 ± 0.0045`).*

### Ensemble Interferometer Timing Verification — All 18 O4a Injections (Published Fig. 8)

![Published LIGO O4a Equivalent Timing Offset in H1 and L1](assets/published_results/o4a_h1_l1_timing_offset_18_injections.png)

*Category: **Published LIGO O4 Research Result** — Fig. 8 of Baxi et al. (2026), CC BY 4.0. Equivalent timing offsets ($\mu\text{s}$) inferred from recovered phase offsets across all 18 O4a injections in H1 (left, weighted mean `−3.1 ± 0.8 µs`) and L1 (right, weighted mean `−5.8 ± 0.7 µs`), well within the `< 15 µs` actuation timing budget and `~61 µs` DAQ clock cycle.*

### Gated vs. Ungated Self-Gating Validation (Published Fig. 9)

![Published LIGO O4a Gated vs. Ungated Strain Recovery](assets/published_results/o4a_h1_l1_gated_vs_ungated_h0.png)

*Category: **Published LIGO O4 Research Result** — Fig. 9 of Baxi et al. (2026), CC BY 4.0. Comparison of reconstructed $h_0$ with and without self-gating of loud transient instrumental glitches across all 18 O4a injections in H1 (left) and L1 (right). Self-gating reduces low-frequency noise uncertainties (most prominently at Injection 13, `12.43 Hz`) without introducing statistically significant amplitude bias.*

### Three-Method Precision Comparison: Templated vs. $\mathcal{F}$-statistic vs. Bayesian (Published Figs. 17 & 19)

![Published LIGO O4a Three-Method Relative h0 Comparison (Magnified)](assets/published_results/o4a_three_method_h0_comparison_magnified.png)

*Category: **External Comparison Result** — Fig. 17 of Baxi et al. (2026), CC BY 4.0 (co-authored with J. Leviton, E. Morag, M. Pitkin, and K. Riles). Magnified comparison of recovered relative $h_0$ errors across H1 (top) and L1 (bottom) for Templated (green circles), $\mathcal{F}$-statistic (blue triangles), and Bayesian `CWInPy` (red inverted triangles). The templated method consistently achieves the tightest error bars, particularly on nearly circularly polarized injections (`0, 2, 7, 10`) and binary injections (`16, 17`).*

---

## 4. Strong vs. Weak Signal Convergence Behavior (Figs. 1–4)

The published paper contrasts two representative O4a injections spanning different SNR regimes (see full figures in [Scientific Figure Gallery](figure_gallery.md)):

- **Injection 6 (Strong daily-monitoring source — `~144 Hz` in O4a, $f_0 = 148.719\,\text{Hz}$ at GPS `751680013`, $\dot{f} = -6.73 \times 10^{-9}\,\text{Hz/s}$, $h_0 = 3.20 \times 10^{-25}$, $\cos\iota = -0.154$):**
  Accumulates coherent SNR `~80` (H1) and `~65` (L1) by the end of O4a. After brief early-June noise overshoots, both amplitude and phase lock within a few percent / a few degrees of the injected values by mid-to-late June 2023.
- **Injection 8 (Weak long-term source — `~189 Hz` in O4a, $f_0 = 194.308\,\text{Hz}$ at GPS `751680013`, $\dot{f} = -8.65 \times 10^{-9}\,\text{Hz/s}$, $h_0 = 8.28 \times 10^{-26}$, $\cos\iota = 0.074$):**
  Illustrates the low-SNR transient regime early in an observing run: initial amplitude error bars exceed `30%` and initial phase estimates fluctuate across `±100°–200°` before converging steadily into the `1σ` amplitude envelope by September (H1) / October (L1) 2023 and holding within `±5°` of the injected phase for the remainder of O4a (final SNR `~17–19`).

---

## 5. Summary of Published O4 Hardware-Injection Parameters (Tables 1 & 2)

For reference, the 18 publicly documented O4 hardware injections from **Tables 1 and 2** of Baxi et al. (2026) are summarized below (no restricted cluster `.cfg` files or LIGO strain data are distributed in this repository):

| Group | Injection Indices | Frequency Range (`Hz`) | Strain Range $h_0$ | Reference GPS Epoch(s) | Monitoring Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Loud Daily-Monitoring (Isolated)** | `1, 4, 5, 6, 10, 14` | `26.36 – 1991.09` | `2.79 × 10⁻²⁵ – 7.61 × 10⁻²⁵` | `751680013`, `930582085` | Detectable in 1 UTC day; catches abrupt calibration / timing shifts |
| **Long-Term Weak (Isolated)** | `0, 2, 3, 7, 8, 9, 11, 12, 13, 15` | `12.43 – 2991.09` | `3.20 × 10⁻²⁶ – 2.65 × 10⁻²⁴` | `751680013`, `930582085` | Multi-month broadband sensitivity, low-frequency (`12.43 Hz`) & high-frequency (`2991 Hz`) tests |
| **Circular Binary (Sco X-1-like)** | `16, 17` | `234.57, 890.12` | `8.39 × 10⁻²⁶ – 1.59 × 10⁻²⁵` | `1230336018` | Validates orbital Doppler demodulation ($T_{\text{orb}} = 83\,941.2\,\text{s}$, $a\sin i = 2.35\,\text{lt}\cdot\text{s}$, $e = 0$) |

---

## 6. Assumptions, Uncertainties & Caveats

1. **Correlated Cumulative Error Bars:** In time-series cumulative plots (Figs. 1–4), consecutive daily points share nearly all preceding SFTs; therefore adjacent points and error bars are strongly correlated and should not be interpreted as independent daily trials.
2. **Low-Frequency Non-Gaussian Band (`< 20 Hz`):** Injection 13 (`12.43 Hz`) lies below the traditional `20 Hz` CW search boundary in a band strongly affected by seismic and non-Gaussian instrumental artifacts; accordingly it carries larger amplitude and phase uncertainties in both ungated and gated analyses.
3. **High-Frequency Actuation & Phase Leverage:** Because $\Delta t = \Delta\phi / (2\pi f)$, high-frequency injections (`1–3 kHz`, e.g., Injections `4, 14, 15`) provide the strongest statistical leverage on sub-microsecond interferometer timing delays.
4. **O4a Scope:** All published quantitative values above correspond specifically to the **O4a** observing epoch (`2023-05-24` to `2024-01-16`) analyzed in Baxi et al. (2026) and do not extrapolate to later O4b/O4c epochs or unpublished dissertation analyses.
