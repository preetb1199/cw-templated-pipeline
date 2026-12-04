"""
Coherent Frequency-Domain Templated Matched-Filter Engine for Continuous-Wave Signals.

Mathematical Overview
---------------------
For each Short Fourier Transform (SFT) epoch $n$ of duration $T_\\text{SFT}$, let
$\\tilde{x}_n(b) \\in \\mathbb{C}$ denote the narrowband detector Fourier spectrum and
$\\tilde{h}_n(b) \\in \\mathbb{C}$ denote the phase-coherent noiseless signal template
generated at nominal strain amplitude $h_{0,\\text{inj}}$.

1. **Adaptive Spectral Support**: Find the minimal contiguous bin window
   $[b_{\\min}, b_{\\max}]$ around $\\arg\\max_b |\\tilde{h}_n(b)|^2$ capturing at least
   a fraction $\\eta$ (default $99\\%$) of the template's total narrowband power.

2. **Zero-Lag Matched Filter & Normalization**:
   With window normalization $w = 2 / T_\\text{SFT}$, compute:
   $$P_{0,n} = w^2 \\sum_{b=b_{\\min}}^{b_{\\max}} \\tilde{h}_n^*(b)\\,\\tilde{x}_n(b), \\qquad
     \\Lambda_n = \\frac{w^2}{h_{0,\\text{inj}}^2} \\sum_{b=b_{\\min}}^{b_{\\max}} |\\tilde{h}_n(b)|^2$$

3. **Off-Source Sliding-Sideband PSD Estimation**:
   Evaluate cross-correlations $P_{k,n}$ across $2K$ disjoint adjacent frequency shifts
   $b \\mapsto b + k(b_{\\max} - b_{\\min} + 1)$ for $k \\in \\{-K,\\dots,-1, +1,\\dots,+K\\}$
   to empirically estimate local non-stationary detector noise standard deviations
   $\\sigma_{\\cos,n}, \\sigma_{\\sin,n}$ directly from neighboring frequency bins.

4. **O(N) Inverse-Variance Coherent Quadrature Accumulation**:
   Accumulate in-phase ($\\hat{h}_{0,\\cos}$) and quadrature ($\\hat{h}_{0,\\sin}$) strain
   components across all $N$ epochs via vectorized inverse-variance weighting to
   reconstruct cumulative amplitude $\\hat{h}_0(t)$, phase residual $\\Delta\\phi(t)$,
   timing offset $\\Delta t(t)$, and signal-to-noise ratio $\\text{SNR}(t)$.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from cw_templated.config import SFTConfig
from cw_templated.models import (
    Detector,
    GatingMode,
    PulsarInjection,
    PulsarRecoverySeries,
    SFTBandSlice,
)


def find_spectral_support(
    signal_power: NDArray[np.float64], threshold: float = 0.99
) -> tuple[int, int]:
    """
    Identify the contiguous bin interval [min_bin, max_bin] around the spectral peak
    capturing at least `threshold` fraction of total template power in O(B) time.
    """
    if signal_power.ndim != 1 or signal_power.size == 0:
        raise ValueError("signal_power must be a non-empty 1D array.")
    total_power = float(np.sum(signal_power))
    if total_power <= 0.0:
        raise ValueError("Template signal_power must have strictly positive total power.")

    n_bins = int(signal_power.size)
    peak_bin = int(np.argmax(signal_power))
    min_bin = peak_bin
    max_bin = peak_bin
    captured_power = float(signal_power[peak_bin])

    while (captured_power / total_power) < threshold:
        can_go_left = min_bin > 0
        can_go_right = max_bin < (n_bins - 1)
        if not can_go_left and not can_go_right:
            break
        if can_go_left and can_go_right:
            # Expand toward whichever adjacent bin contributes greater spectral power
            # (ties expand left, matching standard bisect/cumulative convention)
            if signal_power[min_bin - 1] >= signal_power[max_bin + 1]:
                min_bin -= 1
                captured_power += float(signal_power[min_bin])
            else:
                max_bin += 1
                captured_power += float(signal_power[max_bin])
        elif can_go_left:
            min_bin -= 1
            captured_power += float(signal_power[min_bin])
        else:
            max_bin += 1
            captured_power += float(signal_power[max_bin])

    return min_bin, max_bin


def _extract_complex_spectrum(entry: SFTBandSlice | NDArray[np.float64]) -> NDArray[np.complex128]:
    """Accept either SFTBandSlice objects or raw (N, 4) [bin, freq, Re, Im] arrays."""
    if isinstance(entry, SFTBandSlice):
        return entry.fourier_data
    arr = np.asarray(entry, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected SFTBandSlice or (N, 4) array, got shape {arr.shape}")
    return (arr[:, 2] + 1j * arr[:, 3]).astype(np.complex128)


class TemplatedMatchedFilter:
    """Vectorized coherent frequency-domain matched-filter estimator."""

    def __init__(self, sft_config: SFTConfig | None = None) -> None:
        self.config = sft_config or SFTConfig()

    def analyze(
        self,
        real_sfts: Mapping[int, SFTBandSlice | NDArray[np.float64]],
        template_sfts: Mapping[int, SFTBandSlice | NDArray[np.float64]],
        pulsar: PulsarInjection,
        *,
        detector: Detector = Detector.H1,
        gating_mode: GatingMode = GatingMode.UNGATED,
    ) -> PulsarRecoverySeries:
        """
        Execute coherent templated matched filtering across all common GPS epochs.

        Complexity: O(N * B_support * K) for spectral cross-correlation + O(N) vectorized
        inverse-variance cumulative estimation (replacing legacy O(N^2) prefix re-summation).
        """
        common_epochs = sorted(set(real_sfts.keys()) & set(template_sfts.keys()))
        if not common_epochs:
            raise ValueError(
                f"No overlapping GPS epochs between real ({len(real_sfts)}) "
                f"and template ({len(template_sfts)}) SFT dictionaries."
            )

        n_epochs = len(common_epochs)
        win_fac_sq = (2.0 / float(self.config.tsft_seconds)) ** 2
        h0_injected = pulsar.h0
        h0_inj_sq = h0_injected * h0_injected
        k_sidebands = self.config.off_source_sidebands
        threshold = self.config.power_capture_threshold

        h0_cos_epoch = np.empty(n_epochs, dtype=np.float64)
        sigma_cos_epoch = np.empty(n_epochs, dtype=np.float64)
        h0_sin_epoch = np.empty(n_epochs, dtype=np.float64)
        sigma_sin_epoch = np.empty(n_epochs, dtype=np.float64)

        sideband_offsets = np.array(
            [k for k in range(-k_sidebands, k_sidebands + 1) if k != 0], dtype=np.int64
        )

        for idx, gps in enumerate(common_epochs):
            real_spec = _extract_complex_spectrum(real_sfts[gps])
            tmpl_spec = _extract_complex_spectrum(template_sfts[gps])
            if real_spec.shape != tmpl_spec.shape:
                raise ValueError(
                    f"Epoch {gps}: real spectrum length {real_spec.size} != "
                    f"template spectrum length {tmpl_spec.size}"
                )

            signal_power = np.real(tmpl_spec) ** 2 + np.imag(tmpl_spec) ** 2
            min_idx, max_idx = find_spectral_support(signal_power, threshold=threshold)
            support_len = max_idx - min_idx + 1

            tmpl_win = tmpl_spec[min_idx : max_idx + 1]
            tmpl_conj = np.conj(tmpl_win)
            pure_sum = float(np.sum(signal_power[min_idx : max_idx + 1])) * win_fac_sq
            lambda_norm = pure_sum / h0_inj_sq

            # Zero-lag inner product: sum(conj(T) * R) * win_fac^2
            p0 = complex(np.dot(tmpl_conj, real_spec[min_idx : max_idx + 1])) * win_fac_sq

            # Vectorized off-source sideband cross-correlations
            starts = min_idx + sideband_offsets * support_len
            ends = max_idx + sideband_offsets * support_len
            in_bounds = (starts >= 0) & (ends < real_spec.size)
            valid_starts = starts[in_bounds]
            if valid_starts.size < 2:
                raise ValueError(
                    f"Epoch {gps}: narrowband slice ({real_spec.size} bins) is too narrow "
                    f"for off-source background estimation with support width {support_len}."
                )

            # Build (N_valid_sidebands, support_len) view via advanced indexing
            idx_grid = valid_starts[:, None] + np.arange(support_len, dtype=np.int64)[None, :]
            noise_products = (real_spec[idx_grid] @ tmpl_conj) * win_fac_sq

            denom = lambda_norm * h0_injected
            h0_cos_epoch[idx] = np.real(p0) / denom
            h0_sin_epoch[idx] = np.imag(p0) / denom

            # Unbiased sample standard deviation (ddof=1) across disjoint off-source sidebands
            std_real = max(float(np.std(np.real(noise_products), ddof=1)), 1e-60)
            std_imag = max(float(np.std(np.imag(noise_products), ddof=1)), 1e-60)
            sigma_cos_epoch[idx] = std_real / denom
            sigma_sin_epoch[idx] = std_imag / denom

        # O(N) vectorized cumulative inverse-variance weighted quadrature estimators
        inv_var_cos = 1.0 / np.square(sigma_cos_epoch)
        cum_weight_cos = np.cumsum(inv_var_cos)
        h0_cos_cum = np.cumsum(h0_cos_epoch * inv_var_cos) / cum_weight_cos
        sigma_h0_cos_cum = np.sqrt(1.0 / cum_weight_cos)

        inv_var_sin = 1.0 / np.square(sigma_sin_epoch)
        cum_weight_sin = np.cumsum(inv_var_sin)
        h0_sin_cum = np.cumsum(h0_sin_epoch * inv_var_sin) / cum_weight_sin
        sigma_h0_sin_cum = np.sqrt(1.0 / cum_weight_sin)

        # Per-epoch and cumulative amplitude & phase with singularity-free error propagation
        h0_epoch = np.hypot(h0_cos_epoch, h0_sin_epoch)
        h0_epoch_safe = np.maximum(h0_epoch, 1e-60)
        sigma_h0_epoch = (
            np.hypot(h0_cos_epoch * sigma_cos_epoch, h0_sin_epoch * sigma_sin_epoch)
            / h0_epoch_safe
        )

        h0_cum = np.hypot(h0_cos_cum, h0_sin_cum)
        h0_cum_safe = np.maximum(h0_cum, 1e-60)
        sigma_h0_cum = (
            np.hypot(h0_cos_cum * sigma_h0_cos_cum, h0_sin_cum * sigma_h0_sin_cum)
            / h0_cum_safe
        )

        phase_rad_cum = np.arctan2(h0_sin_cum, h0_cos_cum)
        sigma_phase_rad_cum = (
            np.hypot(h0_cos_cum * sigma_h0_sin_cum, h0_sin_cum * sigma_h0_cos_cum)
            / np.square(h0_cum_safe)
        )

        snr_cum = h0_cum / sigma_h0_cum
        expected_snr_cum = h0_injected / sigma_h0_cum

        return PulsarRecoverySeries(
            pulsar=pulsar,
            detector=detector,
            gating_mode=gating_mode,
            gps_epochs=np.asarray(common_epochs, dtype=np.int64),
            h0_cos_epoch=h0_cos_epoch,
            sigma_h0_cos_epoch=sigma_cos_epoch,
            h0_sin_epoch=h0_sin_epoch,
            sigma_h0_sin_epoch=sigma_sin_epoch,
            h0_cos_cum=h0_cos_cum,
            sigma_h0_cos_cum=sigma_h0_cos_cum,
            h0_sin_cum=h0_sin_cum,
            sigma_h0_sin_cum=sigma_h0_sin_cum,
            h0_epoch=h0_epoch,
            sigma_h0_epoch=sigma_h0_epoch,
            h0_cum=h0_cum,
            sigma_h0_cum=sigma_h0_cum,
            phase_rad_cum=phase_rad_cum,
            sigma_phase_rad_cum=sigma_phase_rad_cum,
            snr_cum=snr_cum,
            expected_snr_cum=expected_snr_cum,
        )
