"""
Coherent Frequency-Domain Templated Matched-Filter Engine for Continuous-Wave Signals.

Mathematical Overview
---------------------
For each Short Fourier Transform (SFT) epoch `n` of duration `T_SFT`, let
`x_n(b)` denote the complex narrowband detector spectrum and `h_n(b)` denote the
phase-coherent noiseless signal template generated at reference strain `h0_inj`.

1. **Adaptive Spectral Support**: Find the minimal contiguous bin window
   `[b_min, b_max]` around `argmax_b |h_n(b)|^2` capturing at least a fraction
   `eta` (default 99%) of the template's narrowband spectral power.

2. **Zero-Lag Matched Filter & Normalization**:
   With Fourier window normalization `w = 2 / T_SFT`:
     `P_{0,n} = w^2 * sum_{b=b_min..b_max} conj(h_n(b)) * x_n(b)`
     `Lambda_n = (w^2 / h0_inj^2) * sum_{b=b_min..b_max} |h_n(b)|^2`

3. **Off-Source Sliding-Sideband PSD Estimation**:
   Evaluate cross-correlations `P_{k,n}` across `2K` disjoint adjacent frequency shifts
   `b -> b + k * (b_max - b_min + 1)` for `k in {-K..-1, +1..+K}` to empirically
   estimate local non-stationary detector noise `sigma_{cos,n}`, `sigma_{sin,n}`.

4. **O(N) Inverse-Variance Coherent Quadrature Accumulation**:
   Accumulate in-phase (`h0_cos`) and quadrature (`h0_sin`) strain components across
   all `N` epochs via vectorized inverse-variance weighting (`numpy.cumsum`) to
   reconstruct cumulative strain `h0(t)`, phase residual `dphi(t)`, timing offset
   `dt(t)`, and coherent `SNR(t)`.
"""

from __future__ import annotations

from collections.abc import Mapping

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
    Identify the contiguous bin interval `[min_bin, max_bin]` around the spectral peak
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

    # Greedily expand one bin left or right using O(1) incremental power updates
    # while guarding array bounds so edge-adjacent peaks never wrap negative indices.
    while (captured_power / total_power) < threshold:
        can_go_left = min_bin > 0
        can_go_right = max_bin < (n_bins - 1)
        if not can_go_left and not can_go_right:
            break
        if can_go_left and can_go_right:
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
    """Normalize either `SFTBandSlice` instances or raw `(N, 4)` matrices into complex spectra."""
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
        Execute coherent templated matched filtering across all overlapping GPS epochs.

        Time complexity is `O(N * B_support * K)` for per-epoch spectral inner products
        followed by `O(N)` vectorized cumulative inverse-variance combination (replacing
        `O(N^2)` repeated prefix re-summation).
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

        # Precompute non-zero sideband multipliers [-K, ..., -1, +1, ..., +K]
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

            # 1. Locate contiguous 99%-power frequency support of the template SFT
            signal_power = np.real(tmpl_spec) ** 2 + np.imag(tmpl_spec) ** 2
            min_idx, max_idx = find_spectral_support(signal_power, threshold=threshold)
            support_len = max_idx - min_idx + 1

            # 2. Compute template normalization Lambda_n and zero-lag inner product P_0
            tmpl_win = tmpl_spec[min_idx : max_idx + 1]
            tmpl_conj = np.conj(tmpl_win)
            pure_sum = float(np.sum(signal_power[min_idx : max_idx + 1])) * win_fac_sq
            lambda_norm = pure_sum / h0_inj_sq
            p0 = complex(np.dot(tmpl_conj, real_spec[min_idx : max_idx + 1])) * win_fac_sq

            # 3. Evaluate 2K off-source frequency-shifted sidebands via matrix-vector product
            starts = min_idx + sideband_offsets * support_len
            ends = max_idx + sideband_offsets * support_len
            in_bounds = (starts >= 0) & (ends < real_spec.size)
            valid_starts = starts[in_bounds]
            if valid_starts.size < 2:
                raise ValueError(
                    f"Epoch {gps}: narrowband slice ({real_spec.size} bins) is too narrow "
                    f"for off-source background estimation with support width {support_len}."
                )

            idx_grid = valid_starts[:, None] + np.arange(support_len, dtype=np.int64)[None, :]
            noise_products = (real_spec[idx_grid] @ tmpl_conj) * win_fac_sq

            # 4. Project complex inner product onto in-phase (cos) & quadrature (sin) estimators
            denom = lambda_norm * h0_injected
            h0_cos_epoch[idx] = np.real(p0) / denom
            h0_sin_epoch[idx] = np.imag(p0) / denom

            # Unbiased sample standard deviation (ddof=1) across disjoint off-source sidebands
            # with a 1e-60 floor to keep inverse-variance weights finite in noiseless tests
            std_real = max(float(np.std(np.real(noise_products), ddof=1)), 1e-60)
            std_imag = max(float(np.std(np.imag(noise_products), ddof=1)), 1e-60)
            sigma_cos_epoch[idx] = std_real / denom
            sigma_sin_epoch[idx] = std_imag / denom

        # 5. O(N) vectorized cumulative inverse-variance weighted quadrature accumulation
        inv_var_cos = 1.0 / np.square(sigma_cos_epoch)
        cum_weight_cos = np.cumsum(inv_var_cos)
        h0_cos_cum = np.cumsum(h0_cos_epoch * inv_var_cos) / cum_weight_cos
        sigma_h0_cos_cum = np.sqrt(1.0 / cum_weight_cos)

        inv_var_sin = 1.0 / np.square(sigma_sin_epoch)
        cum_weight_sin = np.cumsum(inv_var_sin)
        h0_sin_cum = np.cumsum(h0_sin_epoch * inv_var_sin) / cum_weight_sin
        sigma_h0_sin_cum = np.sqrt(1.0 / cum_weight_sin)

        # 6. First-order error propagation for amplitude h0 = hypot(h0_cos, h0_sin) and
        #    phase dphi = atan2(h0_sin, h0_cos) in singularity-free algebraic form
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
