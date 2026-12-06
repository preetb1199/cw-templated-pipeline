"""
Coherent Frequency-Domain Templated Matched-Filter Engine for Continuous-Wave Signals.

Mathematical Overview
---------------------
For each Short Fourier Transform (SFT) epoch `n` of duration `T_SFT`, let
`x_n(b)` denote the complex narrowband detector spectrum and `h_n(b)` denote the
phase-coherent noiseless signal template generated at reference strain `h0_inj`.

1. **Frequency-Grid Alignment & Input Validation**:
   Verify that `x_n` and `h_n` share identical array lengths, integer DFT bin
   indices, aligned frequencies (within `freq_alignment_tol_bins * df`), and
   strictly finite complex entries.

2. **Adaptive Spectral Support**:
   Find the minimal contiguous bin window `[b_min, b_max]` around
   `argmax_b |h_n(b)|^2` capturing at least a fraction `eta` (default 99%) of
   the template's narrowband spectral power in `O(B_band)` time.

3. **Zero-Lag Matched Filter & Normalization**:
   With Fourier window normalization `w = 2 / T_SFT`:
     `P_{0,n} = w^2 * sum_{b=b_min..b_max} conj(h_n(b)) * x_n(b)`
     `Lambda_n = (w^2 / h0_inj^2) * sum_{b=b_min..b_max} |h_n(b)|^2`

4. **Off-Source Sliding-Sideband PSD Estimation**:
   Evaluate cross-correlations `P_{k,n}` across `2K` disjoint adjacent frequency
   shifts `b -> b + k * (b_max - b_min + 1)` for `k in {-K..-1, +1..+K}` to
   empirically estimate local non-stationary detector noise `sigma_{cos,n}` and
   `sigma_{sin,n}` (defaulting to unbiased `ddof=1`; `ddof=0` reproduces the
   NumPy default used in the original O4 analysis script).

5. **O(N) Inverse-Variance Coherent Quadrature Accumulation**:
   Accumulate in-phase (`h0_cos`) and quadrature (`h0_sin`) strain components
   across all `N` epochs via vectorized inverse-variance weighting (`numpy.cumsum`).
   Total complexity is `O(N * (B_band + B_supp * K))` for per-epoch spectral
   processing plus `O(N)` for cumulative combination (replacing `O(N^2)` repeated
   prefix re-summation).
"""

from __future__ import annotations

import logging
import math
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

logger = logging.getLogger(__name__)

# Numerical safety floor for exact noiseless verification tests
_SIGMA_FLOOR = 1e-60


def find_spectral_support(
    signal_power: NDArray[np.float64], threshold: float = 0.99
) -> tuple[int, int]:
    """
    Identify the contiguous bin interval `[min_bin, max_bin]` around the spectral peak
    capturing at least `threshold` fraction of total template power in `O(B)` time.
    """
    if signal_power.ndim != 1 or signal_power.size == 0:
        raise ValueError("signal_power must be a non-empty 1D array.")
    if not math.isfinite(threshold) or not (0.0 < threshold <= 1.0):
        raise ValueError(f"threshold must lie in (0, 1], got {threshold}")
    if not np.all(np.isfinite(signal_power)):
        raise ValueError("signal_power contains non-finite (NaN/inf) values.")
    if np.any(signal_power < 0.0):
        raise ValueError("signal_power must be non-negative everywhere.")

    total_power = float(np.sum(signal_power))
    if not math.isfinite(total_power) or total_power <= 0.0:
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


def _extract_grid_and_spectrum(
    entry: SFTBandSlice | NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.complex128]]:
    """Extract `(bin_indices, frequencies_hz, fourier_data)` from slice or `(N, 4)` array."""
    if isinstance(entry, SFTBandSlice):
        return entry.bin_indices, entry.frequencies_hz, entry.fourier_data
    arr = np.asarray(entry, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"Expected SFTBandSlice or (N, 4) array, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("SFT spectrum array must contain at least one frequency bin.")
    bins = np.rint(arr[:, 0]).astype(np.int64)
    freqs = arr[:, 1].astype(np.float64, copy=False)
    spec = (arr[:, 2] + 1j * arr[:, 3]).astype(np.complex128)
    return bins, freqs, spec


def _validate_frequency_grid_alignment(
    gps: int,
    real_bins: NDArray[np.int64],
    real_freqs: NDArray[np.float64],
    tmpl_bins: NDArray[np.int64],
    tmpl_freqs: NDArray[np.float64],
    *,
    df_hz: float,
    tol_bins: float,
) -> None:
    """Ensure real and template narrowband SFTs lie on the exact same DFT frequency grid."""
    if real_freqs.shape != tmpl_freqs.shape:
        raise ValueError(
            f"Epoch {gps}: real spectrum length {real_freqs.size} != "
            f"template spectrum length {tmpl_freqs.size}"
        )
    if not (np.all(np.isfinite(real_freqs)) and np.all(np.isfinite(tmpl_freqs))):
        raise ValueError(f"Epoch {gps}: non-finite frequency coordinates detected.")
    if not np.array_equal(real_bins, tmpl_bins):
        raise ValueError(
            f"Epoch {gps}: DFT bin index mismatch between real "
            f"[{int(real_bins[0])}..{int(real_bins[-1])}] and template "
            f"[{int(tmpl_bins[0])}..{int(tmpl_bins[-1])}]."
        )
    freq_atol = max(tol_bins * df_hz, 1e-12)
    max_diff = float(np.max(np.abs(real_freqs - tmpl_freqs)))
    if max_diff > freq_atol:
        raise ValueError(
            f"Epoch {gps}: frequency grid misalignment of {max_diff:.3e} Hz "
            f"exceeds tolerance {freq_atol:.3e} Hz ({tol_bins} bins)."
        )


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
        skip_invalid_epochs: bool = False,
    ) -> PulsarRecoverySeries:
        """
        Execute coherent templated matched filtering across all overlapping GPS epochs.

        Parameters
        ----------
        real_sfts, template_sfts:
            GPS-keyed mappings of narrowband detector and template SFTs.
        pulsar:
            Target `PulsarInjection` specification providing reference `h0` and `f0_hz`.
        detector, gating_mode:
            Metadata tags attached to the returned `PulsarRecoverySeries`.
        skip_invalid_epochs:
            When `False` (default), raise `ValueError` immediately on any malformed,
            misaligned, non-finite, or zero-power epoch. When `True`, log a warning,
            record the epoch in `skipped_epochs`, and continue with remaining valid epochs.

        Complexity
        ----------
        - Per-epoch spectral processing: `O(N * (B_band + B_supp * K))`
        - Cumulative inverse-variance combination: `O(N)` via `numpy.cumsum`
        """
        common_epochs = sorted(set(real_sfts.keys()) & set(template_sfts.keys()))
        if not common_epochs:
            raise ValueError(
                f"No overlapping GPS epochs between real ({len(real_sfts)}) "
                f"and template ({len(template_sfts)}) SFT dictionaries."
            )

        tsft_f = float(self.config.tsft_seconds)
        df_hz = 1.0 / tsft_f
        win_fac_sq = (2.0 / tsft_f) ** 2
        h0_injected = pulsar.h0
        h0_inj_sq = h0_injected * h0_injected
        k_sidebands = self.config.off_source_sidebands
        threshold = self.config.power_capture_threshold
        ddof = self.config.sideband_ddof
        min_sidebands = max(2, ddof + 1)

        # Precompute non-zero sideband multipliers [-K, ..., -1, +1, ..., +K]
        sideband_offsets = np.array(
            [k for k in range(-k_sidebands, k_sidebands + 1) if k != 0], dtype=np.int64
        )

        valid_gps: list[int] = []
        skipped_gps: list[int] = []
        h0_cos_list: list[float] = []
        sigma_cos_list: list[float] = []
        h0_sin_list: list[float] = []
        sigma_sin_list: list[float] = []
        support_width_list: list[int] = []
        sideband_count_list: list[int] = []
        captured_frac_list: list[float] = []

        for gps in common_epochs:
            try:
                real_bins, real_freqs, real_spec = _extract_grid_and_spectrum(real_sfts[gps])
                tmpl_bins, tmpl_freqs, tmpl_spec = _extract_grid_and_spectrum(template_sfts[gps])

                _validate_frequency_grid_alignment(
                    gps,
                    real_bins,
                    real_freqs,
                    tmpl_bins,
                    tmpl_freqs,
                    df_hz=df_hz,
                    tol_bins=self.config.freq_alignment_tol_bins,
                )

                if not np.all(np.isfinite(real_spec)):
                    raise ValueError(f"Epoch {gps}: real spectrum contains non-finite values.")
                if not np.all(np.isfinite(tmpl_spec)):
                    raise ValueError(f"Epoch {gps}: template spectrum contains non-finite values.")

                # 1. Locate contiguous 99%-power frequency support of the template SFT
                signal_power = np.real(tmpl_spec) ** 2 + np.imag(tmpl_spec) ** 2
                total_tmpl_power = float(np.sum(signal_power))
                min_idx, max_idx = find_spectral_support(signal_power, threshold=threshold)
                support_len = max_idx - min_idx + 1

                # 2. Compute template normalization Lambda_n and zero-lag inner product P_0
                tmpl_win = tmpl_spec[min_idx : max_idx + 1]
                tmpl_conj = np.conj(tmpl_win)
                support_power = float(np.sum(signal_power[min_idx : max_idx + 1]))
                pure_sum = support_power * win_fac_sq
                if not math.isfinite(pure_sum) or pure_sum <= 0.0:
                    raise ValueError(f"Epoch {gps}: non-positive or non-finite template power.")
                lambda_norm = pure_sum / h0_inj_sq
                denom = lambda_norm * h0_injected
                if not math.isfinite(denom) or denom <= 0.0:
                    raise ValueError(f"Epoch {gps}: degenerate template normalization.")

                p0 = complex(np.dot(tmpl_conj, real_spec[min_idx : max_idx + 1])) * win_fac_sq

                # 3. Evaluate 2K off-source frequency-shifted sidebands via matrix-vector product
                starts = min_idx + sideband_offsets * support_len
                ends = max_idx + sideband_offsets * support_len
                in_bounds = (starts >= 0) & (ends < real_spec.size)
                valid_starts = starts[in_bounds]
                if valid_starts.size < min_sidebands:
                    raise ValueError(
                        f"Epoch {gps}: narrowband slice ({real_spec.size} bins) yields only "
                        f"{int(valid_starts.size)} off-source sidebands (need >= {min_sidebands}) "
                        f"for support width {support_len}."
                    )

                idx_grid = valid_starts[:, None] + np.arange(support_len, dtype=np.int64)[None, :]
                noise_products = (real_spec[idx_grid] @ tmpl_conj) * win_fac_sq

                # 4. Project complex inner product onto in-phase (cos) & quadrature (sin)
                h0_cos_n = float(np.real(p0) / denom)
                h0_sin_n = float(np.imag(p0) / denom)

                # Guard noiseless test cases while keeping inverse-variance weights finite
                std_real = max(float(np.std(np.real(noise_products), ddof=ddof)), _SIGMA_FLOOR)
                std_imag = max(float(np.std(np.imag(noise_products), ddof=ddof)), _SIGMA_FLOOR)
                sig_cos_n = std_real / denom
                sig_sin_n = std_imag / denom

                if not (
                    math.isfinite(h0_cos_n)
                    and math.isfinite(h0_sin_n)
                    and math.isfinite(sig_cos_n)
                    and math.isfinite(sig_sin_n)
                    and sig_cos_n > 0.0
                    and sig_sin_n > 0.0
                ):
                    raise ValueError(f"Epoch {gps}: non-finite matched-filter estimate.")

                valid_gps.append(int(gps))
                h0_cos_list.append(h0_cos_n)
                sigma_cos_list.append(sig_cos_n)
                h0_sin_list.append(h0_sin_n)
                sigma_sin_list.append(sig_sin_n)
                support_width_list.append(support_len)
                sideband_count_list.append(int(valid_starts.size))
                captured_frac_list.append(support_power / total_tmpl_power)
            except ValueError as exc:
                if not skip_invalid_epochs:
                    raise
                logger.warning(
                    "Skipping invalid epoch %d for pulsar %d: %s", gps, pulsar.pulsar_id, exc
                )
                skipped_gps.append(int(gps))

        if not valid_gps:
            raise ValueError(
                f"No valid epochs remained for pulsar {pulsar.pulsar_id} "
                f"(skipped {len(skipped_gps)} invalid epochs)."
            )

        h0_cos_epoch = np.asarray(h0_cos_list, dtype=np.float64)
        sigma_cos_epoch = np.asarray(sigma_cos_list, dtype=np.float64)
        h0_sin_epoch = np.asarray(h0_sin_list, dtype=np.float64)
        sigma_sin_epoch = np.asarray(sigma_sin_list, dtype=np.float64)

        # 5. O(N) vectorized cumulative inverse-variance weighted quadrature accumulation
        # Rescale weights by median sigma^2 to avoid float64 overflow/underflow at 1e-25 strain
        scale_cos = float(np.median(sigma_cos_epoch))
        norm_inv_var_cos = np.square(scale_cos / sigma_cos_epoch)
        cum_norm_weight_cos = np.cumsum(norm_inv_var_cos)
        h0_cos_cum = np.cumsum(h0_cos_epoch * norm_inv_var_cos) / cum_norm_weight_cos
        sigma_h0_cos_cum = scale_cos / np.sqrt(cum_norm_weight_cos)

        scale_sin = float(np.median(sigma_sin_epoch))
        norm_inv_var_sin = np.square(scale_sin / sigma_sin_epoch)
        cum_norm_weight_sin = np.cumsum(norm_inv_var_sin)
        h0_sin_cum = np.cumsum(h0_sin_epoch * norm_inv_var_sin) / cum_norm_weight_sin
        sigma_h0_sin_cum = scale_sin / np.sqrt(cum_norm_weight_sin)

        # 6. First-order error propagation for amplitude h0 = hypot(h0_cos, h0_sin) and
        #    phase dphi = atan2(h0_sin, h0_cos) in singularity-free algebraic form
        h0_epoch = np.hypot(h0_cos_epoch, h0_sin_epoch)
        h0_epoch_safe = np.maximum(h0_epoch, _SIGMA_FLOOR)
        sigma_h0_epoch = (
            np.hypot(h0_cos_epoch * sigma_cos_epoch, h0_sin_epoch * sigma_sin_epoch)
            / h0_epoch_safe
        )

        h0_cum = np.hypot(h0_cos_cum, h0_sin_cum)
        h0_cum_safe = np.maximum(h0_cum, _SIGMA_FLOOR)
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
            gps_epochs=np.asarray(valid_gps, dtype=np.int64),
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
            support_widths=np.asarray(support_width_list, dtype=np.int64),
            valid_sideband_counts=np.asarray(sideband_count_list, dtype=np.int64),
            captured_power_fractions=np.asarray(captured_frac_list, dtype=np.float64),
            skipped_epochs=tuple(skipped_gps),
        )
