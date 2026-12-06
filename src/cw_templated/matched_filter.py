"""
Coherent Frequency-Domain Templated Matched-Filter Engine for Continuous-Wave Signals.

Mathematical Overview
---------------------
For each Short Fourier Transform (SFT) epoch `n` of duration `T_SFT`, let
`x_n(b)` denote the complex narrowband detector spectrum and `h_n(b)` denote the
phase-coherent noiseless signal template generated at reference strain `h0_inj`.

1. **Frequency-Grid Integrity & Input Validation**:
   Verify that `x_n` and `h_n` share identical array lengths, strictly increasing
   finite frequencies, contiguous unique non-negative integer DFT bin indices
   consistent with `f_b = b / T_SFT`, matching SFT durations and GPS epochs,
   aligned real/template frequency coordinates (within `freq_alignment_tol_bins * df`),
   and strictly finite complex entries.

2. **Greedy Peak-Centered Adaptive Spectral Support**:
   Starting from `argmax_b |h_n(b)|^2`, greedily expand `[b_min, b_max]` one bin
   left or right (choosing the larger adjacent neighbor) until capturing at least
   a fraction `eta` (default 99%) of the template's narrowband spectral power in
   `O(B_band)` time. Preserves the exact peak-centered algorithm of the operational
   O4 analysis (not guaranteed minimum-width for arbitrary multimodal spectra).

3. **Zero-Lag Matched Filter & Normalization**:
   With Fourier window normalization `w = 2 / T_SFT`:
     `P_{0,n} = w^2 * sum_{b=b_min..b_max} conj(h_n(b)) * x_n(b)`
     `Lambda_n = (w^2 / h0_inj^2) * sum_{b=b_min..b_max} |h_n(b)|^2`

4. **Off-Source Sliding-Sideband Noise Estimation**:
   Evaluate cross-correlations `P_{k,n}` across up to `2K` disjoint adjacent frequency
   shifts `b -> b + k * (b_max - b_min + 1)` for `k in {-K..-1, +1..+K}` to
   empirically estimate local detector noise `sigma_{cos,n}` and `sigma_{sin,n}`
   (defaulting to `ddof=1` sample std; `ddof=0` reproduces the NumPy default used
   in the original O4 analysis script). Note that while `s^2` with `ddof=1` is an
   unbiased estimator of variance, `sqrt(s^2)` carries a small downward Jensen bias
   `c_4(nu) < 1` relative to `sigma`.

5. **O(N) Inverse-Variance Coherent Quadrature Accumulation**:
   Accumulate in-phase (`h0_cos`) and quadrature (`h0_sin`) strain components
   across all `N` epochs via median-rescaled vectorized inverse-variance weighting
   (`numpy.cumsum`). When recovered amplitude `h0 = hypot(h0_cos, h0_sin)` is
   identically zero (or underflows so phase is unidentifiable), phase and its
   uncertainty are explicitly reported as `NaN` rather than fabricating `0 +/- 0`,
   while `sigma_h0` falls back to the strictly positive quadrature RMS noise scale
   `sqrt(0.5 * (sigma_cos^2 + sigma_sin^2))`.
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

# Numerical safety floor for exact noiseless synthetic verification tests
_SIGMA_FLOOR = 1e-60


def find_spectral_support(
    signal_power: NDArray[np.float64], threshold: float = 0.99
) -> tuple[int, int]:
    """
    Identify the contiguous bin interval `[min_bin, max_bin]` via greedy peak-centered
    expansion capturing at least `threshold` fraction of total template power in `O(B)` time.

    Note: Matches the operational O4 greedy peak-centered algorithm. For unimodal
    narrowband CW peaks this closely tracks the minimal-width support, though for
    arbitrary asymmetric or multimodal spectra greedy expansion is not guaranteed to
    return the global minimum-width contiguous interval.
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
    gps: int,
    entry: SFTBandSlice | NDArray[np.float64],
    *,
    expected_tsft_sec: float,
    role: str,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.complex128]]:
    """Extract and validate `(bin_indices, frequencies_hz, fourier_data)` from slice or array."""
    if isinstance(entry, SFTBandSlice):
        if entry.gps_epoch != int(gps):
            raise ValueError(
                f"Epoch {gps}: {role} SFTBandSlice embedded gps_epoch ({entry.gps_epoch}) "
                f"does not match mapping key ({gps})."
            )
        if abs(entry.tsft_sec - expected_tsft_sec) > 1e-9 * max(1.0, expected_tsft_sec):
            raise ValueError(
                f"Epoch {gps}: {role} SFT duration ({entry.tsft_sec} s) does not match "
                f"configured tsft_seconds ({expected_tsft_sec} s)."
            )
        return entry.bin_indices, entry.frequencies_hz, entry.fourier_data
    slc = SFTBandSlice.from_four_column_array(
        int(gps), np.asarray(entry, dtype=np.float64), tsft_sec=expected_tsft_sec
    )
    return slc.bin_indices, slc.frequencies_hz, slc.fourier_data


def _validate_single_grid(
    gps: int,
    bins: NDArray[np.int64],
    freqs: NDArray[np.float64],
    *,
    df_hz: float,
    tol_bins: float,
    role: str,
) -> None:
    """Validate internal integrity of a single narrowband DFT frequency grid."""
    if not np.all(np.isfinite(freqs)):
        raise ValueError(f"Epoch {gps}: {role} spectrum contains non-finite frequencies.")
    if np.any(bins < 0):
        raise ValueError(f"Epoch {gps}: {role} spectrum contains negative DFT bin indices.")
    if bins.size > 1:
        expected_bins = bins[0] + np.arange(bins.size, dtype=np.int64)
        if not np.array_equal(bins, expected_bins):
            raise ValueError(
                f"Epoch {gps}: {role} DFT bin indices must be strictly contiguous and unique."
            )
        if not np.all(np.diff(freqs) > 0.0):
            raise ValueError(
                f"Epoch {gps}: {role} frequency coordinates must be strictly increasing."
            )
    # Verify frequency consistency with integer bin indices and SFT resolution df = 1 / T_SFT
    expected_freqs = bins.astype(np.float64) * df_hz
    max_freq_scale = max(1.0, float(np.max(np.abs(expected_freqs))))
    grid_atol = max(tol_bins * df_hz, 1e-9 * max_freq_scale)
    max_grid_err = float(np.max(np.abs(freqs - expected_freqs)))
    if max_grid_err > grid_atol:
        raise ValueError(
            f"Epoch {gps}: {role} frequency coordinates are inconsistent with "
            f"bin_indices / T_SFT (max error {max_grid_err:.3e} Hz > {grid_atol:.3e} Hz)."
        )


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
    """Ensure both grids are internally valid and lie on the exact same DFT frequency grid."""
    _validate_single_grid(gps, real_bins, real_freqs, df_hz=df_hz, tol_bins=tol_bins, role="real")
    _validate_single_grid(
        gps, tmpl_bins, tmpl_freqs, df_hz=df_hz, tol_bins=tol_bins, role="template"
    )
    if real_freqs.shape != tmpl_freqs.shape:
        raise ValueError(
            f"Epoch {gps}: real spectrum length {real_freqs.size} != "
            f"template spectrum length {tmpl_freqs.size}"
        )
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


def _cumulative_ivw(
    vals: NDArray[np.float64],
    sigmas: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute cumulative inverse-variance weighted means and 1-sigma uncertainties in O(N).

    Uses median-rescaled `cumsum` on the fast path, and falls back to exact prefix
    log-sum-exp normalization whenever extreme heteroscedastic spread (> ~1e150) would
    otherwise overflow or underflow `cumsum` to zero.
    """
    scale = float(np.median(sigmas))
    with np.errstate(over="ignore", under="ignore"):
        norm_w = np.square(scale / sigmas)
    cum_w = np.cumsum(norm_w)
    if np.all(np.isfinite(norm_w)) and np.all(np.isfinite(cum_w)) and np.all(cum_w > 0.0):
        best = np.cumsum(vals * norm_w) / cum_w
        sig_best = scale / np.sqrt(cum_w)
        return (
            np.asarray(best, dtype=np.float64),
            np.asarray(sig_best, dtype=np.float64),
        )

    # Exact overflow/underflow-safe prefix accumulation via running min-sigma rescaling
    n = vals.size
    best = np.empty(n, dtype=np.float64)
    sig_best = np.empty(n, dtype=np.float64)
    running_min = float(sigmas[0])
    w_acc = 0.0
    wv_acc = 0.0
    for idx in range(n):
        s_i = float(sigmas[idx])
        v_i = float(vals[idx])
        if s_i < running_min:
            rescale = (s_i / running_min) ** 2
            w_acc *= rescale
            wv_acc *= rescale
            running_min = s_i
        w_i = (running_min / s_i) ** 2
        w_acc += w_i
        wv_acc += w_i * v_i
        best[idx] = wv_acc / w_acc
        sig_best[idx] = running_min / math.sqrt(w_acc)
    return best, sig_best


def _propagate_amplitude_and_phase(
    x: NDArray[np.float64],
    sx: NDArray[np.float64],
    y: NDArray[np.float64],
    sy: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """
    Propagate quadrature estimates `(x, y)` and 1-sigma errors `(sx, sy)` into
    `(h0, sigma_h0, phase_rad, sigma_phase_rad)` using scale-normalized unit vectors.

    Physical identifiability policy:
      - When `r = hypot(x, y) == 0.0`, phase is mathematically and physically undefined;
        `phase_rad` and `sigma_phase_rad` are explicitly set to `NaN` (never `0 +/- 0`).
      - For `r == 0.0`, `sigma_h0` uses the strictly positive quadrature RMS noise scale
        `sqrt(0.5 * (sx^2 + sy^2))` so `SNR = r / sigma_h0 = 0.0` and `expected_SNR`
        remains finite and well-defined.
      - First-order linearized propagation is asymptotically valid at moderate/high SNR;
        at low SNR (`SNR < 3.0`), `PulsarRecoverySeries.low_snr_regime` flags potential
        Ricean amplitude bias and non-Gaussian phase error intervals.
    """
    r = np.hypot(x, y)
    zero_mask = r <= 0.0
    r_safe = np.where(zero_mask, 1.0, r)
    ux = np.where(zero_mask, 0.0, x / r_safe)
    uy = np.where(zero_mask, 0.0, y / r_safe)

    rms_noise = np.sqrt(0.5 * (np.square(sx) + np.square(sy)))
    sigma_h0_lin = np.hypot(ux * sx, uy * sy)
    sigma_h0 = np.where(zero_mask | (sigma_h0_lin <= 0.0), rms_noise, sigma_h0_lin)

    phase_raw = np.arctan2(y, x)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sigma_phase_raw = np.hypot(ux * sy, uy * sx) / r_safe
    phase_invalid = zero_mask | ~np.isfinite(sigma_phase_raw) | (sigma_phase_raw <= 0.0)
    phase_rad = np.where(phase_invalid, np.nan, phase_raw)
    sigma_phase_rad = np.where(phase_invalid, np.nan, sigma_phase_raw)
    return (
        np.asarray(r, dtype=np.float64),
        np.asarray(sigma_h0, dtype=np.float64),
        np.asarray(phase_rad, dtype=np.float64),
        np.asarray(sigma_phase_rad, dtype=np.float64),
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
        n_segment_excluded: int = 0,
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
        n_segment_excluded:
            Optional count of epochs excluded upstream by active science-segment filtering.

        Complexity
        ----------
        - Per-epoch spectral processing: `O(N * (B_band + B_supp * K))`
        - Cumulative inverse-variance combination: `O(N)` via `numpy.cumsum`
        """
        real_keys = set(real_sfts.keys())
        tmpl_keys = set(template_sfts.keys())
        common_epochs = sorted(real_keys & tmpl_keys)
        n_missing_real = len(tmpl_keys - real_keys)
        n_missing_tmpl = len(real_keys - tmpl_keys)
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
                real_bins, real_freqs, real_spec = _extract_grid_and_spectrum(
                    gps, real_sfts[gps], expected_tsft_sec=tsft_f, role="real"
                )
                tmpl_bins, tmpl_freqs, tmpl_spec = _extract_grid_and_spectrum(
                    gps, template_sfts[gps], expected_tsft_sec=tsft_f, role="template"
                )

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

                # 1. Locate greedy peak-centered 99%-power frequency support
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

                # 3. Evaluate up to 2K disjoint off-source shifted sidebands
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

                # Guard exact noiseless synthetic tests while keeping weights finite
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
        h0_cos_cum, sigma_h0_cos_cum = _cumulative_ivw(h0_cos_epoch, sigma_cos_epoch)
        h0_sin_cum, sigma_h0_sin_cum = _cumulative_ivw(h0_sin_epoch, sigma_sin_epoch)

        # 6. First-order propagation with explicit physical identifiability at r == 0
        h0_epoch, sigma_h0_epoch, _, _ = _propagate_amplitude_and_phase(
            h0_cos_epoch, sigma_cos_epoch, h0_sin_epoch, sigma_sin_epoch
        )
        h0_cum, sigma_h0_cum, phase_rad_cum, sigma_phase_rad_cum = _propagate_amplitude_and_phase(
            h0_cos_cum, sigma_h0_cos_cum, h0_sin_cum, sigma_h0_sin_cum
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
            snr_cum=np.asarray(snr_cum, dtype=np.float64),
            expected_snr_cum=np.asarray(expected_snr_cum, dtype=np.float64),
            support_widths=np.asarray(support_width_list, dtype=np.int64),
            valid_sideband_counts=np.asarray(sideband_count_list, dtype=np.int64),
            captured_power_fractions=np.asarray(captured_frac_list, dtype=np.float64),
            skipped_epochs=tuple(skipped_gps),
            n_real_epochs=len(real_keys),
            n_template_epochs=len(tmpl_keys),
            n_common_epochs=len(common_epochs),
            n_missing_real_epochs=n_missing_real,
            n_missing_template_epochs=n_missing_tmpl,
            n_segment_excluded_epochs=int(n_segment_excluded),
        )
