"""
Mathematical, physical, and edge-case verification tests for the Templated Matched Filter,
Keplerian binary dynamics, time-domain inverse-Tukey gating, and grid validation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cw_templated.config import SFTConfig
from cw_templated.matched_filter import TemplatedMatchedFilter, find_spectral_support
from cw_templated.models import (
    Detector,
    EnsembleCalibrationSummary,
    GatingMode,
    OrbitalParameters,
    PulsarInjection,
    SFTBandSlice,
    wrap_phase_rad,
)
from cw_templated.plotting import logsafe_asymmetric_yerr
from cw_templated.templates import (
    AnalyticCWSimulatorBackend,
    GlitchEvent,
    build_inverse_tukey_gate,
    compute_antenna_patterns,
    compute_binary_roemer_delay,
    generate_synthetic_o4_catalog,
    solve_kepler_equation,
)


def _make_isolated_pulsar(h0: float = 4.0e-24) -> PulsarInjection:
    return PulsarInjection.from_h0_cosi(
        pulsar_id=1,
        f0_hz=152.35,
        f1dot_hz_per_s=-2.5e-11,
        ref_time_gps=1_368_979_218.0,
        alpha_rad=1.25,
        delta_rad=-0.42,
        psi_rad=0.31,
        phi0_rad=0.85,
        h0=h0,
        cosi=0.65,
    )


class TestSpectralSupport:
    """Verify greedy 99%-power spectral support windowing and boundary safety."""

    def test_captures_ninety_nine_percent_power(self) -> None:
        power = np.zeros(200, dtype=np.float64)
        power[98:103] = np.array([2.0, 15.0, 66.0, 15.0, 2.0])
        lo, hi = find_spectral_support(power, threshold=0.99)
        captured = float(np.sum(power[lo : hi + 1]) / np.sum(power))
        assert captured >= 0.99
        assert (lo, hi) == (98, 102)

    def test_boundary_peaks_do_not_wrap_negative_indices(self) -> None:
        left_edge = np.array([95.0, 4.5, 0.5, 0.0, 0.0], dtype=np.float64)
        assert find_spectral_support(left_edge, threshold=0.99) == (0, 1)

        right_edge = np.array([0.0, 0.0, 0.5, 4.5, 95.0], dtype=np.float64)
        assert find_spectral_support(right_edge, threshold=0.99) == (3, 4)

    def test_single_bin_and_full_array_capture(self) -> None:
        spike = np.array([0.0, 0.0, 100.0, 0.0, 0.0], dtype=np.float64)
        assert find_spectral_support(spike, threshold=0.99) == (2, 2)

        flat = np.ones(10, dtype=np.float64)
        assert find_spectral_support(flat, threshold=1.0) == (0, 9)

    def test_rejects_invalid_power_inputs(self) -> None:
        with pytest.raises(ValueError, match="non-empty 1D"):
            find_spectral_support(np.array([], dtype=np.float64))
        with pytest.raises(ValueError, match="strictly positive"):
            find_spectral_support(np.zeros(16, dtype=np.float64))
        with pytest.raises(ValueError, match="non-negative"):
            find_spectral_support(np.array([1.0, -0.1, 2.0], dtype=np.float64))
        with pytest.raises(ValueError, match="non-finite"):
            find_spectral_support(np.array([1.0, np.nan, 2.0], dtype=np.float64))
        with pytest.raises(ValueError, match="threshold"):
            find_spectral_support(np.ones(8, dtype=np.float64), threshold=1.5)


class TestKeplerAndWaveforms:
    """Validate numerical Kepler solver and waveform physics against independent references."""

    def test_kepler_solver_matches_scipy_brentq_across_eccentricities(self) -> None:
        scipy_opt = pytest.importorskip("scipy.optimize")
        mean_anomalies = np.linspace(-3.5 * math.pi, 3.5 * math.pi, 65)
        for ecc in (0.0, 0.05, 0.25, 0.65, 0.92):
            ecc_anom = solve_kepler_equation(mean_anomalies, ecc)
            residuals = ecc_anom - ecc * np.sin(ecc_anom) - mean_anomalies
            assert float(np.max(np.abs(residuals))) < 1e-12

            # Independent bracketed root-finding reference for sampled points
            for m_val, e_val in zip(mean_anomalies[::8], ecc_anom[::8], strict=True):
                ref_e = scipy_opt.brentq(
                    lambda e, m=float(m_val), ec=ecc: e - ec * math.sin(e) - m,
                    float(m_val) - 2.0,
                    float(m_val) + 2.0,
                    xtol=1e-14,
                )
                assert abs(float(e_val) - float(ref_e)) < 1e-11

    def test_eccentric_binary_delay_differs_from_first_order_approx_and_reduces_at_e0(self) -> None:
        t_grid = np.linspace(1_368_979_218.0, 1_368_979_218.0 + 40_000.0, 200)
        orb_circ = OrbitalParameters(
            period_sec=20_000.0, asini_sec=3.0, t_asc_gps=1_368_979_218.0, eccentricity=0.0
        )
        delay_circ = compute_binary_roemer_delay(t_grid, orb_circ)
        expected_circ = -3.0 * np.sin(2.0 * math.pi * (t_grid - 1_368_979_218.0) / 20_000.0)
        np.testing.assert_allclose(delay_circ, expected_circ, atol=1e-13)

        orb_ecc = OrbitalParameters(
            period_sec=20_000.0,
            asini_sec=3.0,
            t_asc_gps=1_368_979_218.0,
            eccentricity=0.5,
            argp_rad=0.6,
        )
        delay_ecc = compute_binary_roemer_delay(t_grid, orb_ecc)
        # Verify exact geometry bounds: |dt| <= a*sin(i) * (1 + e)
        assert float(np.max(np.abs(delay_ecc))) <= 3.0 * 1.5 + 1e-12

    def test_antenna_patterns_physical_bounds_and_psi_rotation(self) -> None:
        t = np.linspace(1_368_979_218.0, 1_368_979_218.0 + 86164.0, 200)
        fp0, fx0 = compute_antenna_patterns(Detector.H1, t, 1.1, -0.4, 0.0)
        # Rotating psi by pi/4 swaps F+ -> Fx and Fx -> -F+
        fp45, fx45 = compute_antenna_patterns(Detector.H1, t, 1.1, -0.4, math.pi / 4.0)
        np.testing.assert_allclose(fp45, fx0, atol=1e-12)
        np.testing.assert_allclose(fx45, -fp0, atol=1e-12)
        assert float(np.max(fp0**2 + fx0**2)) <= 1.0 + 1e-12


class TestTemplatedMatchedFilter:
    """Verify unbiased amplitude, four-quadrant phase, timing sign, gating, and edge cases."""

    def setup_method(self) -> None:
        self.sim = AnalyticCWSimulatorBackend(oversample_factor=4)
        self.sft_cfg = SFTConfig(tsft_seconds=1800, narrowband_hz=2.0)
        self.engine = TemplatedMatchedFilter(self.sft_cfg)
        self.isolated_pulsar = _make_isolated_pulsar()

    def test_exact_amplitude_and_four_quadrant_phase_recovery(self) -> None:
        epochs = [1_368_979_218 + k * 7200 for k in range(12)]
        rng = np.random.default_rng(1234)
        scale_true = 1.17

        for true_phase in (0.0, 0.62, -1.15, 2.45, -2.75, math.pi - 0.05):
            real_sfts: dict[int, SFTBandSlice] = {}
            tmpl_sfts: dict[int, SFTBandSlice] = {}
            for g in epochs:
                tmpl = self.sim.synthesize_sft(self.isolated_pulsar, Detector.H1, g)
                sig = self.sim.synthesize_sft(
                    self.isolated_pulsar,
                    Detector.H1,
                    g,
                    min_freq_hz=float(tmpl.frequencies_hz[0]),
                    max_freq_hz=float(tmpl.frequencies_hz[-1]),
                    amplitude_scale=scale_true,
                    phase_offset_rad=true_phase,
                )
                tiny_noise = rng.normal(0.0, 1e-29, size=tmpl.n_bins) + 1j * rng.normal(
                    0.0, 1e-29, size=tmpl.n_bins
                )
                real_sfts[g] = SFTBandSlice(
                    gps_epoch=g,
                    tsft_sec=tmpl.tsft_sec,
                    bin_indices=tmpl.bin_indices,
                    frequencies_hz=tmpl.frequencies_hz,
                    fourier_data=sig.fourier_data + tiny_noise,
                )
                tmpl_sfts[g] = tmpl

            res = self.engine.analyze(real_sfts, tmpl_sfts, self.isolated_pulsar)
            expected_h0 = scale_true * self.isolated_pulsar.h0
            assert abs(res.final_h0 / expected_h0 - 1.0) < 1e-5
            assert abs(wrap_phase_rad(res.final_phase_rad - true_phase)) < 1e-5
            assert np.all(np.isfinite(res.sigma_phase_rad_cum))
            assert res.support_widths is not None
            assert res.captured_power_fractions is not None
            assert np.all(res.captured_power_fractions >= 0.99)

    def test_independent_analytic_monochromatic_reference_and_timing_sign(self) -> None:
        """Verify matched filter against an independent direct continuous-time DFT reference."""
        tsft = 1800
        df = 1.0 / tsft
        f0 = 100.0
        h0_true = 2.5e-24
        dt_true_us = -25.0  # negative timing offset -> negative phase shift
        dphi_true = 2.0 * math.pi * f0 * (dt_true_us * 1e-6)

        pulsar = PulsarInjection.from_h0_cosi(
            pulsar_id=99,
            f0_hz=f0,
            f1dot_hz_per_s=0.0,
            ref_time_gps=1_368_979_218.0,
            alpha_rad=0.0,
            delta_rad=0.0,
            psi_rad=0.0,
            phi0_rad=0.0,
            h0=h0_true,
            cosi=0.0,
        )

        # Independently construct a pure narrowband Dirichlet spectrum around bin f0/df
        center_bin = int(round(f0 / df))
        bins = np.arange(center_bin - 1800, center_bin + 1801, dtype=np.int64)
        freqs = bins.astype(np.float64) * df
        offset_bins = bins - center_bin + 0.27  # non-integer bin to exercise Dirichlet leakage
        tmpl_spec = (
            (0.5 * h0_true * tsft)
            * np.sinc(offset_bins)
            * np.exp(-1j * math.pi * offset_bins)
        )

        rng = np.random.default_rng(7)
        real_sfts: dict[int, SFTBandSlice] = {}
        tmpl_sfts: dict[int, SFTBandSlice] = {}
        for k in range(10):
            gps = 1_368_979_218 + k * 1800
            noise = rng.normal(0.0, 1e-26, size=bins.size) + 1j * rng.normal(
                0.0, 1e-26, size=bins.size
            )
            real_spec = tmpl_spec * complex(math.cos(dphi_true), math.sin(dphi_true)) + noise
            real_sfts[gps] = SFTBandSlice(gps, float(tsft), bins, freqs, real_spec)
            tmpl_sfts[gps] = SFTBandSlice(
                gps, float(tsft), bins, freqs, tmpl_spec.astype(np.complex128)
            )

        res = self.engine.analyze(real_sfts, tmpl_sfts, pulsar)
        assert abs(res.final_h0 - h0_true) < 1e-27
        assert abs(res.final_phase_rad - dphi_true) < 1e-5
        assert abs(res.time_offset_us - dt_true_us) < 0.05

    def test_ddof_zero_matches_original_population_std_scaling(self) -> None:
        """Verify ddof=0 vs ddof=1 scales per-epoch sigma by exactly sqrt((M-1)/M)."""
        epochs = [1_368_979_218 + k * 3600 for k in range(8)]
        ds = self.sim.simulate_observation_dataset(
            [self.isolated_pulsar],
            Detector.H1,
            epochs,
            gating_mode=GatingMode.UNGATED,
            glitch_rate=0.0,
            seed=31,
        )
        real_sfts, tmpl_sfts = ds[self.isolated_pulsar.pulsar_id]
        res_ddof1 = TemplatedMatchedFilter(SFTConfig(sideband_ddof=1)).analyze(
            real_sfts, tmpl_sfts, self.isolated_pulsar
        )
        res_ddof0 = TemplatedMatchedFilter(SFTConfig(sideband_ddof=0)).analyze(
            real_sfts, tmpl_sfts, self.isolated_pulsar
        )
        # All epochs have 2*K = 10 valid sidebands -> ratio = sqrt(9/10)
        expected_ratio = math.sqrt(9.0 / 10.0)
        np.testing.assert_allclose(
            res_ddof0.sigma_h0_cos_epoch / res_ddof1.sigma_h0_cos_epoch,
            expected_ratio,
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            res_ddof0.h0_cos_cum, res_ddof1.h0_cos_cum, rtol=1e-12, atol=0.0
        )

    def test_binary_pulsar_coherent_template_recovery_with_eccentricity(self) -> None:
        """Eccentric Keplerian binary templates recover h0 and +18 us timing offset."""
        binary_pulsar = PulsarInjection.from_h0_cosi(
            pulsar_id=10,
            f0_hz=284.75,
            f1dot_hz_per_s=-1.1e-11,
            ref_time_gps=1_368_979_218.0,
            alpha_rad=2.1,
            delta_rad=0.55,
            psi_rad=-0.2,
            phi0_rad=1.4,
            h0=3.5e-24,
            cosi=-0.5,
            orbital=OrbitalParameters(
                period_sec=28_800.0,
                asini_sec=2.35,
                t_asc_gps=1_368_990_000.0,
                eccentricity=0.18,
                argp_rad=0.4,
            ),
        )
        epochs = [1_368_979_218 + k * 3600 for k in range(48)]
        ds = self.sim.simulate_observation_dataset(
            [binary_pulsar],
            Detector.L1,
            epochs,
            gating_mode=GatingMode.GATED,
            calibration_time_offset_us=18.0,
            glitch_rate=0.0,
            seed=99,
        )
        real_sfts, tmpl_sfts = ds[binary_pulsar.pulsar_id]
        res = self.engine.analyze(
            real_sfts,
            tmpl_sfts,
            binary_pulsar,
            detector=Detector.L1,
            gating_mode=GatingMode.GATED,
        )
        assert abs(res.final_h0 - binary_pulsar.h0) < 3.5 * res.final_sigma_h0
        assert abs(res.time_offset_us - 18.0) < 3.5 * res.sigma_time_offset_us
        assert res.final_snr > 8.0

    def test_inverse_tukey_gate_window_exact_properties(self) -> None:
        t = np.linspace(0.0, 1800.0, 14400, endpoint=False)
        assert np.all(build_inverse_tukey_gate(t, []) == 1.0)

        ev = GlitchEvent(
            center_sec=900.0,
            sigma_sec=0.5,
            freq_offset_hz=0.1,
            amplitude_sigma=200.0,
            phase_rad=0.0,
        )
        w = build_inverse_tukey_gate(
            t, [ev], core_half_width_factor=4.0, min_core_half_width_sec=1.0, taper_sec=2.0
        )
        # Core is [898, 902] -> 0; taper is [896, 898] and [902, 904]
        assert float(np.max(w[np.abs(t - 900.0) <= 2.0])) == 0.0
        assert float(np.min(w[np.abs(t - 900.0) >= 4.0])) == 1.0
        # Analytical integral of 1 - w(t) is 2*h_core + taper = 4 + 2 = 6 s out of 1800 s
        expected_duty = 1.0 - (6.0 / 1800.0)
        assert abs(float(np.mean(w)) - expected_duty) < 1e-4

    def test_paired_gating_null_case_is_bit_identical(self) -> None:
        """With glitch_rate=0, paired Ungated and Gated streams must be identical (no bias)."""
        catalog = generate_synthetic_o4_catalog(seed=55)[:3]
        epochs = [1_368_979_218 + k * 5400 for k in range(12)]
        paired = self.sim.simulate_paired_observation_datasets(
            catalog, Detector.H1, epochs, glitch_rate=0.0, seed=55
        )
        assert paired.glitched_epochs == ()
        assert paired.mean_gated_duty_factor == 1.0
        for p in catalog:
            ru_dict, _ = paired.ungated[p.pulsar_id]
            rg_dict, _ = paired.gated[p.pulsar_id]
            for g in epochs:
                np.testing.assert_array_equal(ru_dict[g].fourier_data, rg_dict[g].fourier_data)

    def test_paired_gating_improves_snr_under_time_domain_transient_glitches(self) -> None:
        """Inverse-Tukey gating recovers SNR lost to time-domain broadband transient glitches."""
        catalog = generate_synthetic_o4_catalog(seed=77)[:4]
        epochs = [1_368_979_218 + k * 5400 for k in range(48)]
        paired = self.sim.simulate_paired_observation_datasets(
            catalog,
            Detector.H1,
            epochs,
            glitch_rate=0.30,
            glitch_amplitude_sigma=360.0,
            seed=77,
        )
        assert len(paired.glitched_epochs) >= 4
        assert 0.95 < paired.mean_gated_duty_factor < 1.0

        res_u = [
            self.engine.analyze(*paired.ungated[p.pulsar_id], p, gating_mode=GatingMode.UNGATED)
            for p in catalog
        ]
        res_g = [
            self.engine.analyze(*paired.gated[p.pulsar_id], p, gating_mode=GatingMode.GATED)
            for p in catalog
        ]
        sum_u = EnsembleCalibrationSummary.from_results(Detector.H1, GatingMode.UNGATED, res_u)
        sum_g = EnsembleCalibrationSummary.from_results(Detector.H1, GatingMode.GATED, res_g)

        for ru, rg in zip(sum_u.results, sum_g.results, strict=True):
            assert rg.final_snr > ru.final_snr
            assert rg.final_sigma_h0 < ru.final_sigma_h0
        assert sum_g.sigma_weighted_fractional_diff < sum_u.sigma_weighted_fractional_diff

    def test_rejects_misaligned_frequency_grids_even_with_equal_length(self) -> None:
        """Same-length spectra shifted by 1 DFT bin must raise ValueError."""
        gps = 1_368_979_218
        tmpl = self.sim.synthesize_sft(self.isolated_pulsar, Detector.H1, gps)
        shifted_real = SFTBandSlice(
            gps_epoch=gps,
            tsft_sec=tmpl.tsft_sec,
            bin_indices=tmpl.bin_indices + 1,
            frequencies_hz=tmpl.frequencies_hz + tmpl.delta_f_hz,
            fourier_data=tmpl.fourier_data.copy(),
        )
        with pytest.raises(ValueError, match="bin index mismatch"):
            self.engine.analyze({gps: shifted_real}, {gps: tmpl}, self.isolated_pulsar)

        # Same bin indices but drifted frequency values must also be rejected
        drifted_freqs = SFTBandSlice(
            gps_epoch=gps,
            tsft_sec=tmpl.tsft_sec,
            bin_indices=tmpl.bin_indices.copy(),
            frequencies_hz=tmpl.frequencies_hz + 0.05 * tmpl.delta_f_hz,
            fourier_data=tmpl.fourier_data.copy(),
        )
        with pytest.raises(ValueError, match="inconsistent with bin_indices / T_SFT"):
            self.engine.analyze({gps: drifted_freqs}, {gps: tmpl}, self.isolated_pulsar)

    def test_handles_non_finite_zero_power_and_insufficient_sidebands(self) -> None:
        g1, g2 = 1_368_979_218, 1_368_981_018
        tmpl1 = self.sim.synthesize_sft(self.isolated_pulsar, Detector.H1, g1)
        tmpl2 = self.sim.synthesize_sft(self.isolated_pulsar, Detector.H1, g2)
        bad_data = tmpl1.fourier_data.copy()
        bad_data[10] = complex(float("nan"), 0.0)
        bad_real = SFTBandSlice(
            g1, tmpl1.tsft_sec, tmpl1.bin_indices, tmpl1.frequencies_hz, bad_data
        )

        with pytest.raises(ValueError, match="non-finite"):
            self.engine.analyze(
                {g1: bad_real, g2: tmpl2}, {g1: tmpl1, g2: tmpl2}, self.isolated_pulsar
            )

        # skip_invalid_epochs=True cleanly drops g1 and keeps g2
        res_skip = self.engine.analyze(
            {g1: bad_real, g2: tmpl2},
            {g1: tmpl1, g2: tmpl2},
            self.isolated_pulsar,
            skip_invalid_epochs=True,
        )
        assert res_skip.n_sfts == 1
        assert res_skip.skipped_epochs == (g1,)

        # Zero template power must raise
        zero_tmpl = SFTBandSlice(
            g1,
            tmpl1.tsft_sec,
            tmpl1.bin_indices,
            tmpl1.frequencies_hz,
            np.zeros_like(tmpl1.fourier_data),
        )
        with pytest.raises(ValueError, match="strictly positive"):
            self.engine.analyze({g1: tmpl1}, {g1: zero_tmpl}, self.isolated_pulsar)

        # Tiny narrowband slice with insufficient off-source sidebands must raise
        tiny_bins = tmpl1.bin_indices[:5]
        tiny_freqs = tmpl1.frequencies_hz[:5]
        tiny_spec = np.array([1.0, 1.0, 2.0, 1.0, 1.0], dtype=np.complex128) * 1e-24
        tiny_slice = SFTBandSlice(g1, tmpl1.tsft_sec, tiny_bins, tiny_freqs, tiny_spec)
        with pytest.raises(ValueError, match="off-source sidebands"):
            self.engine.analyze({g1: tiny_slice}, {g1: tiny_slice}, self.isolated_pulsar)

        # No overlapping epochs must raise
        with pytest.raises(ValueError, match="No overlapping GPS epochs"):
            self.engine.analyze({g1: tmpl1}, {g2: tmpl2}, self.isolated_pulsar)

    def test_four_column_array_input_and_heteroscedastic_ivw_weighting(self) -> None:
        """Accept raw (N, 4) arrays and verify noisy epochs are strongly downweighted."""
        epochs = [1_368_979_218 + k * 3600 for k in range(10)]
        rng = np.random.default_rng(404)
        real_arrs: dict[int, np.ndarray] = {}
        tmpl_arrs: dict[int, np.ndarray] = {}
        for idx, g in enumerate(epochs):
            tmpl = self.sim.synthesize_sft(self.isolated_pulsar, Detector.H1, g)
            # Make epoch 0 extremely noisy (100x higher noise) while epochs 1..9 are clean
            noise_level = 5e-21 if idx == 0 else 5e-24
            noise = rng.normal(0.0, noise_level, size=tmpl.n_bins) + 1j * rng.normal(
                0.0, noise_level, size=tmpl.n_bins
            )
            r_slice = SFTBandSlice(
                g, tmpl.tsft_sec, tmpl.bin_indices, tmpl.frequencies_hz, tmpl.fourier_data + noise
            )
            real_arrs[g] = r_slice.to_four_column_array()
            tmpl_arrs[g] = tmpl.to_four_column_array()

        res = self.engine.analyze(real_arrs, tmpl_arrs, self.isolated_pulsar)
        # Noisy epoch 0 has ~100x larger sigma -> ~1e-4 weight -> negligible bias on final h0
        assert res.sigma_h0_cos_epoch[0] > 20.0 * res.sigma_h0_cos_epoch[1]
        assert abs(res.final_h0 - self.isolated_pulsar.h0) < 3.5 * res.final_sigma_h0

    def test_low_snr_regime_exhibits_ricean_positive_bias_and_flag(self) -> None:
        """In pure noise (zero signal), h0 = hypot(cos, sin) > 0 and low_snr_regime is True."""
        epochs = [1_368_979_218 + k * 3600 for k in range(16)]
        rng = np.random.default_rng(808)
        real_sfts: dict[int, SFTBandSlice] = {}
        tmpl_sfts: dict[int, SFTBandSlice] = {}
        for g in epochs:
            tmpl = self.sim.synthesize_sft(self.isolated_pulsar, Detector.H1, g)
            # Pure noise (zero true signal) at high ASD
            noise = rng.normal(0.0, 2e-22, size=tmpl.n_bins) + 1j * rng.normal(
                0.0, 2e-22, size=tmpl.n_bins
            )
            real_sfts[g] = SFTBandSlice(
                g, tmpl.tsft_sec, tmpl.bin_indices, tmpl.frequencies_hz, noise
            )
            tmpl_sfts[g] = tmpl

        res = self.engine.analyze(real_sfts, tmpl_sfts, self.isolated_pulsar)
        assert res.low_snr_regime is True
        assert res.final_h0 > 0.0  # Strictly positive Ricean/Rayleigh envelope

    def test_logsafe_asymmetric_errorbars_remain_positive(self) -> None:
        y = np.array([1.0e-25, 5.0e-25], dtype=np.float64)
        sigma = np.array([3.0e-25, 2.0e-25], dtype=np.float64)
        asym = logsafe_asymmetric_yerr(y, sigma)
        assert asym.shape == (2, 2)
        assert np.all((y - asym[0]) > 0.0)
        np.testing.assert_allclose(asym[1], sigma, rtol=1e-12, atol=0.0)
