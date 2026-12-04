"""Mathematical and statistical verification tests for the Templated Matched Filter."""

from __future__ import annotations

import unittest

import numpy as np

from cw_templated.config import SFTConfig
from cw_templated.matched_filter import TemplatedMatchedFilter, find_spectral_support
from cw_templated.models import (
    Detector,
    EnsembleCalibrationSummary,
    GatingMode,
    OrbitalParameters,
    PulsarInjection,
    SFTBandSlice,
)
from cw_templated.plotting import logsafe_asymmetric_yerr
from cw_templated.templates import AnalyticCWSimulatorBackend, generate_synthetic_o4_catalog


class TestSpectralSupport(unittest.TestCase):
    """Verify greedy 99%-power spectral support windowing and boundary safety."""

    def test_captures_ninety_nine_percent_power(self) -> None:
        """Window around a 5-bin template peak must capture >=99% of spectral energy."""
        power = np.zeros(200, dtype=np.float64)
        power[98:103] = np.array([2.0, 15.0, 66.0, 15.0, 2.0])
        lo, hi = find_spectral_support(power, threshold=0.99)
        captured = float(np.sum(power[lo : hi + 1]) / np.sum(power))
        self.assertGreaterEqual(captured, 0.99)
        self.assertEqual((lo, hi), (98, 102))

    def test_boundary_peaks_do_not_wrap_negative_indices(self) -> None:
        """Peaks at bin 0 or bin N-1 must clamp cleanly without negative slice wrapping."""
        left_edge = np.array([95.0, 4.5, 0.5, 0.0, 0.0], dtype=np.float64)
        self.assertEqual(find_spectral_support(left_edge, threshold=0.99), (0, 1))

        right_edge = np.array([0.0, 0.0, 0.5, 4.5, 95.0], dtype=np.float64)
        self.assertEqual(find_spectral_support(right_edge, threshold=0.99), (3, 4))


class TestTemplatedMatchedFilter(unittest.TestCase):
    """Verify unbiased amplitude, four-quadrant phase, binary Doppler, and gating SNR."""

    def setUp(self) -> None:
        self.sim = AnalyticCWSimulatorBackend(oversample_factor=4)
        self.sft_cfg = SFTConfig(tsft_seconds=1800, narrowband_hz=2.0)
        self.engine = TemplatedMatchedFilter(self.sft_cfg)
        self.isolated_pulsar = PulsarInjection.from_h0_cosi(
            pulsar_id=1,
            f0_hz=152.35,
            f1dot_hz_per_s=-2.5e-11,
            ref_time_gps=1_368_979_218.0,
            alpha_rad=1.25,
            delta_rad=-0.42,
            psi_rad=0.31,
            phi0_rad=0.85,
            h0=4.0e-24,
            cosi=0.65,
        )

    def test_exact_amplitude_and_four_quadrant_phase_recovery(self) -> None:
        """Recover exact scale*h0 and phase across all quadrants including dphi == 0."""
        epochs = [1_368_979_218 + k * 7200 for k in range(16)]
        rng = np.random.default_rng(1234)
        scale_true = 1.17

        for true_phase in (0.0, 0.62, -1.15, 2.45, -2.75):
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
            self.assertAlmostEqual(res.final_h0 / expected_h0, 1.0, places=5)
            self.assertAlmostEqual(res.final_phase_rad, true_phase, places=5)
            self.assertTrue(np.all(np.isfinite(res.sigma_phase_rad_cum)))

    def test_binary_pulsar_coherent_template_recovery(self) -> None:
        """Keplerian binary templates must coherently recover h0 and +18 us timing offset."""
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
                eccentricity=0.03,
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
        self.assertLess(abs(res.final_h0 - binary_pulsar.h0), 3.5 * res.final_sigma_h0)
        self.assertLess(abs(res.time_offset_us - 18.0), 3.5 * res.sigma_time_offset_us)
        self.assertGreater(res.final_snr, 8.0)

    def test_gating_improves_snr_under_transient_glitches(self) -> None:
        """Gated mode must yield higher SNR and tighter uncertainty when glitches occur."""
        catalog = generate_synthetic_o4_catalog(seed=77)[:4]
        epochs = [1_368_979_218 + k * 5400 for k in range(60)]
        ds_ungated = self.sim.simulate_observation_dataset(
            catalog,
            Detector.H1,
            epochs,
            gating_mode=GatingMode.UNGATED,
            glitch_rate=0.25,
            glitch_snr_boost=7.0,
            seed=77,
        )
        ds_gated = self.sim.simulate_observation_dataset(
            catalog,
            Detector.H1,
            epochs,
            gating_mode=GatingMode.GATED,
            glitch_rate=0.25,
            glitch_snr_boost=7.0,
            seed=77,
        )
        res_u = [self.engine.analyze(*ds_ungated[p.pulsar_id], p) for p in catalog]
        res_g = [self.engine.analyze(*ds_gated[p.pulsar_id], p) for p in catalog]
        sum_u = EnsembleCalibrationSummary.from_results(Detector.H1, GatingMode.UNGATED, res_u)
        sum_g = EnsembleCalibrationSummary.from_results(Detector.H1, GatingMode.GATED, res_g)

        for ru, rg in zip(sum_u.results, sum_g.results, strict=True):
            self.assertGreater(rg.final_snr, ru.final_snr)
        self.assertLess(sum_g.sigma_weighted_fractional_diff, sum_u.sigma_weighted_fractional_diff)

    def test_logsafe_asymmetric_errorbars_remain_positive(self) -> None:
        """Log-axis lower error bars must clip cleanly so y - yerr_low > 0 everywhere."""
        y = np.array([1.0e-25, 5.0e-25], dtype=np.float64)
        sigma = np.array([3.0e-25, 2.0e-25], dtype=np.float64)
        asym = logsafe_asymmetric_yerr(y, sigma)
        self.assertEqual(asym.shape, (2, 2))
        self.assertTrue(np.all((y - asym[0]) > 0.0))
        np.testing.assert_allclose(asym[1], sigma)


if __name__ == "__main__":
    unittest.main()
