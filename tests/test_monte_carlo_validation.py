"""
Monte Carlo Statistical Validation Suite for the Templated Matched Filter.

Verifies empirical unbiasedness, finite-sideband inverse-chi-squared pull
calibration (interpolating from exact Student-t_nu at N=1 toward the large-N
asymptotic dispersion `sqrt(nu / (nu - 4))` where `nu = 2*K - 1` under
independent locally white Gaussian sidebands), large-K Gaussian convergence,
empirical coverage, and coherent `sqrt(N_SFT)` SNR scaling across fixed-seed
synthetic Gaussian noise ensembles.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cw_templated.config import SFTConfig
from cw_templated.matched_filter import TemplatedMatchedFilter
from cw_templated.models import Detector, PulsarInjection, SFTBandSlice, wrap_phase_rad
from cw_templated.templates import AnalyticCWSimulatorBackend


def _run_mc_ensemble(
    *,
    n_trials: int,
    n_epochs: int,
    off_source_sidebands: int,
    seed: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Run fixed-seed stationary Gaussian Monte Carlo trials for a single pulsar."""
    rng = np.random.default_rng(seed)
    tsft = 1800
    pulsar = PulsarInjection.from_h0_cosi(
        pulsar_id=4,
        f0_hz=138.0,
        f1dot_hz_per_s=-1.2e-11,
        ref_time_gps=1_368_979_218.0,
        alpha_rad=1.4,
        delta_rad=-0.35,
        psi_rad=0.2,
        phi0_rad=0.5,
        h0=3.5e-24,
        cosi=0.7,
    )
    sim = AnalyticCWSimulatorBackend(oversample_factor=4)
    engine = TemplatedMatchedFilter(
        SFTConfig(
            tsft_seconds=tsft,
            narrowband_hz=2.0,
            off_source_sidebands=off_source_sidebands,
            sideband_ddof=1,
        )
    )

    epochs = [1_368_979_218 + k * 7200 for k in range(n_epochs)]
    templates: dict[int, SFTBandSlice] = {
        g: sim.synthesize_sft(pulsar, Detector.H1, g, tsft_sec=tsft) for g in epochs
    }
    sigma_re_im = 0.5 * math.sqrt(float(tsft)) * 5.0e-24

    z_cos = np.empty(n_trials, dtype=np.float64)
    z_sin = np.empty(n_trials, dtype=np.float64)
    z_phase = np.empty(n_trials, dtype=np.float64)
    # Expected diurnal-weighted template-norm scaling across the exact epoch grid
    n_day = n_epochs // 2  # 12 epochs * 7200s = 24h (one full diurnal cycle)
    snr_day1 = np.empty(n_trials, dtype=np.float64)
    snr_final = np.empty(n_trials, dtype=np.float64)

    for trial in range(n_trials):
        real_sfts: dict[int, SFTBandSlice] = {}
        for g in epochs:
            tmpl = templates[g]
            noise = rng.normal(0.0, sigma_re_im, size=tmpl.n_bins) + 1j * rng.normal(
                0.0, sigma_re_im, size=tmpl.n_bins
            )
            real_sfts[g] = SFTBandSlice(
                gps_epoch=g,
                tsft_sec=tmpl.tsft_sec,
                bin_indices=tmpl.bin_indices,
                frequencies_hz=tmpl.frequencies_hz,
                fourier_data=(tmpl.fourier_data + noise).astype(np.complex128),
            )
        res = engine.analyze(real_sfts, templates, pulsar)
        z_cos[trial] = (res.h0_cos_cum[-1] - pulsar.h0) / res.sigma_h0_cos_cum[-1]
        z_sin[trial] = (res.h0_sin_cum[-1] - 0.0) / res.sigma_h0_sin_cum[-1]
        z_phase[trial] = wrap_phase_rad(res.final_phase_rad - 0.0) / res.final_sigma_phase_rad
        snr_day1[trial] = float(res.expected_snr_cum[max(0, n_day - 1)])
        snr_final[trial] = float(res.expected_snr_cum[-1])

    return z_cos, z_sin, z_phase, snr_day1, snr_final


@pytest.mark.slow
def test_monte_carlo_finite_sideband_and_asymptotic_calibration() -> None:
    """
    Validate both regimes of the templated matched-filter uncertainty estimator
    under mutually independent locally white Gaussian off-source sidebands:

    1. Default O4 configuration (`K = 5` -> `M = 10` sidebands, `nu = 9` dof):
       Inverse-variance weighting with per-epoch sample variances `s_n^2 ~ sigma^2 * chi2_nu / nu`
       produces a scale-mixture-of-Gaussians pull whose dispersion approaches the large-N
       asymptotic limit `std_inf(z) = sqrt(nu / (nu - 4)) = sqrt(9/5) ~= 1.342` (finite
       N=24 dispersion `~= 1.320`, 2-sigma coverage `~= 87.1%`; large-N limit `~= 86.4%`).
    2. Large-sideband regime (`K = 25` -> `M = 50` sidebands, `nu = 49` dof):
       Pull dispersion tightens toward the large-N asymptotic limit `sqrt(49 / 45) ~= 1.0435`
       and 2-sigma coverage approaches `~= 94.5%`.
    """
    # Regime 1: Default K=5 (nu = 9)
    z_cos_5, z_sin_5, z_ph_5, snr_early, snr_final = _run_mc_ensemble(
        n_trials=120, n_epochs=24, off_source_sidebands=5, seed=202604
    )
    expected_std_k5 = math.sqrt(9.0 / 5.0)  # 1.3416
    for z_arr in (z_cos_5, z_sin_5, z_ph_5):
        # Unbiasedness (|mean z| < 3.5 * std / sqrt(120) ~= 0.43)
        assert abs(float(np.mean(z_arr))) < 0.43
        std_emp = float(np.std(z_arr, ddof=1))
        assert expected_std_k5 * 0.78 <= std_emp <= expected_std_k5 * 1.22
        cov_2s = float(np.mean(np.abs(z_arr) <= 2.0))
        assert 0.76 <= cov_2s <= 0.96

    # Coherent SNR scaling across full diurnal cycles (N=12 -> N=24): ideal sqrt(2) ~= 1.414
    snr_ratio = float(np.mean(snr_final / snr_early))
    assert 1.25 <= snr_ratio <= 1.60

    # Regime 2: Large-sideband K=25 (nu = 49) -> near-ideal N(0, 1) pulls
    z_cos_25, z_sin_25, z_ph_25, _, _ = _run_mc_ensemble(
        n_trials=100, n_epochs=16, off_source_sidebands=25, seed=202605
    )
    expected_std_k25 = math.sqrt(49.0 / 45.0)  # 1.0435
    for z_arr in (z_cos_25, z_sin_25, z_ph_25):
        assert abs(float(np.mean(z_arr))) < 0.35
        std_emp = float(np.std(z_arr, ddof=1))
        assert expected_std_k25 * 0.80 <= std_emp <= expected_std_k25 * 1.22
        cov_2s = float(np.mean(np.abs(z_arr) <= 2.0))
        assert cov_2s >= 0.88
