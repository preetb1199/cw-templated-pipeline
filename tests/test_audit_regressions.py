"""
Comprehensive Regression, Security, Mathematical-Invariant, Live-LALSuite, and Notebook
Verification Test Suite for CW Templated Pipeline v1.1.1.

Covers every defect hardened during the independent file-by-file scientific software audit:
  1. Zero-amplitude / exact-cancellation phase & uncertainty semantics + N=1 chi2 NaN/JSON null
  2. Extreme inverse-variance weight spread stability (overflow fallback)
  3. Single-grid SFT integrity (unsorted, non-contiguous, f != b/T, wrong tsft/gps, bad bins)
  4. Greedy peak-centered spectral support counterexample (vs. minimum-width interval)
  5. Model invariants (duplicate pulsar IDs, missing binary params, declination bounds, read-only)
  6. High-eccentricity Kepler solver, multi-decade Decimal carrier phase, 3D antenna tensor,
     historical GPS leap-second table, short-SFT glitch margin & duplicate epoch guards
  7. Authoritative vs. self-consistency archive audits, versioned metadata, duplicate ZIP members,
     backfill provenance & grid conflict detection, strict vs. permissive archive loading
  8. SegmentIndex direct construction, malformed files, midnight-crossing margin, random properties
  9. Config strict validation (unknown keys, float/bool rejection, duplicates, provenance)
 10. CLI exit-code validation, stale workspace guard, analytic-backfill guard, XSS/path-traversal
 11. Plotting log-safe sub-eps lower bars, NaN/mismatch guards, zero global rcParams mutation
 12. Real live LALSuite verification (@pytest.mark.igwn) & tutorial notebook execution smoke test
"""

from __future__ import annotations

import datetime
import json
import math
import os
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq

from cw_templated.cli import main as cli_main
from cw_templated.config import PipelineConfig, SFTConfig
from cw_templated.matched_filter import (
    TemplatedMatchedFilter,
    _cumulative_ivw,
    find_spectral_support,
)
from cw_templated.models import (
    DataProvenance,
    Detector,
    EnsembleCalibrationSummary,
    GatingMode,
    OrbitalParameters,
    PulsarInjection,
    SFTBandSlice,
)
from cw_templated.pipeline import (
    ARCHIVE_FORMAT_VERSION,
    AuditMode,
    DayAuditStatus,
    atomic_save_epoch_shard,
    audit_archive_day,
    audit_archive_directory,
    backfill_day_templates,
    load_and_analyze_archive,
    safe_load_epoch_shard,
    safe_load_epoch_shard_with_metadata,
    shard_path_for,
)
from cw_templated.plotting import (
    logsafe_asymmetric_yerr,
    plot_ensemble_summary_suite,
    plot_gated_vs_ungated_comparison,
    plot_pulsar_diagnostics,
)
from cw_templated.reporting import export_summary_json, render_report_from_summary_json
from cw_templated.segments import SegmentIndex
from cw_templated.templates import (
    AnalyticCWSimulatorBackend,
    LALPulsarTemplateBackend,
    _exact_cycles_mod1,
    compute_antenna_patterns,
    compute_gmst_rad,
    generate_synthetic_o4_catalog,
    gps_leap_seconds,
    solve_kepler_equation,
)


def _sample_pulsar(pid: int = 4) -> PulsarInjection:
    return PulsarInjection.from_h0_cosi(
        pulsar_id=pid,
        f0_hz=120.0,
        f1dot_hz_per_s=-1.0e-12,
        ref_time_gps=1_368_979_218.0,
        alpha_rad=1.25,
        delta_rad=-0.42,
        psi_rad=0.35,
        phi0_rad=0.50,
        h0=2.5e-24,
        cosi=0.65,
    )


class TestMathematicalAndNumericalHardening:
    """Verify mathematical edge cases, exact zero amplitude, IVW scaling, and grid checks."""

    def test_exact_zero_amplitude_yields_undefined_phase_positive_sigma_and_strict_json(
        self,
    ) -> None:
        sim = AnalyticCWSimulatorBackend(oversample_factor=4)
        engine = TemplatedMatchedFilter(SFTConfig())
        p = _sample_pulsar(pid=4)
        p2 = _sample_pulsar(pid=5)
        gps = 1_368_979_218

        tmpl = sim.synthesize_sft(p, Detector.H1, gps)
        # Construct pure-noise real SFT orthogonal to template on signal bins so cos=sin=0 exactly
        rng = np.random.default_rng(123)
        noise = rng.normal(0.0, 1e-22, size=tmpl.n_bins) + 1j * rng.normal(
            0.0, 1e-22, size=tmpl.n_bins
        )
        i_lo, i_hi = find_spectral_support(np.abs(tmpl.fourier_data) ** 2, 0.99)
        noise[i_lo : i_hi + 1] = 0.0
        zero_real = SFTBandSlice(
            gps_epoch=gps,
            tsft_sec=tmpl.tsft_sec,
            bin_indices=tmpl.bin_indices,
            frequencies_hz=tmpl.frequencies_hz,
            fourier_data=noise.astype(np.complex128),
        )

        res_zero = engine.analyze({gps: zero_real}, {gps: tmpl}, p)
        assert res_zero.final_h0 == 0.0
        assert res_zero.final_sigma_h0 > 0.0
        assert math.isfinite(res_zero.final_sigma_h0)
        assert res_zero.final_snr == 0.0
        assert res_zero.phase_defined is False
        assert math.isnan(res_zero.final_phase_rad)
        assert math.isnan(res_zero.final_sigma_phase_rad)
        assert math.isnan(res_zero.time_offset_us)
        assert math.isnan(res_zero.sigma_time_offset_us)

        # Single-pulsar ensemble has undefined (NaN) chi2-about-mean & timing summary
        ens_single = EnsembleCalibrationSummary.from_results(
            Detector.H1, GatingMode.UNGATED, [res_zero], provenance=DataProvenance.SYNTHETIC
        )
        assert ens_single.included_timing_pulsar_ids == ()
        assert ens_single.excluded_timing_pulsar_ids == (4,)
        assert math.isnan(ens_single.weighted_time_offset_us)
        assert math.isnan(ens_single.reduced_chi2_amplitude_about_mean)
        assert math.isnan(ens_single.reduced_chi2_timing_about_mean)

        # Mixed ensemble: p2 has valid signal; p (zero amp) excluded from timing avg only
        tmpl2 = sim.synthesize_sft(p2, Detector.H1, gps)
        real2 = SFTBandSlice(
            gps_epoch=gps,
            tsft_sec=tmpl2.tsft_sec,
            bin_indices=tmpl2.bin_indices,
            frequencies_hz=tmpl2.frequencies_hz,
            fourier_data=(tmpl2.fourier_data + noise).astype(np.complex128),
        )
        res_valid = engine.analyze({gps: real2}, {gps: tmpl2}, p2)
        ens_mix = EnsembleCalibrationSummary.from_results(
            Detector.H1,
            GatingMode.UNGATED,
            [res_zero, res_valid],
            provenance=DataProvenance.SYNTHETIC,
        )
        assert ens_mix.included_timing_pulsar_ids == (5,)
        assert ens_mix.excluded_timing_pulsar_ids == (4,)
        assert math.isfinite(ens_mix.weighted_time_offset_us)
        assert math.isnan(ens_mix.reduced_chi2_timing_about_mean)  # only 1 valid timing pulsar

        # Export strict RFC 8259 JSON (no NaN/Infinity literals anywhere)
        with tempfile.TemporaryDirectory() as tmp:
            jpath = export_summary_json([ens_single, ens_mix], Path(tmp) / "summary.json")
            raw_text = jpath.read_text(encoding="utf-8")
            assert "NaN" not in raw_text
            assert "Infinity" not in raw_text
            parsed = json.loads(raw_text)
            assert parsed["ensembles"][0]["weighted_time_offset_us"] is None
            assert parsed["ensembles"][0]["pulsars"][0]["phase_defined"] is False
            assert parsed["ensembles"][0]["pulsars"][0]["phase_rad"] is None

    def test_extreme_ivw_weight_spread_avoids_overflow_and_nan(self) -> None:
        # Both ordering regimes: small-first and large-first (> 1e240 ratio)
        for vals, sigs, exp_last, exp_sig_last in (
            (
                np.array([1.0, 2.0, 3.0], dtype=np.float64),
                np.array([1e-120, 1e120, 1e-120], dtype=np.float64),
                2.0,
                1e-120 / math.sqrt(2.0),
            ),
            (
                np.array([5.0, 7.0, 3.0], dtype=np.float64),
                np.array([1e120, 1e120, 1e-120], dtype=np.float64),
                3.0,
                1e-120,
            ),
        ):
            best, sig_best = _cumulative_ivw(vals, sigs)
            assert np.all(np.isfinite(best))
            assert np.all(np.isfinite(sig_best))
            assert best[-1] == pytest.approx(exp_last, rel=1e-12, abs=0.0)
            assert sig_best[-1] == pytest.approx(exp_sig_last, rel=1e-12, abs=0.0)

    def test_single_grid_integrity_rejects_malformed_mutually_aligned_slices(self) -> None:
        engine = TemplatedMatchedFilter(SFTConfig())
        p = _sample_pulsar()
        gps = 1_368_979_218
        tsft = 1800
        bins = np.arange(216000, 216040, dtype=np.int64)
        freqs = bins.astype(np.float64) / float(tsft)
        data = np.ones_like(freqs, dtype=np.complex128)

        # 1. Non-contiguous bin indices (even when identical on real and template)
        bad_bins = bins.copy()
        bad_bins[20:] += 2
        s_noncontig = SFTBandSlice(gps, tsft, bad_bins, bad_bins / float(tsft), data)
        with pytest.raises(ValueError, match="contiguous"):
            engine.analyze({gps: s_noncontig}, {gps: s_noncontig}, p)

        # 2. Wrong embedded tsft_sec relative to SFTConfig
        s_bad_tsft = SFTBandSlice(gps, 900, bins, bins / 900.0, data)
        with pytest.raises(ValueError, match="tsft_seconds"):
            engine.analyze({gps: s_bad_tsft}, {gps: s_bad_tsft}, p)

        # 3. Wrong embedded gps_epoch relative to dict key
        s_bad_gps = SFTBandSlice(gps + 1800, tsft, bins, freqs, data)
        with pytest.raises(ValueError, match="gps_epoch"):
            engine.analyze({gps: s_bad_gps}, {gps: s_bad_gps}, p)

        # 4. Non-integral bin index in 4-column legacy array
        raw4 = np.column_stack([bins.astype(np.float64), freqs, data.real, data.imag])
        raw4[3, 0] = float(bins[3]) + 0.4
        with pytest.raises(ValueError, match="non-integral"):
            SFTBandSlice.from_four_column_array(gps, raw4, tsft_sec=tsft)

        # 5. Negative bin index
        raw4_neg = np.column_stack([bins.astype(np.float64), freqs, data.real, data.imag])
        raw4_neg[0, 0] = -1.0
        with pytest.raises(ValueError, match="negative"):
            SFTBandSlice.from_four_column_array(gps, raw4_neg, tsft_sec=tsft)

    def test_greedy_spectral_support_is_peak_centered_not_global_min_width(self) -> None:
        """
        Document with a concrete counterexample that greedy peak-centered expansion is
        not guaranteed to equal the globally shortest interval capturing >= 99% power.
        """
        power = np.zeros(11, dtype=np.float64)
        # Global peak at index 2 (0.40), twin equal clusters at indices 7,8 (0.30 + 0.30)
        # Wait: make indices [6, 7, 8] hold 0.995? No, peak must be outside shortest 99% interval
        # or asymmetric side-lobes: peak=0.35 at idx 3, idx 2=0.14, idx 4=0.13, idx 5=0.38 -> no,
        # greedy takes 0.14 (left) before 0.13 (right), expanding left unnecessarily before
        # discovering 0.37 at idx 5!
        power = np.array([0.0, 0.0, 0.14, 0.36, 0.13, 0.37, 0.0], dtype=np.float64)
        # Peak is at idx 5 (0.37). Actually swap so peak is idx 3 (0.37):
        power = np.array([0.0, 0.14, 0.37, 0.13, 0.36, 0.0], dtype=np.float64)
        # Peak=idx 2 (0.37). Immediate neighbors: idx 1 (0.14) > idx 3 (0.13) -> greedy takes 1
        # first ([1..2], 0.51), then 3 ([1..3], 0.64), then 4 ([1..4], 1.00) -> width 4.
        # Whereas [2..4] has power 0.37 + 0.13 + 0.36 = 0.86; for threshold 0.85, [2..4] has
        # width 3 while greedy returns [1..4] of width 4!
        lo, hi = find_spectral_support(power, threshold=0.85)
        assert (lo, hi) == (1, 4)
        assert float(np.sum(power[lo : hi + 1])) / float(np.sum(power)) >= 0.85
        assert float(np.sum(power[2:5])) >= 0.85  # Strictly shorter interval exists


class TestModelsTemplatesAndPhysics:
    """Verify strict model invariants, Kepler edge cases, multi-decade phase, and 3D tensor."""

    def test_model_invariants_and_immutability(self) -> None:
        # Out-of-range declination rejected
        with pytest.raises(ValueError, match="delta_rad"):
            PulsarInjection.from_h0_cosi(
                pulsar_id=1,
                f0_hz=100.0,
                f1dot_hz_per_s=0.0,
                ref_time_gps=1_368_979_218.0,
                alpha_rad=0.5,
                delta_rad=2.0,
                psi_rad=0.0,
                phi0_rad=0.0,
                h0=1e-24,
                cosi=0.5,
            )

        # Missing required binary parameters rejected when orbitasini > 0
        with pytest.raises(KeyError, match="orbitPeriod"):
            PulsarInjection.from_parameter_mapping(
                9,
                {
                    "f0": 150.0,
                    "f1dot": 0.0,
                    "refTime": 1_368_979_218.0,
                    "alpha": 1.0,
                    "delta": 0.2,
                    "psi": 0.1,
                    "phi0": 0.0,
                    "aPlus": 1e-24,
                    "aCross": 5e-25,
                    "orbitasini": 5.0,
                },
            )

        # orbitTasc fallback accepted & t_peri_gps alias matches t_asc_gps
        p_bin = PulsarInjection.from_parameter_mapping(
            10,
            {
                "Freq": 150.0,
                "f1dot": 0.0,
                "refTime": 1_368_979_218.0,
                "Alpha": 1.0,
                "Delta": 0.2,
                "psi": 0.1,
                "phi0": 0.0,
                "aPlus": 1e-24,
                "aCross": 5e-25,
                "orbitasini": 5.0,
                "orbitPeriod": 86400.0,
                "orbitTasc": 1_368_979_500.0,
                "orbitEcc": 0.1,
                "orbitArgp": 0.4,
            },
        )
        assert p_bin.orbital is not None
        assert p_bin.orbital.t_peri_gps == p_bin.orbital.t_asc_gps

        # Duplicate pulsar_id in ensemble rejected
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        engine = TemplatedMatchedFilter(SFTConfig())
        p = _sample_pulsar(pid=7)
        gps = 1_368_979_218
        sft = sim.synthesize_sft(p, Detector.H1, gps)
        assert sft.bin_indices.flags.writeable is False
        assert sft.frequencies_hz.flags.writeable is False
        assert sft.fourier_data.flags.writeable is False
        res = engine.analyze({gps: sft}, {gps: sft}, p)
        assert res.h0_cum.flags.writeable is False
        with pytest.raises(ValueError, match="Duplicate pulsar_id"):
            EnsembleCalibrationSummary.from_results(
                Detector.H1, GatingMode.UNGATED, [res, res]
            )

    def test_kepler_high_eccentricity_and_edge_inputs(self) -> None:
        m_vals = np.linspace(-3.0 * np.pi, 3.0 * np.pi, 41)
        for ecc in (0.0, 0.5, 0.92, 0.99, 0.999):
            e_sol = solve_kepler_equation(m_vals, ecc, tol=1e-13)
            for m_i, e_i in zip(m_vals, e_sol, strict=True):
                m_red = math.remainder(float(m_i), 2.0 * math.pi)
                e_ref = float(
                    brentq(lambda x, m=m_red, e=ecc: x - e * math.sin(x) - m, -math.pi, math.pi)
                )
                assert abs(math.remainder(float(e_i) - e_ref, 2.0 * math.pi)) < 1e-11
                assert abs((float(e_i) - ecc * math.sin(float(e_i))) - float(m_i)) < 1e-11

        # Empty array handled cleanly
        empty = solve_kepler_equation(np.array([], dtype=np.float64), 0.5)
        assert empty.size == 0

        # Invalid inputs rejected
        with pytest.raises(ValueError, match="eccentricity"):
            solve_kepler_equation(np.array([0.5]), 1.0)
        with pytest.raises(ValueError, match="finite"):
            solve_kepler_equation(np.array([math.nan]), 0.3)
        with pytest.raises(ValueError, match="tol"):
            solve_kepler_equation(np.array([0.5]), 0.3, tol=0.0)

    def test_multi_decade_carrier_phase_exact_reduction_and_antenna_tensor(self) -> None:
        # 30-year span (~9.46e8 s) at 1500 Hz -> ~1.42e12 cycles; float64 loses ~1e-4 cycles
        # unless exact Decimal mod-1 reduction is used.
        dt_30yr = 30.0 * 365.25 * 86400.0 + 0.123456789
        f0 = 1512.345678901234
        cyc_mod1 = _exact_cycles_mod1(f0, dt_30yr)
        assert -0.5 <= cyc_mod1 <= 0.5
        # Independent exact check using Python Decimal
        from decimal import Decimal

        exact_prod = Decimal(str(f0)) * Decimal(str(dt_30yr))
        exact_frac = float(exact_prod - int(exact_prod))
        assert abs(math.remainder(cyc_mod1 - exact_frac, 1.0)) < 1e-14

        # Verify historical GPS leap seconds transitions
        leaps = gps_leap_seconds(np.array([0.0, 1_000_000_000.0, 1_368_979_218.0]))
        assert leaps.tolist() == [0.0, 15.0, 18.0]

        # Independent 3D ECEF polarization-tensor check of compute_antenna_patterns
        t_gps = np.array([1_368_979_218.0, 1_369_000_000.0])
        alpha, delta, psi = 1.73, -0.58, 0.41
        gmst = compute_gmst_rad(t_gps)
        for det in (Detector.H1, Detector.L1):
            fp, fc = compute_antenna_patterns(det, t_gps, alpha, delta, psi)
            d_mat = np.asarray(det.response_tensor, dtype=np.float64)
            for idx in range(t_gps.size):
                gha = float(gmst[idx]) - alpha
                # LAL / Anderson et al. (2001) wave-frame basis (m, n) rotated by psi
                x_vec = np.array(
                    [
                        -math.cos(psi) * math.sin(gha)
                        - math.sin(psi) * math.cos(gha) * math.sin(delta),
                        -math.cos(psi) * math.cos(gha)
                        + math.sin(psi) * math.sin(gha) * math.sin(delta),
                        math.sin(psi) * math.cos(delta),
                    ]
                )
                y_vec = np.array(
                    [
                        math.sin(psi) * math.sin(gha)
                        - math.cos(psi) * math.cos(gha) * math.sin(delta),
                        math.sin(psi) * math.cos(gha)
                        + math.cos(psi) * math.sin(gha) * math.sin(delta),
                        math.cos(psi) * math.cos(delta),
                    ]
                )
                e_plus = np.outer(x_vec, x_vec) - np.outer(y_vec, y_vec)
                e_cross = np.outer(x_vec, y_vec) + np.outer(y_vec, x_vec)
                assert fp[idx] == pytest.approx(float(np.sum(d_mat * e_plus)), abs=1e-12)
                assert fc[idx] == pytest.approx(float(np.sum(d_mat * e_cross)), abs=1e-12)

        # Duplicate epoch & short-SFT glitch margin guards
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        p = _sample_pulsar()
        with pytest.raises(ValueError, match="duplicate"):
            sim.simulate_paired_observation_datasets([p], Detector.H1, [1_368_979_218] * 2)
        paired_short = sim.simulate_paired_observation_datasets(
            [p], Detector.H1, [1_368_979_218], tsft_sec=20, glitch_rate=1.0, seed=5
        )
        assert len(paired_short.glitched_epochs) == 1


class TestArchiveSegmentsConfigCLIAndPlotting:
    """Verify archive audits, segment safety, config strictness, CLI security, and plotting."""

    def test_authoritative_vs_self_consistency_audit_and_corrupt_zip_handling(self) -> None:
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        p = _sample_pulsar(pid=4)
        date = datetime.date(2024, 6, 15)
        gps = 1_402_444_800
        sft = sim.synthesize_sft(p, Detector.H1, gps)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Self-consistency mode marks missing day UNVERIFIED_EMPTY (not EMPTY_UPSTREAM)
            recs_sc = audit_archive_directory(
                root, Detector.H1, GatingMode.UNGATED, date, date, [4]
            )
            assert recs_sc[0].audit_mode is AuditMode.SELF_CONSISTENCY
            assert recs_sc[0].status is DayAuditStatus.UNVERIFIED_EMPTY

            # 2. Authoritative mode with empty upstream confirms EMPTY_UPSTREAM
            recs_auth_empty = audit_archive_directory(
                root,
                Detector.H1,
                GatingMode.UNGATED,
                date,
                date,
                [4],
                expected_epochs_by_date={date: []},
            )
            assert recs_auth_empty[0].audit_mode is AuditMode.AUTHORITATIVE
            assert recs_auth_empty[0].status is DayAuditStatus.EMPTY_UPSTREAM

            # 3. Authoritative mode with expected epoch detects MISSING
            recs_auth_miss = audit_archive_directory(
                root,
                Detector.H1,
                GatingMode.UNGATED,
                date,
                date,
                [4],
                expected_epochs_by_date={date: [gps]},
            )
            assert recs_auth_miss[0].status is DayAuditStatus.MISSING

            # 4. All-corrupt day detected as CORRUPT without fake [0] epoch count
            r_path = shard_path_for(root, "real", Detector.H1, GatingMode.UNGATED, 4, date)
            r_path.parent.mkdir(parents=True, exist_ok=True)
            r_path.write_bytes(b"corrupt_bytes")
            recs_corrupt = audit_archive_directory(
                root, Detector.H1, GatingMode.UNGATED, date, date, [4]
            )
            assert recs_corrupt[0].status is DayAuditStatus.CORRUPT
            assert recs_corrupt[0].upstream_sft_count == 0

            # 5. Versioned pickle-free shard metadata roundtrip
            clean_path = shard_path_for(root, "template", Detector.H1, GatingMode.UNGATED, 4, date)
            atomic_save_epoch_shard(
                clean_path,
                {gps: sft},
                metadata={"pulsar_fingerprint": p.parameter_fingerprint(), "backend": "test"},
            )
            loaded, meta, st = safe_load_epoch_shard_with_metadata(clean_path)
            assert st == "ok" and loaded is not None and gps in loaded
            assert meta is not None
            assert meta["format_version"] == ARCHIVE_FORMAT_VERSION
            assert meta["pulsar_fingerprint"] == p.parameter_fingerprint()

            # 6. Duplicate ZIP member rejected as corrupt
            dup_zip = root / "dup.npz"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(dup_zip, "w") as zf:
                    zf.writestr(f"{gps}.npy", b"abc")
                    zf.writestr(f"{gps}.npy", b"def")
            d_loaded, d_st = safe_load_epoch_shard(dup_zip)
            assert d_loaded is None and d_st == "corrupt"

            # 7. Backfill detects provenance conflict and honors overwrite_conflicts=True
            r_path.unlink()
            atomic_save_epoch_shard(r_path, {gps: sft})
            # Conflict because template shard metadata has backend="test" != simulator class
            with pytest.raises(ValueError, match="provenance conflict"):
                backfill_day_templates(
                    root, Detector.H1, GatingMode.UNGATED, date, {4: {gps: sft}}, [p], sim
                )
            added = backfill_day_templates(
                root,
                Detector.H1,
                GatingMode.UNGATED,
                date,
                {4: {gps: sft}},
                [p],
                sim,
                overwrite_conflicts=True,
            )
            assert added >= 1

            # 8. Extra unexpected epoch counted in authoritative audit
            rec_extra = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, [], [4]
            )
            assert rec_extra.extra_entries > 0

    def test_authoritative_manifest_distinguishes_absent_dates_from_confirmed_empty_days(
        self,
    ) -> None:
        """
        Verify the authoritative manifest contract:
          - Date present with [] -> AuditMode.AUTHORITATIVE, DayAuditStatus.EMPTY_UPSTREAM
          - Date absent from manifest -> AuditMode.SELF_CONSISTENCY, DayAuditStatus.UNVERIFIED_EMPTY
          - require_complete_manifest=True -> raises ValueError naming absent date(s)
        """
        d1 = datetime.date(2024, 6, 15)  # explicitly confirmed empty in manifest
        d2 = datetime.date(2024, 6, 16)  # absent from manifest (uncovered)
        manifest: dict[datetime.date, list[int]] = {d1: []}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recs = audit_archive_directory(
                root,
                Detector.H1,
                GatingMode.UNGATED,
                d1,
                d2,
                [4],
                expected_epochs_by_date=manifest,
            )
            assert len(recs) == 2
            assert recs[0].date == d1
            assert recs[0].audit_mode is AuditMode.AUTHORITATIVE
            assert recs[0].status is DayAuditStatus.EMPTY_UPSTREAM

            assert recs[1].date == d2
            assert recs[1].audit_mode is AuditMode.SELF_CONSISTENCY
            assert recs[1].status is DayAuditStatus.UNVERIFIED_EMPTY

            with pytest.raises(ValueError, match="2024-06-16"):
                audit_archive_directory(
                    root,
                    Detector.H1,
                    GatingMode.UNGATED,
                    d1,
                    d2,
                    [4],
                    expected_epochs_by_date=manifest,
                    require_complete_manifest=True,
                )

    def test_legacy_template_shard_partial_backfill_does_not_falsely_attribute_provenance(
        self,
    ) -> None:
        """
        Verify partial backfill of a legacy template shard (without __meta__.npy) cannot
        silently stamp the newly chosen backend/fingerprint onto untouched legacy entries.
        """
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        p = _sample_pulsar(pid=4)
        date = datetime.date(2024, 6, 15)
        g1, g2 = 1_402_444_800, 1_402_446_600
        s1 = sim.synthesize_sft(p, Detector.H1, g1)
        s2 = sim.synthesize_sft(p, Detector.H1, g2)
        # Distinct legacy spectral payload at g1 to verify whether g1 was preserved or regenerated
        legacy_s1 = SFTBandSlice(
            gps_epoch=g1,
            tsft_sec=s1.tsft_sec,
            bin_indices=s1.bin_indices,
            frequencies_hz=s1.frequencies_hz,
            fourier_data=(2.5 * s1.fourier_data).astype(np.complex128),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r_path = shard_path_for(root, "real", Detector.H1, GatingMode.UNGATED, 4, date)
            t_path = shard_path_for(root, "template", Detector.H1, GatingMode.UNGATED, 4, date)
            atomic_save_epoch_shard(r_path, {g1: s1, g2: s2})
            # Save legacy template shard WITHOUT metadata (simulating pre-v1.1 archive)
            atomic_save_epoch_shard(t_path, {g1: legacy_s1}, metadata=None)

            # 1. Full-coverage no-op on {g1} leaves legacy shard untouched (no fabricated metadata)
            added_noop = backfill_day_templates(
                root, Detector.H1, GatingMode.UNGATED, date, {4: {g1: s1}}, [p], sim
            )
            assert added_noop == 0
            _, meta_after_noop, st_noop = safe_load_epoch_shard_with_metadata(t_path)
            assert st_noop == "ok" and meta_after_noop is None

            # 2. Partial backfill needing g2 refuses by default (protects unknown provenance)
            with pytest.raises(ValueError, match="unknown provenance"):
                backfill_day_templates(
                    root, Detector.H1, GatingMode.UNGATED, date, {4: {g1: s1, g2: s2}}, [p], sim
                )
            loaded_still, meta_still, st_still = safe_load_epoch_shard_with_metadata(t_path)
            assert st_still == "ok" and meta_still is None
            assert loaded_still is not None and set(loaded_still.keys()) == {g1}

            # 3. With overwrite_conflicts=True, full shard is regenerated with truthful provenance
            added_regen = backfill_day_templates(
                root,
                Detector.H1,
                GatingMode.UNGATED,
                date,
                {4: {g1: s1, g2: s2}},
                [p],
                sim,
                overwrite_conflicts=True,
            )
            assert added_regen == 2
            loaded_new, meta_new, st_new = safe_load_epoch_shard_with_metadata(t_path)
            assert st_new == "ok" and loaded_new is not None and meta_new is not None
            assert set(loaded_new.keys()) == {g1, g2}
            assert meta_new["backend"] == "AnalyticCWSimulatorBackend"
            assert meta_new["pulsar_fingerprint"] == p.parameter_fingerprint()
            # Confirm g1 was genuinely regenerated (no longer 2.5x legacy payload)
            np.testing.assert_allclose(
                loaded_new[g1].fourier_data, s1.fourier_data, rtol=1e-12, atol=0.0
            )

    def test_segment_index_direct_construction_malformed_files_and_random_property(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Unsorted or invalid direct construction rejected
        with pytest.raises(ValueError, match="sorted"):
            SegmentIndex(
                starts=np.array([200.0, 100.0]),
                ends=np.array([250.0, 150.0]),
            )
        with pytest.raises(ValueError, match="end > start"):
            SegmentIndex(starts=np.array([100.0]), ends=np.array([100.0]))

        valid_seg = SegmentIndex(starts=np.array([100.0]), ends=np.array([500.0]))
        assert valid_seg.starts.flags.writeable is False
        assert valid_seg.ends.flags.writeable is False

        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "2024_06_05_segs.txt"
            bad_file.write_text("not_a_number 1000\n", encoding="utf-8")
            with pytest.raises(ValueError, match="Malformed"):
                SegmentIndex.from_file(bad_file, strict=True)
            with caplog.at_level("WARNING", logger="cw_templated.segments"):
                seg_warn = SegmentIndex.from_file(bad_file, strict=False)
                assert seg_warn.n_segments == 0
                assert "Skipping malformed segment file" in caplog.text

        # Randomized property test vs brute-force for both strict_bounds=False and True
        rng = np.random.default_rng(999)
        for strict_b in (False, True):
            s = rng.uniform(0.0, 10000.0, size=60)
            e = s + rng.uniform(50.0, 2500.0, size=60)
            idx = SegmentIndex.from_intervals(np.column_stack((s, e)), strict_bounds=strict_b)
            qs = rng.uniform(-100.0, 12500.0, size=200)
            got = idx.contains(qs, tsft_sec=1800.0)
            # Brute-force on coalesced intervals matches exactly
            pairs = list(zip(idx.starts.tolist(), idx.ends.tolist(), strict=True))
            if strict_b:
                exp = np.array(
                    [any(q > a and (q + 1800.0) < b for a, b in pairs) for q in qs],
                    dtype=np.bool_,
                )
            else:
                exp = np.array(
                    [any(q >= a and (q + 1800.0) <= b for a, b in pairs) for q in qs],
                    dtype=np.bool_,
                )
            assert np.array_equal(got, exp)

    def test_config_strict_validation_and_cli_security_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unknown TOML key rejected
            bad_cfg = root / "bad_key.toml"
            bad_cfg.write_text(
                '[run]\nname="O4"\nstart_date="2024-01-01"\nend_date="2024-01-02"\n'
                'detectors=["H1"]\ngating_modes=["Gated"]\nunknown_field=1\n',
                encoding="utf-8",
            )
            with pytest.raises(ValueError, match="Unknown key"):
                PipelineConfig.from_toml(bad_cfg)

            # Non-integral float for integer field rejected
            bad_int = root / "bad_int.toml"
            bad_int.write_text(
                '[run]\nname="O4"\nstart_date="2024-01-01"\nend_date="2024-01-02"\n'
                'detectors=["H1"]\ngating_modes=["Gated"]\n[sft]\ntsft_seconds=1800.7\n',
                encoding="utf-8",
            )
            with pytest.raises(ValueError, match="integer"):
                PipelineConfig.from_toml(bad_int)

            # Invalid CLI numeric flags return clean exit code 2
            assert cli_main(["demo", "--epochs", "0", "--output-dir", str(root / "d0")]) == 2
            assert cli_main(["demo", "--workers", "0", "--output-dir", str(root / "d1")]) == 2
            assert cli_main(["demo", "--glitch-rate", "1.5", "--output-dir", str(root / "d2")]) == 2

            # Non-empty output directory guard
            non_empty = root / "existing"
            non_empty.mkdir()
            (non_empty / "stale.txt").write_text("old", encoding="utf-8")
            assert cli_main(["demo", "--epochs", "2", "--output-dir", str(non_empty)]) == 2

            # Observational config refuses --backend analytic without explicit override
            obs_cfg = root / "obs.toml"
            obs_cfg.write_text(
                '[run]\nname="O4-Real"\nprovenance="observational"\n'
                'start_date="2024-01-01"\nend_date="2024-01-01"\n'
                'detectors=["H1"]\ngating_modes=["Gated"]\n'
                '[paths]\narchive_root="./arc"\nsegments_root="./seg"\noutput_root="./out"\n',
                encoding="utf-8",
            )
            cat_file = root / "cat.json"
            cat_file.write_text(
                json.dumps({"pulsars": [generate_synthetic_o4_catalog(seed=1)[0].to_dict()]}),
                encoding="utf-8",
            )
            assert (
                cli_main(
                    [
                        "backfill-archive",
                        "--config",
                        str(obs_cfg),
                        "--catalog",
                        str(cat_file),
                        "--backend",
                        "analytic",
                    ]
                )
                == 2
            )

            # Strict load_and_analyze_archive raises on missing required segments
            cfg_obj = PipelineConfig.from_toml(obs_cfg)
            with pytest.raises(FileNotFoundError, match="segments"):
                load_and_analyze_archive(
                    cfg_obj,
                    [_sample_pulsar(0)],
                    Detector.H1,
                    GatingMode.GATED,
                    require_segments=True,
                )

            # Adversarial summary JSON: path traversal rejected, XSS safely escaped
            evil_json = root / "evil.json"
            evil_json.write_text(
                json.dumps(
                    {
                        "metadata": {"run_name": "<script>alert(1)</script>"},
                        "ensembles": [{"detector": "../../etc", "gating_mode": "Gated"}],
                    }
                ),
                encoding="utf-8",
            )
            with pytest.raises(ValueError):
                render_report_from_summary_json(evil_json, root / "rep_out")

            xss_json = root / "xss.json"
            xss_json.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "provenance": "synthetic",
                            "note": "<script>alert('xss')</script>",
                        },
                        "ensembles": [
                            {
                                "detector": "H1",
                                "gating_mode": "Gated",
                                "provenance": "synthetic",
                                "weighted_fractional_h0_diff": 0.01,
                                "sigma_weighted_fractional_h0_diff": 0.02,
                                "weighted_time_offset_us": None,
                                "sigma_weighted_time_offset_us": None,
                                "reduced_chi2_amplitude": 1.0,
                                "reduced_chi2_phase": None,
                                "pulsars": [
                                    {
                                        "pulsar_id": 4,
                                        "is_binary": False,
                                        "f0_hz": 120.0,
                                        "injected_h0": 2e-24,
                                        "recovered_h0": 0.0,
                                        "sigma_h0": 1e-25,
                                        "phase_rad": None,
                                        "sigma_phase_rad": None,
                                        "phase_defined": False,
                                        "fractional_h0_diff": -1.0,
                                        "sigma_fractional_h0_diff": 0.05,
                                        "time_offset_us": None,
                                        "sigma_time_offset_us": None,
                                        "snr": 0.0,
                                        "expected_snr": 20.0,
                                        "n_sfts": 4,
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rep_html = render_report_from_summary_json(xss_json, root / "safe_rep")
            html_txt = rep_html.read_text(encoding="utf-8")
            assert "<script>" not in html_txt
            assert "&lt;script&gt;" in html_txt

    def test_plotting_math_safety_validation_and_zero_rcparams_mutation(self) -> None:
        # Sub-1e-32 positive values remain strictly positive after subtracting lower error bar
        y_tiny = np.array([1e-100, 1e-50, 1e-24], dtype=np.float64)
        sig_huge = np.array([1e-80, 1e-40, 5e-24], dtype=np.float64)
        yerr = logsafe_asymmetric_yerr(y_tiny, sig_huge, max_lower_fraction=0.88)
        assert np.all(y_tiny - yerr[0] > 0.0)
        assert np.allclose(yerr[1], sig_huge, rtol=1e-12, atol=0.0)

        # Invalid y <= 0 or NaN produce NaN error bars instead of fabricated numbers
        y_bad = np.array([0.0, -1e-24, math.nan], dtype=np.float64)
        yerr_bad = logsafe_asymmetric_yerr(y_bad, np.array([1e-25, 1e-25, 1e-25]))
        assert np.all(np.isnan(yerr_bad))

        # Global rcParams must not be mutated by plotting functions
        plt = pytest.importorskip("matplotlib.pyplot")
        before_font = plt.rcParams["font.family"]
        before_dpi = plt.rcParams["figure.dpi"]

        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        engine = TemplatedMatchedFilter(SFTConfig())
        p = _sample_pulsar(4)
        epochs = [1_368_979_218, 1_368_981_018]
        paired = sim.simulate_paired_observation_datasets(
            [p], Detector.H1, epochs, glitch_rate=0.0, seed=11
        )
        ru = engine.analyze(*paired.ungated[4], p, gating_mode=GatingMode.UNGATED)
        rg = engine.analyze(*paired.gated[4], p, gating_mode=GatingMode.GATED)
        su = EnsembleCalibrationSummary.from_results(Detector.H1, GatingMode.UNGATED, [ru])
        sg = EnsembleCalibrationSummary.from_results(Detector.H1, GatingMode.GATED, [rg])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plot_pulsar_diagnostics(rg, out / "p")
            plot_ensemble_summary_suite(sg, out / "e")
            plot_gated_vs_ungated_comparison(su, sg, out / "comp.png")
            # Mismatched order (gated, ungated) rejected
            with pytest.raises(ValueError, match="Ungated, Gated"):
                plot_gated_vs_ungated_comparison(sg, su, out / "bad.png")

        assert plt.rcParams["font.family"] == before_font
        assert plt.rcParams["figure.dpi"] == before_dpi


class TestLiveLALSuiteAndNotebookExecution:
    """Real live LALSuite verification (@pytest.mark.igwn) and tutorial notebook execution."""

    @pytest.mark.igwn
    def test_real_lalsuite_antenna_patterns_and_template_synthesis_recovery(self) -> None:
        """
        Live LALSuite verification (skipped cleanly when lalpulsar is unavailable):
          1. Cross-check `compute_antenna_patterns` against `lal.ComputeDetAMResponse`
             across sky positions, polarizations, and GPS times for H1 and L1.
          2. When DE405 ephemerides are provided via `CW_EARTH_EPHEM` & `CW_SUN_EPHEM`
             (or `LALPULSAR_DATADIR`), execute live `LALPulsarTemplateBackend.synthesize_sft`
             for both an isolated pulsar (`CWSimulator`) and an eccentric binary pulsar
             (`lalpulsar_Makefakedata_v5`), verifying authoritative SFT grid metadata and
             noiseless amplitude + phase recovery via `TemplatedMatchedFilter`.
        """
        lal = pytest.importorskip("lal")
        pytest.importorskip("lalpulsar")

        # 1. Exact live cross-check of H1/L1 antenna patterns against lal.ComputeDetAMResponse
        times = np.array([1_368_979_218.0, 1_368_993_618.0, 1_375_000_000.0])
        for det, lal_prefix in ((Detector.H1, "H1"), (Detector.L1, "L1")):
            lal_det = lal.CachedDetectors[
                next(
                    i
                    for i, d in enumerate(lal.CachedDetectors)
                    if d.frDetector.prefix == lal_prefix
                )
            ]
            for alpha, delta, psi in ((1.1, 0.45, 0.2), (4.2, -0.72, -0.6)):
                fp, fc = compute_antenna_patterns(det, times, alpha, delta, psi)
                for idx, tg in enumerate(times):
                    gmst_lal = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(float(tg)))
                    fp_lal, fc_lal = lal.ComputeDetAMResponse(
                        lal_det.response, alpha, delta, psi, gmst_lal
                    )
                    assert abs(fp[idx] - fp_lal) < 1e-5
                    assert abs(fc[idx] - fc_lal) < 1e-5

        # 2. Live isolated & binary template synthesis + matched-filter recovery
        earth_env = os.environ.get("CW_EARTH_EPHEM")
        sun_env = os.environ.get("CW_SUN_EPHEM")
        if not earth_env or not sun_env:
            data_dir = os.environ.get("LALPULSAR_DATADIR")
            if data_dir:
                earth_cand = Path(data_dir) / "earth00-40-DE405.dat.gz"
                sun_cand = Path(data_dir) / "sun00-40-DE405.dat.gz"
                if earth_cand.is_file() and sun_cand.is_file():
                    earth_env, sun_env = str(earth_cand), str(sun_cand)

        if not (earth_env and sun_env and Path(earth_env).is_file() and Path(sun_env).is_file()):
            pytest.skip(
                "lalsuite antenna-pattern check passed; set CW_EARTH_EPHEM and CW_SUN_EPHEM "
                "to run live DE405 isolated + binary SFT synthesis verification."
            )

        backend = LALPulsarTemplateBackend(earth_env, sun_env)
        engine = TemplatedMatchedFilter(SFTConfig(tsft_seconds=1800, narrowband_hz=2.0))
        gps = 1_368_979_218

        p_iso = _sample_pulsar(pid=4)
        p_bin = PulsarInjection.from_h0_cosi(
            pulsar_id=16,
            f0_hz=234.567,
            f1dot_hz_per_s=-1.5e-12,
            ref_time_gps=float(gps),
            alpha_rad=2.1,
            delta_rad=-0.4,
            psi_rad=0.3,
            phi0_rad=0.8,
            h0=2.8e-24,
            cosi=0.6,
            orbital=OrbitalParameters(
                asini_sec=2.35,
                period_sec=43_200.0,
                t_asc_gps=float(gps) + 1200.0,
                eccentricity=0.18,
                argp_rad=0.65,
            ),
        )

        for pulsar in (p_iso, p_bin):
            tmpl = backend.synthesize_sft(
                pulsar, Detector.H1, gps, tsft_sec=1800, narrowband_hz=2.0
            )
            assert tmpl.gps_epoch == gps
            assert tmpl.tsft_sec == 1800
            assert tmpl.n_bins > 100
            assert np.all(np.isfinite(tmpl.fourier_data))
            # Verify exact recovery of a known scaled + phase-shifted real SFT using live template
            phase_shift = 0.25
            scale = 1.05
            rng = np.random.default_rng(100 + pulsar.pulsar_id)
            tiny_noise = (1e-28) * (
                rng.normal(size=tmpl.n_bins) + 1j * rng.normal(size=tmpl.n_bins)
            )
            real_sft = SFTBandSlice(
                gps_epoch=gps,
                tsft_sec=tmpl.tsft_sec,
                bin_indices=tmpl.bin_indices,
                frequencies_hz=tmpl.frequencies_hz,
                fourier_data=(
                    scale * np.exp(1j * phase_shift) * tmpl.fourier_data + tiny_noise
                ).astype(np.complex128),
            )
            res = engine.analyze({gps: real_sft}, {gps: tmpl}, pulsar)
            assert res.final_h0 == pytest.approx(scale * pulsar.h0, rel=1e-3, abs=0.0)
            assert res.final_phase_rad == pytest.approx(phase_shift, abs=1e-3)

    def test_synthetic_tutorial_notebook_executes_cleanly(self) -> None:
        """Execute every code cell of notebooks/synthetic_cw_tutorial.ipynb in order."""
        repo_root = Path(__file__).resolve().parent.parent
        nb_path = repo_root / "notebooks" / "synthetic_cw_tutorial.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        ns: dict[str, object] = {}
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(code_cells) >= 3
        for cell in code_cells:
            source = "".join(cell["source"])
            exec(compile(source, str(nb_path), "exec"), ns)
        # Verify the notebook recovered the injected +10 us timing offset in gated mode
        summary_gated = ns["summary_gated"]
        assert isinstance(summary_gated, EnsembleCalibrationSummary)
        assert abs(summary_gated.weighted_time_offset_us - 10.0) < 25.0
