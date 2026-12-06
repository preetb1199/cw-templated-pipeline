"""
Comprehensive tests for O(N log M) SegmentIndex, atomic shard archiving, backfill,
serial vs. parallel equivalence, catalog/config I/O, full CLI workflows, HTML/TSV/CSV/JSON
reporting, plotting, optional LALSuite integration, and repository privacy sanitization.
"""

from __future__ import annotations

import datetime
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from cw_templated import __version__
from cw_templated.cli import main as cli_main
from cw_templated.config import PipelineConfig, SFTConfig
from cw_templated.models import (
    Detector,
    GatingMode,
    OrbitalParameters,
    load_pulsar_catalog,
    save_pulsar_catalog_json,
)
from cw_templated.pipeline import (
    DayAuditStatus,
    atomic_save_epoch_shard,
    audit_archive_day,
    backfill_day_templates,
    run_ensemble_analysis,
    safe_load_epoch_shard,
    shard_path_for,
    slice_narrowband_spectrum,
)
from cw_templated.plotting import (
    gps_to_utc_datetimes,
    plot_ensemble_summary_suite,
    plot_gated_vs_ungated_comparison,
    plot_pulsar_diagnostics,
)
from cw_templated.segments import SegmentIndex
from cw_templated.templates import (
    AnalyticCWSimulatorBackend,
    LALPulsarTemplateBackend,
    generate_synthetic_o4_catalog,
)


class TestSegmentIndex:
    """Verify O(N log M) interval coalescing, boundaries, and directory/file loading."""

    def test_matches_bruteforce_reference_and_coalesces_overlaps(self) -> None:
        raw_intervals = np.array(
            [
                [0.0, 0.0],
                [np.nan, 12_000.0],
                [10_000.0, 15_000.0],
                [14_000.0, 20_000.0],
                [25_000.0, 26_500.0],
                [30_000.0, 38_000.0],
            ],
            dtype=np.float64,
        )
        idx = SegmentIndex.from_intervals(raw_intervals, strict_bounds=True)
        assert idx.n_segments == 3
        assert idx.total_livetime_sec == pytest.approx(10_000.0 + 1_500.0 + 8_000.0)
        assert idx.to_intervals().shape == (3, 2)

        rng = np.random.default_rng(2026)
        queries = rng.uniform(8_000.0, 40_000.0, size=500)
        fast_mask = idx.contains(queries, tsft_sec=1800.0)

        coalesced = [(10_000.0, 20_000.0), (25_000.0, 26_500.0), (30_000.0, 38_000.0)]
        brute_mask = np.array(
            [any((q > s and (q + 1800.0) < e) for s, e in coalesced) for q in queries],
            dtype=bool,
        )
        np.testing.assert_array_equal(fast_mask, brute_mask)

    def test_boundary_conditions_inclusive_vs_strict_and_file_loading(self) -> None:
        # Abutting intervals coalesce when strict_bounds=False, stay separate when True
        seg_inc = SegmentIndex.from_intervals(
            [(1000.0, 3000.0), (3000.0, 6000.0)], strict_bounds=False
        )
        assert seg_inc.n_segments == 1
        assert bool(seg_inc.contains(1000.0, tsft_sec=1800.0)) is True
        assert bool(seg_inc.contains(4200.0, tsft_sec=1800.0)) is True
        assert bool(seg_inc.contains(4201.0, tsft_sec=1800.0)) is False

        seg_strict = SegmentIndex.from_intervals(
            [(1000.0, 3000.0), (3000.0, 6000.0)], strict_bounds=True
        )
        assert seg_strict.n_segments == 2
        assert bool(seg_strict.contains(1000.0, tsft_sec=1800.0)) is False
        assert bool(seg_strict.contains(1001.0, tsft_sec=1800.0)) is True

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "2024_05_28_segs.txt").write_text("5000 9000\n", encoding="utf-8")
            (root / "2024_06_01_segs.txt").write_text("10000 15000\n", encoding="utf-8")
            (root / "2024_06_05_segs.txt").write_text("20000 25000\n", encoding="utf-8")
            (root / "empty.txt").write_text("", encoding="utf-8")

            single = SegmentIndex.from_file(root / "2024_06_01_segs.txt")
            assert single.n_segments == 1

            # +/- 1-day boundary margin preserves midnight-crossing segments from 2024-06-01
            # while excluding older files such as 2024-05-28.
            filtered = SegmentIndex.from_directory(
                root,
                start_date=datetime.date(2024, 6, 2),
                end_date=datetime.date(2024, 6, 10),
            )
            assert filtered.n_segments == 2
            assert filtered.starts[0] == pytest.approx(10_000.0)
            assert filtered.starts[1] == pytest.approx(20_000.0)


class TestArchiveAndParallelPipeline:
    """Verify atomic .npz shard persistence, corruption, backfill, and parallel equivalence."""

    def test_audit_and_idempotent_backfill_state_machine(self) -> None:
        pulsars = generate_synthetic_o4_catalog(seed=11)[:2]
        pids = [p.pulsar_id for p in pulsars]
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        date = datetime.date(2024, 6, 15)
        epochs_all = [1_402_444_800, 1_402_446_600, 1_402_448_400]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Initially MISSING
            rec0 = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, epochs_all, pids
            )
            assert rec0.status == DayAuditStatus.MISSING
            assert rec0.missing_real_entries == 6

            # 2. Backfill first 2 epochs -> PARTIAL
            partial_input = {
                p.pulsar_id: {g: sim.synthesize_sft(p, Detector.H1, g) for g in epochs_all[:2]}
                for p in pulsars
            }
            added_1 = backfill_day_templates(
                root, Detector.H1, GatingMode.UNGATED, date, partial_input, pulsars, sim, fsync=True
            )
            assert added_1 == 8

            rec1 = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, epochs_all, pids
            )
            assert rec1.status == DayAuditStatus.PARTIAL
            assert rec1.missing_real_entries == 2

            # 3. Top up all 3 epochs -> COMPLETE
            full_input = {
                p.pulsar_id: {g: sim.synthesize_sft(p, Detector.H1, g) for g in epochs_all}
                for p in pulsars
            }
            added_2 = backfill_day_templates(
                root, Detector.H1, GatingMode.UNGATED, date, full_input, pulsars, sim
            )
            assert added_2 == 4

            rec2 = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, epochs_all, pids
            )
            assert rec2.status == DayAuditStatus.COMPLETE

            # 4. Re-running backfill on complete day is idempotent (zero-op)
            added_3 = backfill_day_templates(
                root, Detector.H1, GatingMode.UNGATED, date, full_input, pulsars, sim
            )
            assert added_3 == 0

            # 5. Corrupt shard detection
            bad_shard = shard_path_for(
                root, "real", Detector.H1, GatingMode.UNGATED, pulsars[0].pulsar_id, date
            )
            bad_shard.write_bytes(b"not-a-valid-npz-archive")
            rec_corrupt = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, epochs_all, pids
            )
            assert rec_corrupt.status == DayAuditStatus.CORRUPT
            assert rec_corrupt.corrupt_shards >= 1

    def test_atomic_shard_roundtrip_and_interrupted_write_cleanup(self) -> None:
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        p = generate_synthetic_o4_catalog(seed=19)[0]
        g = 1_368_979_218
        slc = sim.synthesize_sft(p, Detector.H1, g)

        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "shard.npz"
            atomic_save_epoch_shard(shard, {g: slc}, fsync=True)
            loaded, status = safe_load_epoch_shard(shard)
            assert status == "ok" and loaded is not None
            np.testing.assert_allclose(
                loaded[g].fourier_data, slc.fourier_data, rtol=1e-14, atol=0.0
            )
            np.testing.assert_array_equal(loaded[g].bin_indices, slc.bin_indices)

            # Bad shape must fail without leaving orphaned .tmp.npz files behind
            with pytest.raises(ValueError, match="expected \\(N, 4\\)"):
                atomic_save_epoch_shard(shard, {g: np.zeros((5, 2), dtype=np.float64)})
            assert list(Path(tmp).glob("*.tmp.npz")) == []
            # Previous valid shard remains intact
            loaded2, status2 = safe_load_epoch_shard(shard)
            assert status2 == "ok" and loaded2 is not None

    def test_serial_vs_parallel_equivalence_and_determinism(self) -> None:
        catalog = generate_synthetic_o4_catalog(seed=101)[:4]
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        epochs = [1_368_979_218 + k * 7200 for k in range(10)]
        ds1 = sim.simulate_observation_dataset(catalog, Detector.H1, epochs, seed=101)
        ds2 = sim.simulate_observation_dataset(catalog, Detector.H1, epochs, seed=101)

        s_serial = run_ensemble_analysis(ds1, catalog, workers=1)
        s_parallel = run_ensemble_analysis(ds2, catalog, workers=2)
        assert s_serial.weighted_fractional_diff == pytest.approx(
            s_parallel.weighted_fractional_diff, rel=1e-14
        )
        assert s_serial.weighted_time_offset_us == pytest.approx(
            s_parallel.weighted_time_offset_us, rel=1e-14
        )
        for r1, r2 in zip(s_serial.results, s_parallel.results, strict=True):
            assert r1.final_h0 == pytest.approx(r2.final_h0, rel=1e-14, abs=0.0)
            assert r1.final_phase_rad == pytest.approx(r2.final_phase_rad, rel=1e-14)

    def test_slice_narrowband_spectrum_handles_arange_overshoot(self) -> None:
        p = generate_synthetic_o4_catalog(seed=5)[0]
        tsft = 1800.0
        df = 1.0 / tsft
        freqs = np.arange(p.f0_hz - 2.0, p.f0_hz + 2.0 + df, df)
        data = np.ones(freqs.size - 1, dtype=np.complex128)  # 1-bin overshoot in freqs
        slc = slice_narrowband_spectrum(freqs, data, int(p.ref_time_gps), p, tsft_sec=tsft)
        assert slc.n_bins > 3000
        assert slc.frequencies_hz[0] <= p.f0_hz <= slc.frequencies_hz[-1]


class TestCatalogConfigReportingAndCLI:
    """Verify catalog I/O, config validation, CLI workflows, plotting, and portal portability."""

    def test_catalog_json_and_cfg_roundtrip_and_config_validation(self) -> None:
        catalog = generate_synthetic_o4_catalog(seed=12)[:3]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            j_path = save_pulsar_catalog_json(catalog, root / "cat.json")
            reloaded = load_pulsar_catalog(j_path)
            assert len(reloaded) == 3
            assert reloaded[0].f0_hz == pytest.approx(catalog[0].f0_hz)

            # Also verify LALSuite-style .cfg directory loading
            cfg_dir = root / "cfgs"
            cfg_dir.mkdir()
            (cfg_dir / "Pulsar07.cfg").write_text(
                "Freq = 120.5\nf1dot = -1e-11\nrefTime = 1368979218\n"
                "Alpha = 1.0\nDelta = 0.2\npsi = 0.1\nphi0 = 0.3\n"
                "aPlus = 2e-24\naCross = 1e-24\n",
                encoding="utf-8",
            )
            cfg_loaded = load_pulsar_catalog(cfg_dir)
            assert len(cfg_loaded) == 1 and cfg_loaded[0].pulsar_id == 7

        with pytest.raises(ValueError, match="sideband_ddof"):
            SFTConfig(sideband_ddof=2)
        with pytest.raises(ValueError, match="eccentricity|Eccentricity"):
            OrbitalParameters(period_sec=1000.0, asini_sec=1.0, t_asc_gps=0.0, eccentricity=1.0)
        with pytest.raises(ValueError, match="end_date"):
            PipelineConfig(
                run_name="bad",
                start_date=datetime.date(2025, 1, 2),
                end_date=datetime.date(2025, 1, 1),
                detectors=(Detector.H1,),
                gating_modes=(GatingMode.UNGATED,),
                workers=1,
                sft=SFTConfig(),
                paths=PipelineConfig.default().paths,
            )

    def test_end_to_end_cli_archive_workflow_and_movable_html_report(self) -> None:
        """Exercise simulate -> audit -> backfill -> analyze -> report -> benchmark -> demo."""
        repo_root = Path(__file__).resolve().parent.parent
        cfg_file = repo_root / "configs" / "example_pipeline.toml"
        assert cli_main(["validate-config", "--config", str(cfg_file)]) == 0

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "sim_ws"
            # 1. Synthesize standalone archive on disk (3 pulsars for fast CI runtime)
            small_cat = save_pulsar_catalog_json(
                generate_synthetic_o4_catalog(seed=42)[:3], root / "small_cat.json"
            )
            rc_sim = cli_main(
                [
                    "simulate",
                    "--output-dir",
                    str(ws),
                    "--epochs",
                    "8",
                    "--detectors",
                    "H1",
                    "--catalog",
                    str(small_cat),
                ]
            )
            assert rc_sim == 0
            ws_cfg = ws / "pipeline.toml"
            ws_cat = ws / "catalog.json"

            # 2. Audit complete archive -> exit code 0
            assert (
                cli_main(
                    [
                        "audit-archive",
                        "--config",
                        str(ws_cfg),
                        "--catalog",
                        str(ws_cat),
                        "--json-out",
                        str(ws / "audit.json"),
                    ]
                )
                == 0
            )
            assert (ws / "audit.json").is_file()

            # 3. Delete one template shard -> audit returns 2 -> backfill restores it -> exit 0
            tmpl_shards = list((ws / "prepared_archive" / "template").rglob("*.npz"))
            assert len(tmpl_shards) > 0
            tmpl_shards[0].unlink()
            assert (
                cli_main(["audit-archive", "--config", str(ws_cfg), "--catalog", str(ws_cat)]) == 2
            )
            assert (
                cli_main(["backfill-archive", "--config", str(ws_cfg), "--catalog", str(ws_cat)])
                == 0
            )
            assert (
                cli_main(["audit-archive", "--config", str(ws_cfg), "--catalog", str(ws_cat)]) == 0
            )

            # 4. Analyze prepared archive -> generates HTML, JSON, TSV, CSV, PNG
            rep_dir = root / "analysis_report"
            assert (
                cli_main(
                    [
                        "analyze",
                        "--config",
                        str(ws_cfg),
                        "--catalog",
                        str(ws_cat),
                        "--output-dir",
                        str(rep_dir),
                        "--synthetic-label",
                    ]
                )
                == 0
            )
            assert (rep_dir / "index.html").is_file()
            summary_json = rep_dir / "calibration_summary.json"
            assert summary_json.is_file()
            parsed = json.loads(summary_json.read_text(encoding="utf-8"))
            assert parsed["metadata"]["pipeline_version"] == __version__

            # Verify moving output directory preserves all relative HTML links
            moved_dir = root / "moved_report"
            shutil.move(str(rep_dir), str(moved_dir))
            html_text = (moved_dir / "index.html").read_text(encoding="utf-8")
            assert "SYNTHETIC" in html_text
            assert "tables/H1_Ungated_table.tsv" in html_text
            assert (moved_dir / "tables" / "H1_Ungated_table.tsv").is_file()
            assert (moved_dir / "tables" / "H1_Ungated_table.csv").is_file()

            # 5. Regenerate report from JSON
            regen_dir = root / "regen_report"
            assert (
                cli_main(
                    [
                        "report",
                        "--summary-json",
                        str(moved_dir / "calibration_summary.json"),
                        "--output-dir",
                        str(regen_dir),
                    ]
                )
                == 0
            )
            assert (regen_dir / "index.html").is_file()

            # 6. Quick benchmark execution
            bm_dir = root / "bench_out"
            assert cli_main(["benchmark", "--output-dir", str(bm_dir), "--quick"]) == 0
            assert (bm_dir / "benchmark_results.json").is_file()
            assert (bm_dir / "benchmark_summary.md").is_file()

            # 7. Headless demo
            demo_dir = root / "demo_out"
            assert (
                cli_main(
                    [
                        "demo",
                        "--output-dir",
                        str(demo_dir),
                        "--epochs",
                        "8",
                        "--workers",
                        "1",
                        "--no-plots",
                    ]
                )
                == 0
            )
            assert (demo_dir / "index.html").is_file()

    def test_plotting_suite_generates_png_and_svg_cleanly(self) -> None:
        pytest.importorskip("matplotlib")
        catalog = generate_synthetic_o4_catalog(seed=13)[:3]
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        epochs = [1_368_979_218 + k * 7200 for k in range(12)]
        paired = sim.simulate_paired_observation_datasets(
            catalog, Detector.H1, epochs, glitch_rate=0.25, seed=13
        )
        sum_u = run_ensemble_analysis(paired.ungated, catalog, gating_mode=GatingMode.UNGATED)
        sum_g = run_ensemble_analysis(paired.gated, catalog, gating_mode=GatingMode.GATED)
        utcs = gps_to_utc_datetimes(sum_g.results[0].gps_epochs)
        assert len(utcs) == 12

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            p_diag = plot_pulsar_diagnostics(sum_g.results[0], out / "p", save_svg=True)
            assert set(p_diag.keys()) == {"snr", "quadrature", "strain", "phase_deg"}
            for path in p_diag.values():
                assert path.is_file() and path.stat().st_size > 1000
                assert path.with_suffix(".svg").is_file()

            ens_figs = plot_ensemble_summary_suite(sum_g, out / "ens", save_svg=True)
            assert ens_figs["ensemble_overview"].is_file()
            comp = plot_gated_vs_ungated_comparison(sum_u, sum_g, out / "comp.png", save_svg=True)
            assert comp.is_file() and comp.with_suffix(".svg").is_file()


class TestLALSuiteIntegrationAndMocking:
    """Verify LALPulsarTemplateBackend contract via mock and optional real LALSuite check."""

    def test_lalsuite_isolated_dispatch_with_mocked_simulator(self) -> None:
        pulsar = generate_synthetic_o4_catalog(seed=3)[0]
        backend = LALPulsarTemplateBackend("/tmp/earth.dat.gz", "/tmp/sun.dat.gz")

        tsft = 1800
        full_freq = int(pulsar.f0_hz + 2.0)
        n_bins = full_freq * tsft
        fake_sft = SimpleNamespace(
            data=SimpleNamespace(data=np.ones(n_bins, dtype=np.complex128) * 1e-24)
        )

        class _FakeCWSimulator:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            def get_sfts(self, *args: object, **kwargs: object) -> list[tuple[object, int, int]]:
                return [(fake_sft, 0, 1)]

        fake_mod = SimpleNamespace(CWSimulator=_FakeCWSimulator)
        fake_pkg = SimpleNamespace(simulateCW=fake_mod)
        with patch.dict(
            "sys.modules", {"lalpulsar": fake_pkg, "lalpulsar.simulateCW": fake_mod}
        ):
            slc = backend.synthesize_sft(
                pulsar, Detector.H1, int(pulsar.ref_time_gps), tsft_sec=tsft
            )
            assert slc.n_bins > 3000
            assert slc.gps_epoch == int(pulsar.ref_time_gps)

    @pytest.mark.igwn
    def test_optional_real_lalsuite_import_when_available(self) -> None:
        lalpulsar = pytest.importorskip("lalpulsar")
        assert hasattr(lalpulsar, "LoadSFTs")


class TestRepositorySanitization:
    """Enforce zero proprietary datasets, cluster paths, or credentials in the repository."""

    def test_repository_contains_no_cluster_paths_or_raw_datasets(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        # Assemble forbidden tokens dynamically so this test file itself stays clean
        forbidden_substrings = (
            "/home/" + "preet",
            "/home/" + "pulsar",
            "ldas-" + "pcdev",
            "ldas-" + "jobs",
            "caltech." + "edu",
            "MAKEFAKEDATA_" + "PB",
            "ANALYSIS_" + "PB",
            "INJ_" + "A",
            "R_" + "NPY",
            "T_" + "NPY",
        )
        forbidden_suffixes = {".sft", ".npy", ".npz", ".gz", ".dat", ".cfg"}
        skip_dirs = {
            ".git",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "demo_output",
            "outputs",
            "dist",
            "build",
        }

        for path in repo_root.rglob("*"):
            if any(part in skip_dirs or part.endswith(".egg-info") for part in path.parts):
                continue
            if path.is_file():
                assert path.suffix.lower() not in forbidden_suffixes, (
                    f"Forbidden binary/dataset file present in repository: {path}"
                )
                if path.resolve() == Path(__file__).resolve():
                    continue
                if path.suffix.lower() in {".py", ".md", ".toml", ".yml", ".yaml", ".html", ".cff"}:
                    content = path.read_text(encoding="utf-8")
                    for token in forbidden_substrings:
                        assert token not in content, (
                            f"Sanitization violation: found '{token}' inside {path}"
                        )
