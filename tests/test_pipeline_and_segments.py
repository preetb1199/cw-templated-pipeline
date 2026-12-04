"""Tests for O(N log M) SegmentIndex, atomic shard archiving, CLI, and sanitization."""

from __future__ import annotations

import datetime
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cw_templated.cli import main as cli_main
from cw_templated.config import PipelineConfig
from cw_templated.models import Detector, GatingMode
from cw_templated.pipeline import (
    DayAuditStatus,
    audit_archive_day,
    backfill_day_templates,
    shard_path_for,
)
from cw_templated.segments import SegmentIndex
from cw_templated.templates import AnalyticCWSimulatorBackend, generate_synthetic_o4_catalog


class TestSegmentIndex(unittest.TestCase):
    """Verify O(N log M) interval coalescing and binary-search containment queries."""

    def test_matches_bruteforce_reference_and_coalesces_overlaps(self) -> None:
        """Vectorized searchsorted containment must match O(N * M) brute-force scan."""
        raw_intervals = np.array(
            [
                [0.0, 0.0],
                [10_000.0, 15_000.0],
                [14_000.0, 20_000.0],
                [25_000.0, 26_500.0],
                [30_000.0, 38_000.0],
            ],
            dtype=np.float64,
        )
        idx = SegmentIndex.from_intervals(raw_intervals, strict_bounds=True)
        self.assertEqual(idx.n_segments, 3)
        self.assertAlmostEqual(idx.total_livetime_sec, 10_000.0 + 1_500.0 + 8_000.0)

        rng = np.random.default_rng(2026)
        queries = rng.uniform(8_000.0, 40_000.0, size=500)
        fast_mask = idx.contains(queries, tsft_sec=1800.0)

        coalesced = [(10_000.0, 20_000.0), (25_000.0, 26_500.0), (30_000.0, 38_000.0)]
        brute_mask = np.array(
            [any((q > s and (q + 1800.0) < e) for s, e in coalesced) for q in queries],
            dtype=bool,
        )
        np.testing.assert_array_equal(fast_mask, brute_mask)


class TestArchiveAuditAndBackfill(unittest.TestCase):
    """Verify atomic .npz shard persistence, corruption detection, and idempotent backfill."""

    def test_audit_and_idempotent_backfill_state_machine(self) -> None:
        """Archive audit must transition MISSING -> PARTIAL -> COMPLETE -> CORRUPT cleanly."""
        pulsars = generate_synthetic_o4_catalog(seed=11)[:2]
        pids = [p.pulsar_id for p in pulsars]
        sim = AnalyticCWSimulatorBackend(oversample_factor=2)
        date = datetime.date(2024, 6, 15)
        epochs_all = [1_402_444_800, 1_402_446_600, 1_402_448_400]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Initially completely MISSING
            rec0 = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, epochs_all, pids
            )
            self.assertEqual(rec0.status, DayAuditStatus.MISSING)
            self.assertEqual(rec0.missing_real_entries, 6)

            # 2. Backfill first 2 epochs -> PARTIAL relative to 3-epoch upstream
            partial_input = {
                p.pulsar_id: {
                    g: sim.synthesize_sft(p, Detector.H1, g) for g in epochs_all[:2]
                }
                for p in pulsars
            }
            added_1 = backfill_day_templates(
                root, Detector.H1, GatingMode.UNGATED, date, partial_input, pulsars, sim
            )
            self.assertEqual(added_1, 8)

            rec1 = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, epochs_all, pids
            )
            self.assertEqual(rec1.status, DayAuditStatus.PARTIAL)
            self.assertEqual(rec1.missing_real_entries, 2)

            # 3. Top up all 3 epochs -> only missing 3rd epoch is computed -> COMPLETE
            full_input = {
                p.pulsar_id: {
                    g: sim.synthesize_sft(p, Detector.H1, g) for g in epochs_all
                }
                for p in pulsars
            }
            added_2 = backfill_day_templates(
                root, Detector.H1, GatingMode.UNGATED, date, full_input, pulsars, sim
            )
            self.assertEqual(added_2, 4)

            rec2 = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, epochs_all, pids
            )
            self.assertEqual(rec2.status, DayAuditStatus.COMPLETE)

            # 4. Re-running backfill on complete day is a zero-op
            added_3 = backfill_day_templates(
                root, Detector.H1, GatingMode.UNGATED, date, full_input, pulsars, sim
            )
            self.assertEqual(added_3, 0)

            # 5. Corrupt shard detection
            bad_shard = shard_path_for(
                root, "real", Detector.H1, GatingMode.UNGATED, pulsars[0].pulsar_id, date
            )
            bad_shard.write_bytes(b"not-a-valid-npz-archive")
            rec_corrupt = audit_archive_day(
                root, Detector.H1, GatingMode.UNGATED, date, epochs_all, pids
            )
            self.assertEqual(rec_corrupt.status, DayAuditStatus.CORRUPT)
            self.assertGreaterEqual(rec_corrupt.corrupt_shards, 1)


class TestCLIAndSanitization(unittest.TestCase):
    """Verify CLI subcommands and enforce zero cluster paths or dataset files in repo."""

    def test_cli_validate_config_and_headless_demo(self) -> None:
        """Both `validate-config` and `demo --no-plots` must return exit code 0."""
        repo_root = Path(__file__).resolve().parent.parent
        cfg_file = repo_root / "configs" / "example_pipeline.toml"
        cfg = PipelineConfig.from_toml(cfg_file)
        self.assertEqual(cfg.run_name, "O4")
        self.assertEqual(cli_main(["validate-config", "--config", str(cfg_file)]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main(
                [
                    "demo",
                    "--output-dir",
                    tmp,
                    "--epochs",
                    "12",
                    "--workers",
                    "1",
                    "--no-plots",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp) / "index.html").is_file())
            self.assertTrue((Path(tmp) / "calibration_summary.json").is_file())

    def test_repository_contains_no_cluster_paths_or_raw_datasets(self) -> None:
        """Scan all source, config, and doc files to guarantee 100% sanitization."""
        repo_root = Path(__file__).resolve().parent.parent
        forbidden_substrings = (
            "/home/preet",
            "/home/pulsar",
            "ldas-pcdev",
            "ldas-jobs",
            "caltech.edu",
            "MAKEFAKEDATA_PB",
            "ANALYSIS_PB",
            "INJ_A",
            "R_NPY",
            "T_NPY",
        )
        forbidden_suffixes = {".sft", ".npy", ".npz", ".gz", ".dat", ".cfg"}

        for path in repo_root.rglob("*"):
            if any(
                part in {".git", "__pycache__", ".pytest_cache", "demo_output", "outputs"}
                for part in path.parts
            ):
                continue
            if path.is_file():
                self.assertNotIn(
                    path.suffix.lower(),
                    forbidden_suffixes,
                    f"Forbidden binary/dataset file present in repository: {path}",
                )
                if path.resolve() == Path(__file__).resolve():
                    continue
                if path.suffix.lower() in {".py", ".md", ".toml", ".yml", ".yaml", ".html"}:
                    content = path.read_text(encoding="utf-8")
                    for token in forbidden_substrings:
                        self.assertNotIn(
                            token,
                            content,
                            f"Sanitization violation: found '{token}' inside {path}",
                        )


if __name__ == "__main__":
    unittest.main()
