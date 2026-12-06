"""Command-Line Interface for the O4 Continuous-Wave Templated Verification Pipeline."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cw_templated import __version__
from cw_templated.benchmarks import format_benchmark_markdown, run_benchmark_suite
from cw_templated.config import PipelineConfig, SFTConfig
from cw_templated.models import (
    DataProvenance,
    Detector,
    EnsembleCalibrationSummary,
    GatingMode,
    PulsarInjection,
    load_pulsar_catalog,
    save_pulsar_catalog_json,
)
from cw_templated.pipeline import (
    AuditMode,
    DayAuditStatus,
    atomic_save_epoch_shard,
    audit_archive_directory,
    backfill_missing_templates_from_real_shards,
    iter_calendar_dates,
    load_and_analyze_archive,
    run_ensemble_analysis,
    shard_path_for,
)
from cw_templated.reporting import (
    build_html_dashboard,
    export_calibration_csv,
    export_calibration_tsv,
    export_summary_json,
    render_report_from_summary_json,
)
from cw_templated.segments import SegmentIndex
from cw_templated.templates import (
    AnalyticCWSimulatorBackend,
    LALPulsarTemplateBackend,
    TemplateBackend,
    generate_synthetic_o4_catalog,
    gps_leap_seconds,
)


def _fmt_num(val: float, fmt: str, fallback: str = "n/a") -> str:
    return format(val, fmt) if math.isfinite(val) else fallback


def _print_summary_banner(summary: EnsembleCalibrationSummary) -> None:
    """Format and print an ASCII calibration table to stdout for one ensemble run."""
    det = summary.detector.value
    mode = summary.gating_mode.value
    print(f"\n{'=' * 96}")
    print(
        f" {det} [{mode}] Ensemble Calibration Summary  |  "
        f"Pulsars: {len(summary.results)} (Isolated + Binary)  |  "
        f"Provenance: {summary.provenance.value}"
    )
    print(
        f" Weighted Fractional h0 Diff : {_fmt_num(summary.weighted_fractional_diff, '+.5f')} "
        f"+/- {_fmt_num(summary.sigma_weighted_fractional_diff, '.5f')}   "
        f"(chi2/dof = {_fmt_num(summary.reduced_chi2_amplitude, '.2f')})"
    )
    print(
        f" Weighted Timing Offset      : {_fmt_num(summary.weighted_time_offset_us, '+.2f')} "
        f"+/- {_fmt_num(summary.sigma_weighted_time_offset_us, '.2f')} us   "
        f"(chi2/dof = {_fmt_num(summary.reduced_chi2_phase, '.2f')})"
    )
    print(f"{'-' * 96}")
    print(
        f"{'ID':<5} {'Type':<9} {'Freq [Hz]':>10} {'Inj h0':>12} {'Rec h0':>12} "
        f"{'FracDiff':>11} {'Phase [rad]':>12} {'dt [us]':>10} {'SNR (R/E)':>12}"
    )
    print(f"{'-' * 96}")
    for r in summary.results:
        kind = "Binary" if r.pulsar.is_binary else "Isolated"
        ph_s = _fmt_num(r.final_phase_rad, "+12.4f", fallback=f"{'N/A':>12}")
        to_s = _fmt_num(r.time_offset_us, "+10.1f", fallback=f"{'N/A':>10}")
        print(
            f"P{r.pulsar.pulsar_id:02d}   {kind:<9} {r.pulsar.f0_hz:10.2f} "
            f"{r.pulsar.h0:12.3e} {r.final_h0:12.3e} "
            f"{r.fractional_h0_diff:+11.4f} {ph_s} "
            f"{to_s} {r.final_snr:5.1f}/{r.final_expected_snr:<5.1f}"
        )
    print(f"{'=' * 96}")


def _gps_to_utc_date(gps_sec: int) -> datetime.date:
    epoch = datetime.datetime(1980, 1, 6, tzinfo=datetime.timezone.utc)
    leap = int(gps_leap_seconds(np.array([float(gps_sec)], dtype=np.float64))[0])
    return (epoch + datetime.timedelta(seconds=int(gps_sec) - leap)).date()


def _guard_output_dir(output_dir: Path, *, overwrite: bool) -> None:
    """Prevent accidental mixing of fresh outputs into a non-empty existing directory."""
    if output_dir.exists():
        if not output_dir.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {output_dir}")
        if not overwrite and any(output_dir.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. "
                "Use an empty directory or pass --overwrite to allow writing into it."
            )


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")


def _validate_glitch_rate(value: float) -> None:
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"--glitch-rate must be finite and in [0.0, 1.0], got {value!r}")


def run_synthetic_demo(
    output_dir: Path,
    *,
    n_epochs: int = 96,
    workers: int = 2,
    seed: int = 2026,
    glitch_rate: float = 0.25,
    render_plots: bool = True,
    save_svg: bool = False,
    overwrite: bool = False,
) -> list[EnsembleCalibrationSummary]:
    """
    Execute an end-to-end controlled paired synthetic O4 CW verification showcase across
    H1 & L1 in both Ungated and Gated modes using 100% simulated data with actual
    time-domain transient glitches and oracle-location inverse-Tukey gating windows.
    """
    _validate_positive_int("--epochs", n_epochs)
    _validate_positive_int("--workers", workers)
    _validate_glitch_rate(glitch_rate)
    _guard_output_dir(output_dir, overwrite=overwrite)

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = generate_synthetic_o4_catalog(seed=seed)
    simulator = AnalyticCWSimulatorBackend(oversample_factor=4)
    sft_cfg = SFTConfig(tsft_seconds=1800, narrowband_hz=2.0)

    # Span ~180 days of sampled 1800s SFTs so Earth orbital Doppler & spin-down evolve
    start_gps = 1_368_979_218
    step_sec = max(1800, int((180 * 86400) // max(1, n_epochs)))
    step_sec = (step_sec // 1800) * 1800
    gps_epochs = [start_gps + i * step_sec for i in range(n_epochs)]

    # Simulate realistic ~95% active injection duty cycle via SegmentIndex
    rng = np.random.default_rng(seed)
    active_mask = rng.random(n_epochs) < 0.95
    active_mask[0] = True
    active_mask[-1] = True
    intervals = [
        (float(g - 60), float(g + 1860))
        for g, keep in zip(gps_epochs, active_mask, strict=True)
        if keep
    ]
    segments = SegmentIndex.from_intervals(intervals)

    summaries: list[EnsembleCalibrationSummary] = []
    by_det_mode: dict[tuple[Detector, GatingMode], EnsembleCalibrationSummary] = {}
    download_links: dict[str, Path] = {}
    duty_stats: dict[str, float] = {}

    for det in (Detector.H1, Detector.L1):
        paired = simulator.simulate_paired_observation_datasets(
            catalog,
            det,
            gps_epochs,
            tsft_sec=sft_cfg.tsft_seconds,
            narrowband_hz=sft_cfg.narrowband_hz,
            glitch_rate=glitch_rate,
            seed=seed,
        )
        duty_stats[f"{det.value}_gated_duty_factor"] = round(paired.mean_gated_duty_factor, 5)
        duty_stats[f"{det.value}_glitched_epochs"] = float(len(paired.glitched_epochs))

        for mode, ds in (
            (GatingMode.UNGATED, paired.ungated),
            (GatingMode.GATED, paired.gated),
        ):
            summary = run_ensemble_analysis(
                ds,
                catalog,
                detector=det,
                gating_mode=mode,
                segments=segments,
                sft_config=sft_cfg,
                workers=workers,
                provenance=DataProvenance.SYNTHETIC,
            )
            summaries.append(summary)
            by_det_mode[(det, mode)] = summary
            _print_summary_banner(summary)
            tsv_path = export_calibration_tsv(
                summary, output_dir / "tables" / f"{det.value}_{mode.value}_table.tsv"
            )
            csv_path = export_calibration_csv(
                summary, output_dir / "tables" / f"{det.value}_{mode.value}_table.csv"
            )
            download_links[f"{det.value} {mode.value} TSV"] = tsv_path
            download_links[f"{det.value} {mode.value} CSV"] = csv_path

    metadata: dict[str, Any] = {
        "pipeline_version": __version__,
        "provenance": DataProvenance.SYNTHETIC.value,
        "data_provenance": "synthetic (AnalyticCWSimulatorBackend)",
        "seed": seed,
        "n_epochs_requested": n_epochs,
        "glitch_rate": glitch_rate,
        "tsft_seconds": sft_cfg.tsft_seconds,
        "sideband_ddof": sft_cfg.sideband_ddof,
        **duty_stats,
    }
    json_path = export_summary_json(
        summaries,
        output_dir / "calibration_summary.json",
        metadata=metadata,
    )
    download_links["Structured JSON Summary"] = json_path

    overview_plots: dict[tuple[str, str], Path] = {}
    comparison_plots: dict[str, Path] = {}
    pulsar_plots: dict[tuple[str, str, int], dict[str, Path]] = {}

    if render_plots:
        try:
            from cw_templated.plotting import (
                plot_ensemble_summary_suite,
                plot_gated_vs_ungated_comparison,
                plot_pulsar_diagnostics,
            )

            fig_dir = output_dir / "figures"
            for s in summaries:
                suite = plot_ensemble_summary_suite(
                    s, fig_dir, is_synthetic=True, save_svg=save_svg
                )
                overview_plots[(s.detector.value, s.gating_mode.value)] = suite["ensemble_overview"]

            for det in (Detector.H1, Detector.L1):
                comp_path = fig_dir / f"{det.value}_gated_vs_ungated.png"
                plot_gated_vs_ungated_comparison(
                    by_det_mode[(det, GatingMode.UNGATED)],
                    by_det_mode[(det, GatingMode.GATED)],
                    comp_path,
                    is_synthetic=True,
                    save_svg=save_svg,
                )
                comparison_plots[det.value] = comp_path

            # Render individual time-series diagnostics for featured isolated & binary pulsars
            featured = by_det_mode[(Detector.H1, GatingMode.GATED)]
            for r in featured.results:
                if r.pulsar.pulsar_id in (4, 10):
                    p_saved = plot_pulsar_diagnostics(
                        r, fig_dir / "pulsars", is_synthetic=True, save_svg=save_svg
                    )
                    pkey = (Detector.H1.value, GatingMode.GATED.value, r.pulsar.pulsar_id)
                    pulsar_plots[pkey] = p_saved

            print(f"\nSaved publication figures to: {fig_dir}")
        except ImportError:
            print(
                "\n[Note] matplotlib not installed in current Python environment; "
                "skipped PNG rendering (TSV, CSV, JSON, and HTML tables still generated)."
            )

    portal_path = build_html_dashboard(
        summaries,
        output_dir,
        overview_plots=overview_plots,
        comparison_plots=comparison_plots,
        pulsar_plots=pulsar_plots,
        download_links=download_links,
        metadata=metadata,
        provenance=DataProvenance.SYNTHETIC,
    )
    elapsed = time.perf_counter() - t0
    print(f"Generated static HTML5 portal: {portal_path} (completed in {elapsed:.2f}s)")
    return summaries


def run_simulate_archive(
    output_dir: Path,
    *,
    n_epochs: int = 24,
    seed: int = 2026,
    glitch_rate: float = 0.15,
    detectors: Sequence[Detector] = (Detector.H1, Detector.L1),
    catalog_path: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """
    Generate a complete standalone synthetic `.npz` archive, active segment files,
    pulsar catalog JSON, `simulation_manifest.json` (for authoritative audits), and
    ready-to-run `pipeline.toml` under `output_dir`.
    """
    _validate_positive_int("--epochs", n_epochs)
    _validate_glitch_rate(glitch_rate)
    if not detectors:
        raise ValueError("detectors must be non-empty.")
    if len(set(detectors)) != len(detectors):
        raise ValueError(f"Duplicate detector specified: {[d.value for d in detectors]}")
    _guard_output_dir(output_dir, overwrite=overwrite)

    out = output_dir.resolve()
    archive_root = out / "prepared_archive"
    seg_root = out / "segments"
    reports_root = out / "reports"
    archive_root.mkdir(parents=True, exist_ok=True)
    seg_root.mkdir(parents=True, exist_ok=True)

    catalog = (
        load_pulsar_catalog(catalog_path)
        if catalog_path is not None
        else generate_synthetic_o4_catalog(seed=seed)
    )
    saved_catalog = save_pulsar_catalog_json(catalog, out / "catalog.json")

    sim = AnalyticCWSimulatorBackend(oversample_factor=4)
    start_gps = 1_368_979_218
    step_sec = 7200  # 2-hour spacing -> multi-day archive
    gps_epochs = [start_gps + i * step_sec for i in range(n_epochs)]

    dates_used = sorted({_gps_to_utc_date(g) for g in gps_epochs})
    start_date, end_date = dates_used[0], dates_used[-1]
    expected_epochs_by_date: dict[str, list[int]] = {
        d.isoformat(): [] for d in iter_calendar_dates(start_date, end_date)
    }
    for g in gps_epochs:
        expected_epochs_by_date[_gps_to_utc_date(g).isoformat()].append(g)

    for det in detectors:
        det_seg_dir = seg_root / det.value
        det_seg_dir.mkdir(parents=True, exist_ok=True)
        seg_lines = [f"{g - 60} {g + 1860}" for g in gps_epochs]
        (det_seg_dir / f"{start_date.strftime('%Y_%m_%d')}_CWINJ_segments.txt").write_text(
            "\n".join(seg_lines) + "\n", encoding="utf-8"
        )

        paired = sim.simulate_paired_observation_datasets(
            catalog,
            det,
            gps_epochs,
            glitch_rate=glitch_rate,
            seed=seed,
        )
        for mode, ds in (
            (GatingMode.UNGATED, paired.ungated),
            (GatingMode.GATED, paired.gated),
        ):
            for p in catalog:
                r_all, t_all = ds[p.pulsar_id]
                by_day_r: dict[datetime.date, dict[int, Any]] = {}
                by_day_t: dict[datetime.date, dict[int, Any]] = {}
                for g in sorted(r_all.keys()):
                    day = _gps_to_utc_date(g)
                    by_day_r.setdefault(day, {})[g] = r_all[g]
                    by_day_t.setdefault(day, {})[g] = t_all[g]
                base_meta = {
                    "pulsar_id": p.pulsar_id,
                    "pulsar_fingerprint": p.parameter_fingerprint(),
                    "detector": det.value,
                    "gating_mode": mode.value,
                    "tsft_sec": 1800,
                    "provenance": DataProvenance.SYNTHETIC.value,
                    "backend": type(sim).__name__,
                }
                for day in sorted(by_day_r.keys()):
                    atomic_save_epoch_shard(
                        shard_path_for(archive_root, "real", det, mode, p.pulsar_id, day),
                        by_day_r[day],
                        metadata={**base_meta, "kind": "real"},
                    )
                    atomic_save_epoch_shard(
                        shard_path_for(archive_root, "template", det, mode, p.pulsar_id, day),
                        by_day_t[day],
                        metadata={**base_meta, "kind": "template"},
                    )

    manifest_path = out / "simulation_manifest.json"
    manifest_payload = {
        "pipeline_version": __version__,
        "provenance": DataProvenance.SYNTHETIC.value,
        "seed": seed,
        "glitch_rate": glitch_rate,
        "detectors": [d.value for d in detectors],
        "gating_modes": [GatingMode.UNGATED.value, GatingMode.GATED.value],
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "n_epochs": n_epochs,
        "expected_epochs_by_date": expected_epochs_by_date,
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    det_toml = ", ".join(f'"{d.value}"' for d in detectors)
    cfg_path = out / "pipeline.toml"
    cfg_path.write_text(
        f"# Auto-generated synthetic archive configuration (seed={seed})\n"
        f"[run]\n"
        f'name = "Synthetic-O4"\n'
        f'provenance = "synthetic"\n'
        f'start_date = "{start_date.isoformat()}"\n'
        f'end_date = "{end_date.isoformat()}"\n'
        f"detectors = [{det_toml}]\n"
        f'gating_modes = ["Ungated", "Gated"]\n'
        f"workers = 2\n\n"
        f"[sft]\n"
        f"tsft_seconds = 1800\n"
        f"narrowband_hz = 2.0\n"
        f"power_capture_threshold = 0.99\n"
        f"off_source_sidebands = 5\n"
        f"sideband_ddof = 1\n\n"
        f"[paths]\n"
        f'upstream_sft_root = "./upstream_sfts"\n'
        f'segments_root = "./segments"\n'
        f'archive_root = "./prepared_archive"\n'
        f'output_root = "./reports"\n',
        encoding="utf-8",
    )
    print(
        f"Synthesized standalone archive under {out}\n"
        f"  Catalog  : {saved_catalog} ({len(catalog)} pulsars)\n"
        f"  Manifest : {manifest_path}\n"
        f"  Config   : {cfg_path}\n"
        f"  Span     : {start_date} .. {end_date} ({n_epochs} epochs/pulsar)\n"
        f"  Reports  : {reports_root}"
    )
    return cfg_path


def _load_expected_epochs_manifest(
    manifest_path: Path,
) -> dict[datetime.date, list[int]]:
    """Parse a JSON manifest containing `expected_epochs_by_date` for authoritative audits."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "expected_epochs_by_date" not in payload:
        raise ValueError(
            f"Manifest {manifest_path} must be a JSON object with 'expected_epochs_by_date'."
        )
    raw = payload["expected_epochs_by_date"]
    if not isinstance(raw, dict):
        raise ValueError("'expected_epochs_by_date' must map ISO date strings to GPS epoch lists.")
    parsed: dict[datetime.date, list[int]] = {}
    for date_str, epochs in raw.items():
        d = datetime.date.fromisoformat(str(date_str))
        if not isinstance(epochs, list):
            raise ValueError(f"Expected list of GPS epochs for {date_str}.")
        parsed[d] = [int(g) for g in epochs]
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level `cw-templated` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cw-templated",
        description=(
            "Coherent Frequency-Domain Templated Matched-Filter Pipeline for "
            "LIGO O4 Continuous-Wave Hardware Injection Verification."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. demo
    p_demo = sub.add_parser(
        "demo",
        help="Run standalone paired synthetic H1/L1 Gated & Ungated O4 calibration showcase.",
    )
    p_demo.add_argument("--output-dir", type=Path, default=Path("./demo_output"))
    p_demo.add_argument("--epochs", type=int, default=96)
    p_demo.add_argument("--workers", type=int, default=2)
    p_demo.add_argument("--seed", type=int, default=2026)
    p_demo.add_argument("--glitch-rate", type=float, default=0.25)
    p_demo.add_argument("--no-plots", action="store_true")
    p_demo.add_argument("--svg", action="store_true", help="Also emit companion SVG plots.")
    p_demo.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing non-empty output directory.",
    )

    # 2. validate-config
    p_cfg = sub.add_parser(
        "validate-config",
        help="Parse and validate a TOML pipeline configuration file.",
    )
    p_cfg.add_argument("--config", type=Path, required=True)

    # 3. simulate
    p_sim = sub.add_parser(
        "simulate",
        help="Synthesize a standalone .npz archive, segments, catalog JSON, and pipeline.toml.",
    )
    p_sim.add_argument("--output-dir", type=Path, required=True)
    p_sim.add_argument("--epochs", type=int, default=24)
    p_sim.add_argument("--seed", type=int, default=2026)
    p_sim.add_argument("--glitch-rate", type=float, default=0.15)
    p_sim.add_argument(
        "--detectors", nargs="+", choices=["H1", "L1"], default=["H1", "L1"]
    )
    p_sim.add_argument("--catalog", type=Path, default=None)
    p_sim.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing non-empty output directory.",
    )

    # 4. audit-archive
    p_aud = sub.add_parser(
        "audit-archive",
        help="Audit daily .npz archive shards for completeness, missing templates, or corruption.",
    )
    p_aud.add_argument("--config", type=Path, required=True)
    p_aud.add_argument("--catalog", type=Path, required=True)
    p_aud.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional JSON manifest with expected_epochs_by_date for authoritative completeness "
            "(include [] for confirmed empty days; absent dates remain unverified)."
        ),
    )
    p_aud.add_argument(
        "--require-complete-manifest",
        action="store_true",
        help=(
            "Fail with exit code 2 if any date in [start_date, end_date] is absent "
            "from --manifest."
        ),
    )
    p_aud.add_argument("--json-out", type=Path, default=None)

    # 5. backfill-archive
    p_bf = sub.add_parser(
        "backfill-archive",
        help="Idempotently synthesize missing template shards matching existing real shards.",
    )
    p_bf.add_argument("--config", type=Path, required=True)
    p_bf.add_argument("--catalog", type=Path, required=True)
    p_bf.add_argument(
        "--backend", choices=["analytic", "lalsuite"], default="analytic"
    )
    p_bf.add_argument(
        "--allow-analytic-backfill",
        action="store_true",
        help=(
            "Explicitly permit --backend analytic on non-synthetic configs "
            "(for testing only; observational LIGO archives require --backend lalsuite)."
        ),
    )
    p_bf.add_argument(
        "--overwrite-conflicts",
        action="store_true",
        help="Regenerate template shards whose parameter fingerprint or backend conflicts.",
    )
    p_bf.add_argument("--fsync", action="store_true")

    # 6. analyze
    p_an = sub.add_parser(
        "analyze",
        help="Run matched-filter analysis on a prepared .npz archive and emit reports.",
    )
    p_an.add_argument("--config", type=Path, required=True)
    p_an.add_argument("--catalog", type=Path, required=True)
    p_an.add_argument("--output-dir", type=Path, default=None)
    p_an.add_argument("--skip-invalid-epochs", action="store_true")
    p_an.add_argument(
        "--permissive",
        action="store_true",
        help="Log warnings and continue on corrupt shards or missing catalog pulsars.",
    )
    p_an.add_argument(
        "--require-segments",
        action="store_true",
        help="Fail if active injection segment files are missing for any detector.",
    )
    p_an.add_argument("--synthetic-label", action="store_true")
    p_an.add_argument("--no-plots", action="store_true")

    # 7. report
    p_rep = sub.add_parser(
        "report",
        help="Generate HTML and TSV/CSV reports from an existing calibration_summary.json.",
    )
    p_rep.add_argument("--summary-json", type=Path, required=True)
    p_rep.add_argument("--output-dir", type=Path, required=True)

    # 8. benchmark
    p_bm = sub.add_parser(
        "benchmark",
        help="Run reproducible local computational scaling benchmarks.",
    )
    p_bm.add_argument("--output-dir", type=Path, default=Path("./benchmark_output"))
    p_bm.add_argument("--seed", type=int, default=2026)
    p_bm.add_argument("--quick", action="store_true")
    p_bm.add_argument("--no-plots", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning POSIX exit code `0` on success, `2` on input/audit errors."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "demo":
            run_synthetic_demo(
                args.output_dir,
                n_epochs=args.epochs,
                workers=args.workers,
                seed=args.seed,
                glitch_rate=args.glitch_rate,
                render_plots=not args.no_plots,
                save_svg=args.svg,
                overwrite=args.overwrite,
            )
            return 0

        if args.command == "validate-config":
            cfg = PipelineConfig.from_toml(args.config)
            print(
                f"Configuration valid: run={cfg.run_name} "
                f"provenance={cfg.provenance.value} "
                f"span={cfg.start_date}..{cfg.end_date} "
                f"detectors={[d.value for d in cfg.detectors]} "
                f"modes={[m.value for m in cfg.gating_modes]} "
                f"Tsft={cfg.sft.tsft_seconds}s ddof={cfg.sft.sideband_ddof}"
            )
            return 0

        if args.command == "simulate":
            dets = [Detector(d) for d in args.detectors]
            run_simulate_archive(
                args.output_dir,
                n_epochs=args.epochs,
                seed=args.seed,
                glitch_rate=args.glitch_rate,
                detectors=dets,
                catalog_path=args.catalog,
                overwrite=args.overwrite,
            )
            return 0

        if args.command == "audit-archive":
            cfg = PipelineConfig.from_toml(args.config)
            pulsars: list[PulsarInjection] = load_pulsar_catalog(args.catalog)
            pids = [p.pulsar_id for p in pulsars]
            expected_by_date = (
                _load_expected_epochs_manifest(args.manifest)
                if args.manifest is not None
                else None
            )
            audit_mode = (
                AuditMode.AUTHORITATIVE
                if expected_by_date is not None
                else AuditMode.SELF_CONSISTENCY
            )
            all_records: list[dict[str, Any]] = []
            has_issues = False
            for det in cfg.detectors:
                for mode in cfg.gating_modes:
                    recs = audit_archive_directory(
                        cfg.paths.archive_root,
                        det,
                        mode,
                        cfg.start_date,
                        cfg.end_date,
                        pids,
                        tsft_sec=cfg.sft.tsft_seconds,
                        expected_epochs_by_date=expected_by_date,
                        require_complete_manifest=args.require_complete_manifest,
                    )
                    counts = {st.value: 0 for st in DayAuditStatus}
                    for r in recs:
                        counts[r.status.value] += 1
                        bad_states = (
                            DayAuditStatus.CORRUPT,
                            DayAuditStatus.PARTIAL,
                            DayAuditStatus.MISSING,
                        )
                        if r.status in bad_states:
                            has_issues = True
                        all_records.append(
                            {
                                "detector": r.detector.value,
                                "gating_mode": r.gating_mode.value,
                                "date": r.date.isoformat(),
                                "audit_mode": r.audit_mode.value,
                                "status": r.status.value,
                                "upstream_sft_count": r.upstream_sft_count,
                                "missing_real_entries": r.missing_real_entries,
                                "missing_template_entries": r.missing_template_entries,
                                "extra_entries": r.extra_entries,
                                "corrupt_shards": r.corrupt_shards,
                                "incomplete_pulsars": list(r.incomplete_pulsars),
                            }
                        )
                    print(f"[{det.value}_{mode.value}] ({audit_mode.value}) {counts}")
            if args.json_out is not None:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(
                    json.dumps(all_records, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            return 2 if has_issues else 0

        if args.command == "backfill-archive":
            cfg = PipelineConfig.from_toml(args.config)
            pulsars = load_pulsar_catalog(args.catalog)
            backend: TemplateBackend
            if args.backend == "lalsuite":
                if cfg.paths.earth_ephemeris is None or cfg.paths.sun_ephemeris is None:
                    print(
                        "Error: --backend lalsuite requires earth_ephemeris and "
                        "sun_ephemeris in config.",
                        file=sys.stderr,
                    )
                    return 2
                backend = LALPulsarTemplateBackend(
                    cfg.paths.earth_ephemeris, cfg.paths.sun_ephemeris
                )
            else:
                if (
                    cfg.provenance is not DataProvenance.SYNTHETIC
                    and not args.allow_analytic_backfill
                ):
                    print(
                        "Error: refusing --backend analytic on non-synthetic config "
                        f"(provenance={cfg.provenance.value!r}). Use --backend lalsuite for "
                        "observational archives, set provenance = \"synthetic\" in [run], or "
                        "pass --allow-analytic-backfill explicitly.",
                        file=sys.stderr,
                    )
                    return 2
                backend = AnalyticCWSimulatorBackend(oversample_factor=4)

            total_added = 0
            for det in cfg.detectors:
                for mode in cfg.gating_modes:
                    added = backfill_missing_templates_from_real_shards(
                        cfg.paths.archive_root,
                        det,
                        mode,
                        cfg.start_date,
                        cfg.end_date,
                        pulsars,
                        backend,
                        tsft_sec=cfg.sft.tsft_seconds,
                        narrowband_hz=cfg.sft.narrowband_hz,
                        fsync=args.fsync,
                        provenance=cfg.provenance,
                        overwrite_conflicts=args.overwrite_conflicts,
                    )
                    total_added += added
                    print(f"[{det.value}_{mode.value}] backfilled {added} shard entries")
            print(f"Total entries added: {total_added}")
            return 0

        if args.command == "analyze":
            cfg = PipelineConfig.from_toml(args.config)
            pulsars = load_pulsar_catalog(args.catalog)
            out_dir: Path = args.output_dir or cfg.paths.output_root
            out_dir.mkdir(parents=True, exist_ok=True)

            resolved_prov = (
                DataProvenance.SYNTHETIC if args.synthetic_label else cfg.provenance
            )
            is_syn = resolved_prov is DataProvenance.SYNTHETIC

            summaries: list[EnsembleCalibrationSummary] = []
            by_det_mode: dict[tuple[Detector, GatingMode], EnsembleCalibrationSummary] = {}
            download_links: dict[str, Path] = {}
            for det in cfg.detectors:
                for mode in cfg.gating_modes:
                    summary = load_and_analyze_archive(
                        cfg,
                        pulsars,
                        det,
                        mode,
                        skip_invalid_epochs=args.skip_invalid_epochs,
                        strict=not args.permissive,
                        require_segments=args.require_segments,
                    )
                    if summary.provenance is not resolved_prov:
                        summary = EnsembleCalibrationSummary.from_results(
                            summary.detector,
                            summary.gating_mode,
                            summary.results,
                            provenance=resolved_prov,
                        )
                    summaries.append(summary)
                    by_det_mode[(det, mode)] = summary
                    _print_summary_banner(summary)
                    tsv_p = export_calibration_tsv(
                        summary, out_dir / "tables" / f"{det.value}_{mode.value}_table.tsv"
                    )
                    csv_p = export_calibration_csv(
                        summary, out_dir / "tables" / f"{det.value}_{mode.value}_table.csv"
                    )
                    download_links[f"{det.value} {mode.value} TSV"] = tsv_p
                    download_links[f"{det.value} {mode.value} CSV"] = csv_p

            meta = {
                "pipeline_version": __version__,
                "run_name": cfg.run_name,
                "provenance": resolved_prov.value,
                "data_provenance": (
                    "synthetic archive"
                    if resolved_prov is DataProvenance.SYNTHETIC
                    else (
                        "observational SFT archive"
                        if resolved_prov is DataProvenance.OBSERVATIONAL
                        else "unspecified SFT archive"
                    )
                ),
                "start_date": cfg.start_date.isoformat(),
                "end_date": cfg.end_date.isoformat(),
                "tsft_seconds": cfg.sft.tsft_seconds,
                "sideband_ddof": cfg.sft.sideband_ddof,
            }
            j_path = export_summary_json(
                summaries,
                out_dir / "calibration_summary.json",
                metadata=meta,
            )
            download_links["Structured JSON Summary"] = j_path

            overview_plots: dict[tuple[str, str], Path] = {}
            comparison_plots: dict[str, Path] = {}
            if not args.no_plots:
                try:
                    from cw_templated.plotting import (
                        plot_ensemble_summary_suite,
                        plot_gated_vs_ungated_comparison,
                    )

                    fig_dir = out_dir / "figures"
                    for s in summaries:
                        suite = plot_ensemble_summary_suite(s, fig_dir, is_synthetic=is_syn)
                        ov_key = (s.detector.value, s.gating_mode.value)
                        overview_plots[ov_key] = suite["ensemble_overview"]
                    for det in cfg.detectors:
                        has_both = (
                            (det, GatingMode.UNGATED) in by_det_mode
                            and (det, GatingMode.GATED) in by_det_mode
                        )
                        if has_both:
                            c_path = fig_dir / f"{det.value}_gated_vs_ungated.png"
                            plot_gated_vs_ungated_comparison(
                                by_det_mode[(det, GatingMode.UNGATED)],
                                by_det_mode[(det, GatingMode.GATED)],
                                c_path,
                                is_synthetic=is_syn,
                            )
                            comparison_plots[det.value] = c_path
                except ImportError:
                    pass

            portal = build_html_dashboard(
                summaries,
                out_dir,
                overview_plots=overview_plots,
                comparison_plots=comparison_plots,
                download_links=download_links,
                metadata=meta,
                provenance=resolved_prov,
            )
            print(f"Archive analysis complete -> {portal}")
            return 0

        if args.command == "report":
            portal = render_report_from_summary_json(args.summary_json, args.output_dir)
            print(f"Regenerated report -> {portal}")
            return 0

        if args.command == "benchmark":
            res = run_benchmark_suite(
                quick=args.quick,
                seed=args.seed,
                output_dir=args.output_dir,
                render_plots=not args.no_plots,
            )
            print(format_benchmark_markdown(res))
            return 0

    except (ValueError, FileNotFoundError, FileExistsError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
