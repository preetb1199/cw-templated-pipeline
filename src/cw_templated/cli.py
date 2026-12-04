"""Command-Line Interface for the O4 Continuous-Wave Templated Verification Pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from cw_templated.config import PipelineConfig, SFTConfig
from cw_templated.models import Detector, EnsembleCalibrationSummary, GatingMode
from cw_templated.pipeline import run_ensemble_analysis
from cw_templated.reporting import (
    build_html_dashboard,
    export_calibration_tsv,
    export_summary_json,
)
from cw_templated.segments import SegmentIndex
from cw_templated.templates import AnalyticCWSimulatorBackend, generate_synthetic_o4_catalog


def _print_summary_banner(summary: EnsembleCalibrationSummary) -> None:
    """Format and print an ASCII calibration table to stdout for one ensemble run."""
    det = summary.detector.value
    mode = summary.gating_mode.value
    print(f"\n{'=' * 94}")
    print(
        f" {det} [{mode}] Ensemble Calibration Summary  |  "
        f"Pulsars: {len(summary.results)} (Isolated + Binary)"
    )
    print(
        f" Weighted Fractional h0 Diff : {summary.weighted_fractional_diff:+.5f} "
        f"+/- {summary.sigma_weighted_fractional_diff:.5f}   "
        f"(chi2/dof = {summary.reduced_chi2_amplitude:.2f})"
    )
    print(
        f" Weighted Timing Offset      : {summary.weighted_time_offset_us:+.2f} "
        f"+/- {summary.sigma_weighted_time_offset_us:.2f} us   "
        f"(chi2/dof = {summary.reduced_chi2_phase:.2f})"
    )
    print(f"{'-' * 94}")
    print(
        f"{'ID':<5} {'Type':<9} {'Freq [Hz]':>10} {'Inj h0':>12} {'Rec h0':>12} "
        f"{'FracDiff':>11} {'Phase [rad]':>12} {'dt [us]':>10} {'SNR (R/E)':>12}"
    )
    print(f"{'-' * 94}")
    for r in summary.results:
        kind = "Binary" if r.pulsar.is_binary else "Isolated"
        print(
            f"P{r.pulsar.pulsar_id:02d}   {kind:<9} {r.pulsar.f0_hz:10.2f} "
            f"{r.pulsar.h0:12.3e} {r.final_h0:12.3e} "
            f"{r.fractional_h0_diff:+11.4f} {r.final_phase_rad:+12.4f} "
            f"{r.time_offset_us:+10.1f} {r.final_snr:5.1f}/{r.final_expected_snr:<5.1f}"
        )
    print(f"{'=' * 94}")


def run_synthetic_demo(
    output_dir: Path,
    *,
    n_epochs: int = 96,
    workers: int = 2,
    seed: int = 2026,
    render_plots: bool = True,
) -> list[EnsembleCalibrationSummary]:
    """
    Execute an end-to-end synthetic O4 Continuous-Wave verification showcase across
    H1 & L1 in both Ungated and Gated modes using 100% simulated data.
    """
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

    for det in (Detector.H1, Detector.L1):
        for mode in (GatingMode.UNGATED, GatingMode.GATED):
            ds = simulator.simulate_observation_dataset(
                catalog,
                det,
                gps_epochs,
                gating_mode=mode,
                tsft_sec=sft_cfg.tsft_seconds,
                narrowband_hz=sft_cfg.narrowband_hz,
                glitch_rate=0.32,
                glitch_snr_boost=6.5,
                gated_duty_loss=0.012,
                seed=seed,
            )
            summary = run_ensemble_analysis(
                ds,
                catalog,
                detector=det,
                gating_mode=mode,
                segments=segments,
                sft_config=sft_cfg,
                workers=workers,
            )
            summaries.append(summary)
            by_det_mode[(det, mode)] = summary
            _print_summary_banner(summary)
            export_calibration_tsv(
                summary, output_dir / "tables" / f"{det.value}_{mode.value}_table.tsv"
            )

    export_summary_json(summaries, output_dir / "calibration_summary.json")

    overview_plots: dict[tuple[str, str], Path] = {}
    comparison_plots: dict[str, Path] = {}

    if render_plots:
        try:
            from cw_templated.plotting import (
                plot_ensemble_summary_suite,
                plot_gated_vs_ungated_comparison,
                plot_pulsar_diagnostics,
            )

            fig_dir = output_dir / "figures"
            for s in summaries:
                suite = plot_ensemble_summary_suite(s, fig_dir)
                overview_plots[(s.detector.value, s.gating_mode.value)] = suite["ensemble_overview"]

            for det in (Detector.H1, Detector.L1):
                comp_path = fig_dir / f"{det.value}_gated_vs_ungated.png"
                plot_gated_vs_ungated_comparison(
                    by_det_mode[(det, GatingMode.UNGATED)],
                    by_det_mode[(det, GatingMode.GATED)],
                    comp_path,
                )
                comparison_plots[det.value] = comp_path

            # Render individual time-series diagnostics for one isolated & one binary pulsar
            featured = by_det_mode[(Detector.H1, GatingMode.GATED)]
            for r in featured.results:
                if r.pulsar.pulsar_id in (4, 10):
                    plot_pulsar_diagnostics(r, fig_dir / "pulsars")

            print(f"\nSaved publication figures to: {fig_dir}")
        except ImportError:
            print(
                "\n[Note] matplotlib not installed in current Python environment; "
                "skipped PNG rendering (TSV, JSON, and HTML tables still generated)."
            )

    portal_path = build_html_dashboard(
        summaries,
        output_dir,
        overview_plots=overview_plots,
        comparison_plots=comparison_plots,
    )
    elapsed = time.perf_counter() - t0
    print(f"Generated interactive HTML5 portal: {portal_path} (completed in {elapsed:.2f}s)")
    return summaries


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level `cw-templated` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="cw-templated",
        description=(
            "Coherent Frequency-Domain Templated Matched-Filter Pipeline for "
            "LIGO O4 Continuous-Wave Hardware Injection Verification."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser(
        "demo",
        help="Run standalone synthetic H1/L1 Gated & Ungated O4 calibration showcase.",
    )
    p_demo.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./demo_output"),
        help="Output directory for tables, figures, and HTML portal (default: ./demo_output).",
    )
    p_demo.add_argument(
        "--epochs",
        type=int,
        default=96,
        help="Number of 1800s SFT epochs to synthesize per pulsar (default: 96).",
    )
    p_demo.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel worker processes (default: 2).",
    )
    p_demo.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    p_demo.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip Matplotlib PNG generation and emit tables/JSON/HTML only.",
    )

    p_cfg = sub.add_parser(
        "validate-config",
        help="Parse and validate a TOML pipeline configuration file.",
    )
    p_cfg.add_argument("--config", type=Path, required=True, help="Path to TOML configuration.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning POSIX exit code `0` on success."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        run_synthetic_demo(
            args.output_dir,
            n_epochs=args.epochs,
            workers=args.workers,
            seed=args.seed,
            render_plots=not args.no_plots,
        )
        return 0

    if args.command == "validate-config":
        cfg = PipelineConfig.from_toml(args.config)
        print(
            f"Configuration valid: run={cfg.run_name} "
            f"span={cfg.start_date}..{cfg.end_date} "
            f"detectors={[d.value for d in cfg.detectors]} "
            f"modes={[m.value for m in cfg.gating_modes]} "
            f"Tsft={cfg.sft.tsft_seconds}s"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
