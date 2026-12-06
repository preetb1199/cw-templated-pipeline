#!/usr/bin/env python3
"""
Deterministically generate all 100%-synthetic showcase, statistical validation,
and measured local benchmark figures in `docs/assets/` (PNG + SVG).

All pulsar parameters, colored Gaussian noise realizations, and time-domain
transient glitches are simulated locally from fixed PRNG seeds (zero real LIGO
detector strain data).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np


def _generate_monte_carlo_figure(assets_dir: Path, seed: int = 2026) -> dict[str, float]:
    """Run a deterministic 200-trial Gaussian Monte Carlo validation and save PNG + SVG."""
    from cw_templated.config import SFTConfig
    from cw_templated.matched_filter import TemplatedMatchedFilter
    from cw_templated.models import Detector, PulsarInjection, SFTBandSlice, wrap_phase_rad
    from cw_templated.plotting import plot_statistical_validation
    from cw_templated.templates import AnalyticCWSimulatorBackend

    rng = np.random.default_rng(seed)
    n_trials = 200
    n_epochs = 32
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
    # Use K=25 (M=50 sidebands, nu=49) to demonstrate near-ideal N(0,1) pull calibration
    engine = TemplatedMatchedFilter(
        SFTConfig(tsft_seconds=tsft, off_source_sidebands=25, sideband_ddof=1)
    )
    epochs = [1_368_979_218 + k * 7200 for k in range(n_epochs)]
    templates = {g: sim.synthesize_sft(pulsar, Detector.H1, g, tsft_sec=tsft) for g in epochs}
    sigma_re_im = 0.5 * math.sqrt(float(tsft)) * 5.0e-24

    z_cos = np.empty(n_trials, dtype=np.float64)
    z_sin = np.empty(n_trials, dtype=np.float64)
    z_h0 = np.empty(n_trials, dtype=np.float64)
    z_phase = np.empty(n_trials, dtype=np.float64)

    checkpoints = [2, 4, 8, 16, 24, 32]
    snr_rec_acc = np.zeros(len(checkpoints), dtype=np.float64)
    snr_exp_acc = np.zeros(len(checkpoints), dtype=np.float64)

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
        z_h0[trial] = (res.final_h0 - pulsar.h0) / res.final_sigma_h0
        z_phase[trial] = wrap_phase_rad(res.final_phase_rad - 0.0) / res.final_sigma_phase_rad
        for c_idx, n_c in enumerate(checkpoints):
            snr_rec_acc[c_idx] += float(res.snr_cum[n_c - 1])
            snr_exp_acc[c_idx] += float(res.expected_snr_cum[n_c - 1])

    mean_snr = (snr_rec_acc / n_trials).tolist()
    exp_snr = (snr_exp_acc / n_trials).tolist()

    plot_statistical_validation(
        z_cos,
        z_sin,
        z_h0,
        z_phase,
        checkpoints,
        mean_snr,
        exp_snr,
        assets_dir / "monte_carlo_validation.png",
        seed=seed,
        save_svg=True,
    )
    return {
        "n_trials": float(n_trials),
        "n_epochs": float(n_epochs),
        "mean_z_cos": float(np.mean(z_cos)),
        "std_z_cos": float(np.std(z_cos, ddof=1)),
        "mean_z_sin": float(np.mean(z_sin)),
        "std_z_sin": float(np.std(z_sin, ddof=1)),
        "mean_z_phase": float(np.mean(z_phase)),
        "std_z_phase": float(np.std(z_phase, ddof=1)),
        "cov_1s_cos": float(np.mean(np.abs(z_cos) <= 1.0)),
        "cov_2s_cos": float(np.mean(np.abs(z_cos) <= 2.0)),
        "cov_1s_phase": float(np.mean(np.abs(z_phase) <= 1.0)),
        "cov_2s_phase": float(np.mean(np.abs(z_phase) <= 2.0)),
    }


def main() -> None:
    """Run synthetic showcase, Monte Carlo validation, and local benchmarks into `docs/assets/`."""
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from cw_templated.benchmarks import run_benchmark_suite
    from cw_templated.cli import run_synthetic_demo

    assets_dir = repo_root / "docs" / "assets"
    synth_dir = assets_dir / "synthetic_validation"
    bench_dir = assets_dir / "benchmarks"
    synth_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic paired H1/L1 Gated & Ungated showcase figures
    with tempfile.TemporaryDirectory(prefix="cw_showcase_") as tmp:
        tmp_path = Path(tmp)
        run_synthetic_demo(
            tmp_path,
            n_epochs=120,
            workers=2,
            seed=2026,
            glitch_rate=0.25,
            render_plots=True,
            save_svg=True,
        )
        fig_dir = tmp_path / "figures"
        selected = [
            fig_dir / "H1_gated_ensemble_overview.png",
            fig_dir / "H1_gated_vs_ungated.png",
            fig_dir / "pulsars" / "H1_pulsar_04_quadrature_phase.png",
            fig_dir / "pulsars" / "H1_pulsar_10_cumulative_snr.png",
        ]
        for src in selected:
            if not src.is_file():
                raise FileNotFoundError(f"Expected showcase figure was not generated: {src}")
            dst_png = synth_dir / src.name.lower()
            shutil.copy2(src, dst_png)
            src_svg = src.with_suffix(".svg")
            if src_svg.is_file():
                shutil.copy2(src_svg, dst_png.with_suffix(".svg"))
            print(f"Copied showcase figure -> {dst_png}")

    # 2. Monte Carlo statistical validation figure + machine-readable JSON
    mc_stats = _generate_monte_carlo_figure(synth_dir, seed=2026)
    (synth_dir / "monte_carlo_metrics.json").write_text(
        json.dumps(mc_stats, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Monte Carlo validation metrics:", json.dumps(mc_stats, indent=2))

    # 3. Measured local performance benchmark figure + JSON
    with tempfile.TemporaryDirectory(prefix="cw_bench_") as btmp:
        btmp_path = Path(btmp)
        bm_results = run_benchmark_suite(
            quick=False, seed=2026, output_dir=btmp_path, render_plots=True
        )
        shutil.copy2(btmp_path / "benchmark_scaling.png", bench_dir / "benchmark_scaling.png")
        shutil.copy2(btmp_path / "benchmark_scaling.svg", bench_dir / "benchmark_scaling.svg")
        shutil.copy2(btmp_path / "benchmark_results.json", bench_dir / "benchmark_results.json")
        print("Saved measured benchmark plot ->", bench_dir / "benchmark_scaling.png")
        print("Benchmark summary JSON:\n", json.dumps(bm_results, indent=2))


if __name__ == "__main__":
    main()
