"""
Publication-Grade Scientific Visualization Suite for Continuous-Wave Calibration.

Generates per-pulsar coherent time-series diagnostics, multi-panel O4 ensemble
calibration summaries, controlled Gated vs. Ungated glitch-mitigation comparisons,
Monte Carlo statistical validation figures, and performance benchmark scaling plots.

`matplotlib` is imported lazily so core numerical modules execute in minimal NumPy-only
environments. All synthetic figures include unmistakable synthetic-data labeling.
"""

from __future__ import annotations

import datetime
import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cw_templated.models import EnsembleCalibrationSummary, PulsarRecoverySeries

GPS_EPOCH_UTC = datetime.datetime(1980, 1, 6, 0, 0, 0, tzinfo=datetime.timezone.utc)
GPS_LEAP_SECONDS = 18  # UTC-GPS leap-second offset applicable across O4 (2023-2026)

# Cohesive publication palette (high contrast & Okabe-Ito colorblind-accessible)
COLOR_RECOVERED = "#0F3D75"  # Deep navy
COLOR_INJECTED = "#C2185B"  # Crisp crimson
COLOR_WEIGHTED_MEAN = "#D97706"  # Warm amber
COLOR_GATED = "#0072B2"  # Okabe-Ito blue
COLOR_UNGATED = "#D55E00"  # Okabe-Ito vermilion
COLOR_ACCENT_TEAL = "#009E73"  # Okabe-Ito bluish-green
COLOR_ERR = "#829AB1"  # Cool slate
COLOR_TEXT_MUTED = "#486581"


def gps_to_utc_datetimes(gps_epochs: NDArray[np.int64]) -> list[datetime.datetime]:
    """Convert GPS integer epochs to timezone-naive UTC datetimes without requiring Astropy."""
    return [
        (GPS_EPOCH_UTC + datetime.timedelta(seconds=int(g) - GPS_LEAP_SECONDS)).replace(
            tzinfo=None
        )
        for g in gps_epochs
    ]


def logsafe_asymmetric_yerr(
    y: NDArray[np.float64],
    sigma: NDArray[np.float64],
    *,
    max_lower_fraction: float = 0.88,
    eps: float = 1e-32,
) -> NDArray[np.float64]:
    """
    Construct asymmetric `(2, N)` error-bar arrays safe for logarithmic y-axes so
    that `y - yerr_low` stays strictly positive even at modest SNR.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.abs(np.asarray(sigma, dtype=np.float64))
    if s_arr.ndim == 0:
        s_arr = np.full_like(y_arr, float(s_arr))
    low = np.minimum(s_arr, np.maximum(max_lower_fraction * y_arr, eps))
    low = np.minimum(low, np.maximum(y_arr - eps, eps))
    return np.vstack([low, s_arr])


def _import_mpl() -> tuple[Any, Any]:
    """Lazily initialize headless Agg Matplotlib pyplot and dates modules."""
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")
    mdates = importlib.import_module("matplotlib.dates")
    _configure_publication_style(plt)
    return plt, mdates


def _configure_publication_style(plt: Any) -> None:
    """Apply consistent journal-style Matplotlib rcParams across all figure builders."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 240,
            "font.family": "serif",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.labelsize": 11.0,
            "axes.edgecolor": "#334E68",
            "axes.linewidth": 0.9,
            "axes.xmargin": 0.03,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            "xtick.minor.size": 2.8,
            "ytick.minor.size": 2.8,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.facecolor": "white",
            "legend.edgecolor": "#BCCCDC",
            "svg.fonttype": "none",
        }
    )


def _style_grid(ax: Any) -> None:
    """Render subtle major/minor background reference grids."""
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, color="#CBD2D9", alpha=0.8)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.38, color="#E4E7EB", alpha=0.65)


def _format_utc_xaxis(ax: Any, mdates: Any) -> None:
    """Apply clean automatic UTC date ticks to a numeric date2num x-axis."""
    ax.xaxis_date()
    loc = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def _add_provenance_footer(fig: Any, *, is_synthetic: bool, extra_note: str = "") -> None:
    """Stamp an unmistakable provenance footer on synthetic or archive figures."""
    if is_synthetic:
        base = (
            "SYNTHETIC SIMULATION — Generated with AnalyticCWSimulatorBackend "
            "(not real LIGO detector strain data)"
        )
    else:
        base = "Archive Analysis — cw-templated-pipeline"
    text = f"{base}  |  {extra_note}" if extra_note else base
    fig.text(
        0.5,
        0.008,
        text,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=COLOR_TEXT_MUTED,
        style="italic",
    )


def _save_figure(fig: Any, png_path: Path, *, save_svg: bool = False) -> Path:
    """Save figure as high-DPI PNG and optionally companion vector SVG."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, bbox_inches="tight")
    if save_svg:
        fig.savefig(png_path.with_suffix(".svg"), bbox_inches="tight")
    return png_path


def _alternating_offsets(n_points: int) -> list[tuple[int, int, str]]:
    """Return staggered `(dx, dy, va)` label offsets preventing callout collisions."""
    pattern = [
        (0, 10, "bottom"),
        (0, -12, "top"),
        (5, 8, "bottom"),
        (-5, -11, "top"),
    ]
    return [pattern[i % len(pattern)] for i in range(n_points)]


def plot_pulsar_diagnostics(
    series: PulsarRecoverySeries,
    output_dir: str | Path,
    *,
    is_synthetic: bool = True,
    save_svg: bool = False,
) -> dict[str, Path]:
    """
    Render the 4 per-pulsar coherent time-series diagnostic figures matching the
    O4 hardware-injection monitoring workflow:
      1. Cumulative SNR growth (Recovered vs. Expected)
      2. 3-panel Coherent Quadrature (`Cos`, `Sin`, `Phase [rad]`) evolution
      3. Cumulative Inverse-Variance Weighted `h0` convergence
      4. Standalone Phase Residual `[degrees]` evolution
    """
    plt, mdates = _import_mpl()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    utc_times = gps_to_utc_datetimes(series.gps_epochs)
    x_dates: NDArray[np.float64] = np.asarray(mdates.date2num(utc_times), dtype=np.float64)

    det = series.detector.value
    pid = series.pulsar.pulsar_id
    freq_label = f"{series.pulsar.f0_hz:.2f} Hz"
    kind_tag = "Binary" if series.pulsar.is_binary else "Isolated"
    syn_prefix = "[SYNTHETIC] " if is_synthetic else ""
    header = (
        f"{syn_prefix}{det} ({series.gating_mode.value}) — "
        f"Pulsar {pid:02d} [{kind_tag}, {freq_label}]"
    )

    saved: dict[str, Path] = {}

    # 1. Cumulative SNR time series
    fig1, ax1 = plt.subplots(figsize=(8.2, 4.9))
    ax1.errorbar(
        x_dates,
        series.snr_cum,
        yerr=1.0,
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.0,
        capsize=2,
        linewidth=1.8,
        label="Recovered Matched-Filter SNR",
        zorder=3,
    )
    ax1.plot(
        x_dates,
        series.expected_snr_cum,
        color=COLOR_INJECTED,
        linewidth=2.0,
        linestyle="--",
        label="Expected Optimal SNR",
        zorder=4,
    )
    ax1.set_title(f"{header}\nCumulative Coherent Signal-to-Noise Ratio")
    ax1.set_ylabel("Cumulative SNR")
    ax1.set_xlabel("Observation Time [UTC]")
    _format_utc_xaxis(ax1, mdates)
    ax1.legend(loc="upper left")
    _style_grid(ax1)
    fig1.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_provenance_footer(fig1, is_synthetic=is_synthetic)
    p_snr = _save_figure(
        fig1, out / f"{det}_pulsar_{pid:02d}_cumulative_snr.png", save_svg=save_svg
    )
    plt.close(fig1)
    saved["snr"] = p_snr

    # 2. 3-Panel Quadrature (Cos / Sin / Phase) evolution
    fig2, axes = plt.subplots(3, 1, figsize=(8.6, 8.8), sharex=True)
    fig2.suptitle(
        f"{header}\nCoherent Quadrature & Phase Decomposition", fontsize=12.2, y=0.985
    )

    axes[0].errorbar(
        x_dates,
        series.h0_cos_cum,
        yerr=series.sigma_h0_cos_cum,
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.0,
        linewidth=1.6,
        label=r"Recovered $\hat{h}_{0,\cos}$",
    )
    axes[0].axhline(
        series.pulsar.h0,
        color=COLOR_INJECTED,
        linestyle="--",
        linewidth=1.8,
        label=rf"Injected $h_0 = {series.pulsar.h0:.2e}$",
    )
    axes[0].set_ylabel(r"$\hat{h}_{0,\cos}$ [strain]")
    axes[0].legend(loc="best")
    _style_grid(axes[0])

    axes[1].errorbar(
        x_dates,
        series.h0_sin_cum,
        yerr=series.sigma_h0_sin_cum,
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.0,
        linewidth=1.6,
        label=r"Recovered $\hat{h}_{0,\sin}$",
    )
    axes[1].axhline(
        0.0,
        color=COLOR_INJECTED,
        linestyle="--",
        linewidth=1.8,
        label="Injected Quadrature (0)",
    )
    axes[1].set_ylabel(r"$\hat{h}_{0,\sin}$ [strain]")
    axes[1].legend(loc="best")
    _style_grid(axes[1])

    axes[2].errorbar(
        x_dates,
        np.degrees(series.phase_rad_cum),
        yerr=np.degrees(series.sigma_phase_rad_cum),
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.0,
        linewidth=1.6,
        label=r"Recovered Phase $\Delta\phi$",
    )
    axes[2].axhline(
        0.0,
        color=COLOR_INJECTED,
        linestyle="--",
        linewidth=1.8,
        label="Zero Phase Residual",
    )
    axes[2].set_ylabel("Phase Residual [deg]")
    axes[2].set_xlabel("Observation Time [UTC]")
    _format_utc_xaxis(axes[2], mdates)
    axes[2].legend(loc="best")
    _style_grid(axes[2])

    fig2.align_ylabels(axes)
    fig2.tight_layout(rect=(0.0, 0.03, 1.0, 0.94))
    _add_provenance_footer(fig2, is_synthetic=is_synthetic)
    p_quad = _save_figure(
        fig2, out / f"{det}_pulsar_{pid:02d}_quadrature_phase.png", save_svg=save_svg
    )
    plt.close(fig2)
    saved["quadrature"] = p_quad

    # 3. Cumulative Strain Amplitude Convergence
    fig3, ax3 = plt.subplots(figsize=(8.2, 4.9))
    ax3.errorbar(
        x_dates,
        series.h0_cum,
        yerr=series.sigma_h0_cum,
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.0,
        linewidth=1.8,
        label=r"Cumulative Inverse-Variance $\hat{h}_0$",
    )
    ax3.axhline(
        series.pulsar.h0,
        color=COLOR_INJECTED,
        linewidth=2.0,
        linestyle="--",
        label=rf"Injected $h_0 = {series.pulsar.h0:.2e}$",
    )
    ax3.set_ylim(series.pulsar.h0 * 0.45, series.pulsar.h0 * 1.65)
    ax3.set_title(f"{header}\nCumulative Strain Amplitude Convergence")
    ax3.set_ylabel(r"Characteristic Strain $h_0$")
    ax3.set_xlabel("Observation Time [UTC]")
    _format_utc_xaxis(ax3, mdates)
    ax3.legend(loc="upper right")
    _style_grid(ax3)
    fig3.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_provenance_footer(fig3, is_synthetic=is_synthetic)
    p_h0 = _save_figure(
        fig3, out / f"{det}_pulsar_{pid:02d}_strain_convergence.png", save_svg=save_svg
    )
    plt.close(fig3)
    saved["strain"] = p_h0

    # 4. Standalone Phase Residual [degrees]
    fig4, ax4 = plt.subplots(figsize=(8.2, 4.6))
    ax4.errorbar(
        x_dates,
        np.degrees(series.phase_rad_cum),
        yerr=np.degrees(series.sigma_phase_rad_cum),
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.0,
        linewidth=1.8,
        label=r"Recovered Phase $\Delta\phi$",
    )
    ax4.axhline(
        0.0,
        color=COLOR_INJECTED,
        linewidth=2.0,
        linestyle="--",
        label="Injected Phase (0 deg)",
    )
    ax4.set_title(f"{header}\nCumulative Phase Residual")
    ax4.set_ylabel("Phase Residual [deg]")
    ax4.set_xlabel("Observation Time [UTC]")
    _format_utc_xaxis(ax4, mdates)
    ax4.legend(loc="best")
    _style_grid(ax4)
    fig4.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_provenance_footer(fig4, is_synthetic=is_synthetic)
    p_phase = _save_figure(
        fig4, out / f"{det}_pulsar_{pid:02d}_phase_degrees.png", save_svg=save_svg
    )
    plt.close(fig4)
    saved["phase_deg"] = p_phase

    return saved


def plot_ensemble_summary_suite(
    summary: EnsembleCalibrationSummary,
    output_dir: str | Path,
    *,
    is_synthetic: bool = True,
    save_svg: bool = False,
) -> dict[str, Path]:
    """
    Render the 2x2 flagship ensemble calibration dashboard figure across all pulsars
    for a `(detector, gating_mode)` run.
    """
    plt, _ = _import_mpl()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ordered = sorted(summary.results, key=lambda r: r.pulsar.f0_hz)
    pids = [r.pulsar.pulsar_id for r in ordered]
    is_bin = [r.pulsar.is_binary for r in ordered]
    freqs = np.array([r.pulsar.f0_hz for r in ordered], dtype=np.float64)
    inj_h0 = np.array([r.pulsar.h0 for r in ordered], dtype=np.float64)
    rec_h0 = np.array([r.final_h0 for r in ordered], dtype=np.float64)
    sig_h0 = np.array([r.final_sigma_h0 for r in ordered], dtype=np.float64)
    frac_diff = np.array([r.fractional_h0_diff for r in ordered], dtype=np.float64)
    sig_frac = np.array([r.sigma_fractional_h0_diff for r in ordered], dtype=np.float64)
    phases = np.array([r.final_phase_rad for r in ordered], dtype=np.float64)
    sig_phases = np.array([r.final_sigma_phase_rad for r in ordered], dtype=np.float64)
    toff = np.array([r.time_offset_us for r in ordered], dtype=np.float64)
    sig_toff = np.array([r.sigma_time_offset_us for r in ordered], dtype=np.float64)
    offsets = _alternating_offsets(len(ordered))

    det = summary.detector.value
    mode = summary.gating_mode.value
    f_span = (float(np.min(freqs)) * 0.82, float(np.max(freqs)) * 1.22)

    w_fd = summary.weighted_fractional_diff
    s_fd = summary.sigma_weighted_fractional_diff
    w_to = summary.weighted_time_offset_us
    s_to = summary.sigma_weighted_time_offset_us
    chi2_h0 = summary.reduced_chi2_amplitude
    chi2_ph = summary.reduced_chi2_phase

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2))
    syn_prefix = "[SYNTHETIC] " if is_synthetic else ""
    subtitle = (
        rf"Weighted $\langle \delta h_0 / h_0 \rangle = {w_fd:+.4f} \pm {s_fd:.4f}$"
        rf"   |   Weighted $\langle \Delta t \rangle = {w_to:+.2f} \pm {s_to:.2f}\ \mu\mathrm{{s}}$"
        rf"   |   $\chi^2_\nu(h_0) = {chi2_h0:.2f}$, $\chi^2_\nu(\Delta\phi) = {chi2_ph:.2f}$"
    )
    fig.suptitle(
        f"{syn_prefix}{summary.detector.full_name} [{mode}] — "
        f"Coherent Templated CW Calibration Summary\n{subtitle}",
        fontsize=13.0,
        y=0.985,
    )

    # Panel (a): Recovered vs Injected Strain Spectrum
    ax_a = axes[0, 0]
    yerr_h0 = logsafe_asymmetric_yerr(rec_h0, sig_h0)
    ax_a.errorbar(
        freqs,
        rec_h0,
        yerr=yerr_h0,
        fmt="s",
        markersize=6.4,
        markerfacecolor="none",
        markeredgewidth=1.6,
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.1,
        capsize=3,
        label=r"Recovered $\hat{h}_0 \pm 1\sigma$",
        zorder=3,
    )
    ax_a.plot(
        freqs,
        inj_h0,
        "x",
        markersize=8.0,
        markeredgewidth=1.8,
        color=COLOR_INJECTED,
        label=r"Injected $h_0$",
        zorder=4,
    )
    for pid, bflag, fx, fy, (dx, dy, va) in zip(
        pids, is_bin, freqs, rec_h0, offsets, strict=True
    ):
        tag = f"P{pid}*" if bflag else f"P{pid}"
        ax_a.annotate(
            tag,
            xy=(fx, fy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.3,
        )
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(*f_span)
    ax_a.set_ylim(float(np.min(inj_h0)) * 0.35, float(np.max(inj_h0)) * 2.8)
    ax_a.set_title(r"(a) Multi-Pulsar Strain Spectrum $\hat{h}_0(f)$  (* = binary)")
    ax_a.set_xlabel("Frequency [Hz]")
    ax_a.set_ylabel(r"Characteristic Strain $h_0$")
    ax_a.legend(loc="upper left")
    _style_grid(ax_a)

    # Panel (b): Fractional Strain Difference
    ax_b = axes[0, 1]
    ax_b.errorbar(
        freqs,
        frac_diff,
        yerr=sig_frac,
        fmt="o",
        markersize=5.8,
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.2,
        capsize=3,
        label=r"$(\hat{h}_0 - h_{0,\mathrm{inj}}) / h_{0,\mathrm{inj}}$",
        zorder=3,
    )
    ax_b.axhline(
        0.0, color=COLOR_INJECTED, linestyle="--", linewidth=1.6, label="Zero Bias Reference"
    )
    ax_b.axhline(
        w_fd,
        color=COLOR_WEIGHTED_MEAN,
        linestyle="-.",
        linewidth=1.8,
        label=rf"Weighted Mean ({w_fd:+.4f} $\pm$ {s_fd:.4f})",
    )
    ax_b.axhspan(w_fd - s_fd, w_fd + s_fd, color=COLOR_WEIGHTED_MEAN, alpha=0.16)
    for idx_p, (pid, fx, fy, sy) in enumerate(zip(pids, freqs, frac_diff, sig_frac, strict=True)):
        dy, va = (10, "bottom") if fy >= 0.0 else (-12, "top")
        dx = -5 if (idx_p % 2 == 0) else 5
        anchor_y = fy + sy if fy >= 0.0 else fy - sy
        ax_b.annotate(
            f"P{pid}",
            xy=(fx, anchor_y),
            xytext=(dx, dy * 0.65),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.2,
        )
    ax_b.set_xscale("log")
    ax_b.set_xlim(*f_span)
    bound_fd = max(0.16, float(np.max(np.abs(frac_diff) + sig_frac)) * 1.32)
    ax_b.set_ylim(-bound_fd, bound_fd)
    ax_b.set_title("(b) Fractional Strain Amplitude Calibration Residual")
    ax_b.set_xlabel("Frequency [Hz]")
    ax_b.set_ylabel(r"Fractional Residual $\delta h_0 / h_0$")
    ax_b.legend(loc="upper right")
    _style_grid(ax_b)

    # Panel (c): Coherent Phase Residual
    ax_c = axes[1, 0]
    ax_c.errorbar(
        freqs,
        phases,
        yerr=sig_phases,
        fmt="s",
        markersize=5.8,
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.2,
        capsize=3,
        label=r"Recovered Phase $\Delta\phi$",
        zorder=3,
    )
    ax_c.axhline(
        0.0, color=COLOR_INJECTED, linestyle="--", linewidth=1.6, label="Injected Phase (0 rad)"
    )
    for pid, fx, fy, sy in zip(pids, freqs, phases, sig_phases, strict=True):
        dy, va = (7, "bottom") if fy >= 0.0 else (-9, "top")
        anchor_y = fy + sy if fy >= 0.0 else fy - sy
        ax_c.annotate(
            f"P{pid}",
            xy=(fx, anchor_y),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.3,
        )
    ax_c.set_xscale("log")
    ax_c.set_xlim(*f_span)
    bound_ph = max(0.18, float(np.max(np.abs(phases) + sig_phases)) * 1.35)
    ax_c.set_ylim(-bound_ph, bound_ph)
    ax_c.set_title(r"(c) Coherent Relative Phase Residual $\Delta\phi(f)$")
    ax_c.set_xlabel("Frequency [Hz]")
    ax_c.set_ylabel("Phase Residual [rad]")
    ax_c.legend(loc="upper right")
    _style_grid(ax_c)

    # Panel (d): Timing Offset [microseconds]
    ax_d = axes[1, 1]
    ax_d.errorbar(
        freqs,
        toff,
        yerr=sig_toff,
        fmt="D",
        markersize=5.6,
        color=COLOR_RECOVERED,
        ecolor=COLOR_ERR,
        elinewidth=1.2,
        capsize=3,
        label=r"Timing Offset $\Delta t = \Delta\phi / (2\pi f_0)$",
        zorder=3,
    )
    ax_d.axhline(
        0.0, color=COLOR_INJECTED, linestyle="--", linewidth=1.6, label="Zero Timing Offset"
    )
    ax_d.axhline(
        w_to,
        color=COLOR_WEIGHTED_MEAN,
        linestyle="-.",
        linewidth=1.8,
        label=rf"Weighted Mean ({w_to:+.1f} $\pm$ {s_to:.1f} $\mu$s)",
    )
    ax_d.axhspan(w_to - s_to, w_to + s_to, color=COLOR_WEIGHTED_MEAN, alpha=0.16)
    # Keep high-frequency precision readable even when the lowest-frequency pulsar has wider sigma
    q_bound = float(np.percentile(np.abs(toff) + sig_toff, 85))
    max_point = float(np.max(np.abs(toff)))
    full_bound = float(np.max(np.abs(toff) + sig_toff)) * 1.25
    bound_to = max(60.0, min(full_bound, max(q_bound * 2.2, max_point * 1.35)))
    for idx_p, (pid, fx, fy, sy) in enumerate(zip(pids, freqs, toff, sig_toff, strict=True)):
        dy, va = (6, "bottom") if fy >= 0.0 else (-8, "top")
        dx = -4 if (idx_p % 2 == 0) else 4
        raw_y = fy + (sy if fy >= 0.0 else -sy)
        anchor_y = float(np.clip(raw_y, -bound_to * 0.78, bound_to * 0.78))
        ax_d.annotate(
            f"P{pid}",
            xy=(fx, anchor_y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.2,
        )
    ax_d.set_xscale("log")
    ax_d.set_xlim(*f_span)
    ax_d.set_ylim(-bound_to, bound_to)
    ax_d.set_title(r"(d) Interferometer Timing Calibration Offset $\Delta t(f)$")
    ax_d.set_xlabel("Frequency [Hz]")
    ax_d.set_ylabel(r"Timing Offset [$\mu$s]")
    ax_d.legend(loc="upper right")
    _style_grid(ax_d)

    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    _add_provenance_footer(fig, is_synthetic=is_synthetic)
    dashboard_png = _save_figure(
        fig, out / f"{det}_{mode.lower()}_ensemble_overview.png", save_svg=save_svg
    )
    plt.close(fig)

    return {"ensemble_overview": dashboard_png}


def plot_gated_vs_ungated_comparison(
    ungated: EnsembleCalibrationSummary,
    gated: EnsembleCalibrationSummary,
    output_path: str | Path,
    *,
    is_synthetic: bool = True,
    save_svg: bool = False,
) -> Path:
    """
    Render a 2-panel controlled Gated vs. Ungated glitch-mitigation comparison plot:
      - Top: Log-log Recovered `h0` (Ungated vs. Gated + Injected `h0`) with log-safe bars
      - Bottom: Matched-Filter SNR Ratio (`SNR_Gated / SNR_Ungated`) across frequency
    """
    plt, _ = _import_mpl()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    u_map = {r.pulsar.pulsar_id: r for r in ungated.results}
    g_map = {r.pulsar.pulsar_id: r for r in gated.results}
    common_ids = sorted(
        set(u_map.keys()) & set(g_map.keys()), key=lambda i: u_map[i].pulsar.f0_hz
    )

    freqs = np.array([u_map[i].pulsar.f0_hz for i in common_ids], dtype=np.float64)
    inj_h0 = np.array([u_map[i].pulsar.h0 for i in common_ids], dtype=np.float64)

    u_h0 = np.array([u_map[i].final_h0 for i in common_ids], dtype=np.float64)
    u_sig = np.array([u_map[i].final_sigma_h0 for i in common_ids], dtype=np.float64)
    g_h0 = np.array([g_map[i].final_h0 for i in common_ids], dtype=np.float64)
    g_sig = np.array([g_map[i].final_sigma_h0 for i in common_ids], dtype=np.float64)
    snr_gain = np.array(
        [g_map[i].final_snr / max(u_map[i].final_snr, 1e-12) for i in common_ids],
        dtype=np.float64,
    )

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9.8, 8.4), sharex=True, gridspec_kw={"height_ratios": [1.65, 1.0]}
    )
    det_name = ungated.detector.full_name
    syn_prefix = "[SYNTHETIC] " if is_synthetic else ""
    fig.suptitle(
        f"{syn_prefix}{det_name} — Controlled Gated vs. Ungated CW Recovery "
        f"(Inverse-Tukey Glitch Excision)",
        fontsize=12.6,
        y=0.985,
    )

    ax_top.errorbar(
        freqs * 0.982,
        u_h0,
        yerr=logsafe_asymmetric_yerr(u_h0, u_sig),
        fmt="v",
        markersize=7.0,
        markerfacecolor="none",
        markeredgewidth=1.5,
        color=COLOR_UNGATED,
        ecolor=COLOR_UNGATED,
        elinewidth=1.0,
        capsize=3,
        label=r"Recovered $\hat{h}_0$ (Ungated)",
        zorder=2,
    )
    ax_top.errorbar(
        freqs * 1.018,
        g_h0,
        yerr=logsafe_asymmetric_yerr(g_h0, g_sig),
        fmt="^",
        markersize=7.0,
        markerfacecolor="none",
        markeredgewidth=1.5,
        color=COLOR_GATED,
        ecolor=COLOR_GATED,
        elinewidth=1.0,
        capsize=3,
        label=r"Recovered $\hat{h}_0$ (Gated)",
        zorder=3,
    )
    ax_top.plot(
        freqs,
        inj_h0,
        "x",
        markersize=8.5,
        markeredgewidth=1.9,
        color="#102A43",
        label=r"Injected $h_0$",
        zorder=4,
    )
    for pid, fx, fy in zip(common_ids, freqs, inj_h0, strict=True):
        ax_top.annotate(
            f"P{pid}",
            xy=(fx, fy),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax_top.set_xscale("log")
    ax_top.set_yscale("log")
    ax_top.set_ylabel(r"Characteristic Strain $h_0$")
    ax_top.set_ylim(float(np.min(inj_h0)) * 0.35, float(np.max(inj_h0)) * 3.0)
    ax_top.legend(loc="upper left", ncol=3)
    _style_grid(ax_top)

    gain_lbl = (
        r"Matched-Filter SNR Ratio "
        r"($\mathrm{SNR}_{\mathrm{Gated}} / \mathrm{SNR}_{\mathrm{Ungated}}$)"
    )
    ax_bot.plot(
        freqs,
        snr_gain,
        "o-",
        color=COLOR_GATED,
        linewidth=1.8,
        markersize=6.2,
        label=gain_lbl,
    )
    ax_bot.axhline(1.0, color="#627D98", linestyle="--", linewidth=1.3, label="Parity (1.00x)")
    mean_gain = float(np.mean(snr_gain))
    ax_bot.axhline(
        mean_gain,
        color=COLOR_WEIGHTED_MEAN,
        linestyle="-.",
        linewidth=1.6,
        label=f"Mean SNR Ratio ({mean_gain:.2f}x)",
    )
    ax_bot.set_xscale("log")
    ax_bot.set_xlabel("Frequency [Hz]")
    ax_bot.set_ylabel("SNR Ratio (Gated / Ungated)")
    ax_bot.legend(loc="best")
    _style_grid(ax_bot)

    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))
    _add_provenance_footer(
        fig,
        is_synthetic=is_synthetic,
        extra_note="Paired signal + noise + time-domain glitch realizations",
    )
    _save_figure(fig, out, save_svg=save_svg)
    plt.close(fig)
    return out


def plot_statistical_validation(
    z_cos: NDArray[np.float64],
    z_sin: NDArray[np.float64],
    z_h0: NDArray[np.float64],
    z_phase: NDArray[np.float64],
    epoch_counts: Sequence[int],
    mean_snr_by_n: Sequence[float],
    expected_snr_by_n: Sequence[float],
    output_path: str | Path,
    *,
    seed: int = 2026,
    save_svg: bool = False,
) -> Path:
    """
    Render a 2-panel Monte Carlo statistical validation figure verifying:
      - (a) Pull (z-score) calibration of `h0_cos`, `h0_sin`, `h0`, and `Delta phi` vs N(0, 1)
      - (b) Coherent SNR scaling proportional to `sqrt(N_SFT)`
    """
    plt, _ = _import_mpl()
    out = Path(output_path)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.0, 5.2))
    fig.suptitle(
        f"[SYNTHETIC] Monte Carlo Statistical Verification "
        f"(N_trials = {z_cos.size}, seed = {seed})",
        fontsize=12.8,
        y=0.98,
    )

    # Panel (a): Pull distribution vs Unit Normal
    x_grid = np.linspace(-4.0, 4.0, 250)
    unit_normal = np.exp(-0.5 * np.square(x_grid)) / np.sqrt(2.0 * np.pi)
    bins = np.linspace(-4.0, 4.0, 25)

    lbl_cos = (
        rf"$z(\hat{{h}}_{{0,\cos}})$ "
        rf"($\mu={np.mean(z_cos):+.2f}$, $\sigma={np.std(z_cos, ddof=1):.2f}$)"
    )
    lbl_ph = (
        rf"$z(\Delta\phi)$ "
        rf"($\mu={np.mean(z_phase):+.2f}$, $\sigma={np.std(z_phase, ddof=1):.2f}$)"
    )
    ax_a.hist(
        z_cos,
        bins=bins,
        density=True,
        alpha=0.35,
        color=COLOR_GATED,
        edgecolor=COLOR_GATED,
        label=lbl_cos,
    )
    ax_a.hist(
        z_phase,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2.0,
        color=COLOR_UNGATED,
        label=lbl_ph,
    )
    ax_a.plot(
        x_grid,
        unit_normal,
        "k--",
        linewidth=1.8,
        label=r"Standard Normal $\mathcal{N}(0, 1)$",
    )
    cov_cos_1s = float(np.mean(np.abs(z_cos) <= 1.0)) * 100.0
    cov_ph_1s = float(np.mean(np.abs(z_phase) <= 1.0)) * 100.0
    cov_h0_1s = float(np.mean(np.abs(z_h0) <= 1.0)) * 100.0
    cov_sin_1s = float(np.mean(np.abs(z_sin) <= 1.0)) * 100.0
    ax_a.text(
        0.03,
        0.96,
        f"1σ Empirical Coverage (ideal 68.3%):\n"
        f"  cos: {cov_cos_1s:.1f}%  |  sin: {cov_sin_1s:.1f}%\n"
        f"  h0:  {cov_h0_1s:.1f}%  |  phase: {cov_ph_1s:.1f}%",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BCCCDC"},
    )
    ax_a.set_title("(a) Standardized Pull Distribution (Uncertainty Calibration)")
    ax_a.set_xlabel(
        r"Standardized Residual $z = (\hat{\theta} - \theta_{\mathrm{true}}) / \hat{\sigma}_\theta$"
    )
    ax_a.set_ylabel("Probability Density")
    ax_a.set_xlim(-4.0, 4.0)
    ax_a.set_ylim(0.0, 0.58)
    ax_a.legend(loc="upper right", fontsize=8.8)
    _style_grid(ax_a)

    # Panel (b): Coherent SNR scaling vs sqrt(N_SFT)
    n_arr = np.asarray(epoch_counts, dtype=np.float64)
    snr_arr = np.asarray(mean_snr_by_n, dtype=np.float64)
    exp_arr = np.asarray(expected_snr_by_n, dtype=np.float64)
    scale_coeff = float(np.exp(np.mean(np.log(exp_arr / np.sqrt(n_arr)))))
    ref_sqrt = scale_coeff * np.sqrt(n_arr)

    ax_b.plot(
        n_arr,
        snr_arr,
        "o-",
        color=COLOR_RECOVERED,
        linewidth=2.0,
        markersize=6.5,
        label="Recovered Mean SNR",
    )
    ax_b.plot(
        n_arr,
        exp_arr,
        "s--",
        color=COLOR_INJECTED,
        linewidth=1.8,
        markersize=5.5,
        label="Expected SNR ($h_0 / \\hat{\\sigma}_{h_0}$)",
    )
    ax_b.plot(
        n_arr,
        ref_sqrt,
        ":",
        color=COLOR_ACCENT_TEAL,
        linewidth=2.0,
        label=r"Ideal $\propto \sqrt{N_{\mathrm{SFT}}}$ Reference",
    )
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_title(r"(b) Coherent SNR Scaling with Integrated SFT Count $N_{\mathrm{SFT}}$")
    ax_b.set_xlabel(r"Number of Coherently Integrated 1800 s SFTs ($N_{\mathrm{SFT}}$)")
    ax_b.set_ylabel("Matched-Filter SNR")
    ax_b.legend(loc="upper left")
    _style_grid(ax_b)

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    _add_provenance_footer(
        fig, is_synthetic=True, extra_note="Monte Carlo Gaussian stationary-noise ensemble"
    )
    _save_figure(fig, out, save_svg=save_svg)
    plt.close(fig)
    return out


def plot_benchmark_results(
    benchmark_data: Mapping[str, Any],
    output_path: str | Path,
    *,
    save_svg: bool = False,
) -> Path:
    """
    Render a 2x2 reproducible performance scaling figure from measured benchmark results:
      - (a) Cumulative IVW: O(N) vectorized `cumsum` vs. O(N^2) prefix reference
      - (b) Segment containment: O(N log M) `SegmentIndex` vs. O(N * M) brute-force
      - (c) End-to-end matched-filter runtime scaling with SFT count
      - (d) Serial vs. ProcessPoolExecutor scaling across pulsar catalogs
    """
    plt, _ = _import_mpl()
    out = Path(output_path)

    ivw = benchmark_data["ivw_accumulation"]
    seg = benchmark_data["segment_containment"]
    sft_scale = benchmark_data["sft_scaling"]
    par = benchmark_data["parallel_scaling"]
    env_info = benchmark_data.get("environment", {})
    hw_str = f"{env_info.get('platform', 'local')} | Python {env_info.get('python_version', '')}"

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.6))
    fig.suptitle(
        f"[SYNTHETIC BENCHMARK] Measured Local Computational Scaling\n{hw_str}",
        fontsize=12.6,
        y=0.985,
    )

    # (a) IVW accumulation
    ax_a = axes[0, 0]
    n_ivw = [row["n_epochs"] for row in ivw]
    t_vec = [row["vectorized_ms"] for row in ivw]
    t_naive = [row["naive_ms"] for row in ivw]
    ax_a.plot(
        n_ivw,
        t_naive,
        "s--",
        color=COLOR_UNGATED,
        linewidth=1.8,
        label=r"Reference $O(N^2)$ Prefix Loop",
    )
    ax_a.plot(
        n_ivw,
        t_vec,
        "o-",
        color=COLOR_GATED,
        linewidth=2.0,
        label=r"Vectorized $O(N)$ cumsum",
    )
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_title("(a) Cumulative Inverse-Variance Accumulation")
    ax_a.set_xlabel("Number of SFT Epochs $N$")
    ax_a.set_ylabel("Wall-Clock Time [ms]")
    ax_a.legend(loc="upper left")
    _style_grid(ax_a)

    # (b) Segment containment
    ax_b = axes[0, 1]
    n_seg = [row["n_queries"] for row in seg]
    t_idx = [row["indexed_ms"] for row in seg]
    t_brute = [row["bruteforce_ms"] for row in seg]
    ax_b.plot(
        n_seg,
        t_brute,
        "s--",
        color=COLOR_UNGATED,
        linewidth=1.8,
        label=r"Brute-Force $O(N \cdot M)$ Scan",
    )
    ax_b.plot(
        n_seg,
        t_idx,
        "o-",
        color=COLOR_GATED,
        linewidth=2.0,
        label=r"SegmentIndex $O(N \log M)$",
    )
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_title("(b) Active Injection Segment Containment")
    ax_b.set_xlabel("Number of Epoch Queries $N$")
    ax_b.set_ylabel("Wall-Clock Time [ms]")
    ax_b.legend(loc="upper left")
    _style_grid(ax_b)

    # (c) SFT runtime scaling
    ax_c = axes[1, 0]
    n_sfts = [row["n_sfts"] for row in sft_scale]
    t_mf = [row["matched_filter_ms"] for row in sft_scale]
    mem_mb = [row["peak_memory_mb"] for row in sft_scale]
    ax_c.plot(
        n_sfts, t_mf, "o-", color=COLOR_RECOVERED, linewidth=2.0, label="Matched Filter [ms]"
    )
    ax_c.set_title("(c) Matched-Filter Runtime & Peak Memory vs. SFT Count")
    ax_c.set_xlabel("SFT Count per Pulsar ($N_{\\mathrm{SFT}}$)")
    ax_c.set_ylabel("Wall-Clock Time [ms]", color=COLOR_RECOVERED)
    ax_c2 = ax_c.twinx()
    ax_c2.plot(
        n_sfts, mem_mb, "^--", color=COLOR_ACCENT_TEAL, linewidth=1.7, label="Peak Memory [MB]"
    )
    ax_c2.set_ylabel("Peak Traced Memory [MB]", color=COLOR_ACCENT_TEAL)
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    _style_grid(ax_c)

    # (d) Parallel worker scaling
    ax_d = axes[1, 1]
    workers = [row["workers"] for row in par]
    t_par = [row["wall_time_s"] for row in par]
    ax_d.bar(
        [str(w) for w in workers],
        t_par,
        color=[COLOR_RECOVERED if w == 1 else COLOR_GATED for w in workers],
        width=0.55,
        edgecolor="#102A43",
    )
    for idx_w, val in enumerate(t_par):
        ax_d.text(
            idx_w, val + max(t_par) * 0.025, f"{val:.2f}s", ha="center", va="bottom", fontsize=9.2
        )
    ax_d.set_ylim(0.0, max(t_par) * 1.18)
    ax_d.set_title("(d) Multi-Pulsar Ensemble Analysis: Serial vs. Multiprocessing")
    ax_d.set_xlabel("Worker Processes")
    ax_d.set_ylabel("Wall-Clock Time [s]")
    _style_grid(ax_d)

    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    _add_provenance_footer(
        fig,
        is_synthetic=True,
        extra_note="Local workstation measurements (not LIGO production-cluster benchmarks)",
    )
    _save_figure(fig, out, save_svg=save_svg)
    plt.close(fig)
    return out
