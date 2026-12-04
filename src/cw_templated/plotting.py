"""
Publication-Grade Scientific Visualization Suite for Continuous-Wave Calibration.

Generates both individual per-pulsar diagnostic plots and multi-panel O4 ensemble
summary figures (including log-safe asymmetric error bars and Gated vs. Ungated
glitch-mitigation comparisons). `matplotlib` is imported lazily so core numerical
modules and unit tests execute in minimal NumPy-only environments.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cw_templated.models import EnsembleCalibrationSummary, PulsarRecoverySeries

GPS_EPOCH_UTC = datetime.datetime(1980, 1, 6, 0, 0, 0, tzinfo=datetime.timezone.utc)
GPS_LEAP_SECONDS = 18  # UTC-GPS leap-second offset applicable across O4 (2023-2026)

# Cohesive publication palette (high contrast & Okabe-Ito colorblind-accessible)
COLOR_RECOVERED = "#0F3D75"  # Deep navy
COLOR_INJECTED = "#D81B60"  # Crimson magenta
COLOR_WEIGHTED_MEAN = "#E68A00"  # Warm amber
COLOR_GATED = "#0072B2"  # Okabe-Ito blue
COLOR_UNGATED = "#D55E00"  # Okabe-Ito vermilion
COLOR_ERR = "#9AA5B1"  # Cool silver-slate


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


def _configure_publication_style(plt: Any) -> None:
    """Apply consistent journal-style Matplotlib rcParams across all figure builders."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 240,
            "font.family": "serif",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11.5,
            "axes.xmargin": 0.03,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 5.5,
            "ytick.major.size": 5.5,
            "xtick.minor.size": 3.0,
            "ytick.minor.size": 3.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D9E2EC",
        }
    )


def _style_grid(ax: Any) -> None:
    """Render subtle major/minor background reference grids."""
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, color="#CBD2D9", alpha=0.8)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.4, color="#E4E7EB", alpha=0.7)


def _alternating_offsets(n_points: int) -> list[tuple[int, int, str]]:
    """Return staggered `(dx, dy, va)` label offsets preventing callout collisions."""
    pattern = [
        (0, 9, "bottom"),
        (0, -11, "top"),
        (5, 7, "bottom"),
        (-5, -10, "top"),
    ]
    return [pattern[i % len(pattern)] for i in range(n_points)]


def plot_pulsar_diagnostics(
    series: PulsarRecoverySeries, output_dir: str | Path
) -> dict[str, Path]:
    """
    Render the 3 core per-pulsar coherent time-series diagnostic figures:
      1. Cumulative SNR growth (Recovered vs. Expected)
      2. 3-panel Coherent Quadrature (`Cos`, `Sin`, `Phase`) evolution
      3. Cumulative Inverse-Variance Weighted `h0` convergence
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    _configure_publication_style(plt)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    utc_times = gps_to_utc_datetimes(series.gps_epochs)
    det = series.detector.value
    pid = series.pulsar.pulsar_id
    freq_label = f"{series.pulsar.f0_hz:.2f} Hz"
    kind_tag = "Binary" if series.pulsar.is_binary else "Isolated"
    header = f"{det} ({series.gating_mode.value}) — Pulsar {pid:02d} [{kind_tag}, {freq_label}]"

    saved: dict[str, Path] = {}

    # 1. Cumulative SNR time series
    fig1, ax1 = plt.subplots(figsize=(8.0, 4.8))
    ax1.errorbar(
        utc_times,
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
        utc_times,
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
    loc1 = mdates.AutoDateLocator()
    ax1.xaxis.set_major_locator(loc1)
    ax1.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc1))
    ax1.legend(loc="upper left")
    _style_grid(ax1)
    fig1.tight_layout()
    p_snr = out / f"{det}_pulsar_{pid:02d}_cumulative_snr.png"
    fig1.savefig(p_snr, bbox_inches="tight")
    plt.close(fig1)
    saved["snr"] = p_snr

    # 2. 3-Panel Quadrature (Cos / Sin / Phase) evolution
    fig2, axes = plt.subplots(3, 1, figsize=(8.6, 8.6), sharex=True)
    fig2.suptitle(
        f"{header}\nCoherent Quadrature & Phase Decomposition", fontsize=12.5, y=0.98
    )

    axes[0].errorbar(
        utc_times,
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
        label=r"Injected $h_0$",
    )
    axes[0].set_ylabel(r"$\hat{h}_{0,\cos}$")
    axes[0].legend(loc="best")
    _style_grid(axes[0])

    axes[1].errorbar(
        utc_times,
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
    axes[1].set_ylabel(r"$\hat{h}_{0,\sin}$")
    axes[1].legend(loc="best")
    _style_grid(axes[1])

    axes[2].errorbar(
        utc_times,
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
    loc2 = mdates.AutoDateLocator()
    axes[2].xaxis.set_major_locator(loc2)
    axes[2].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc2))
    axes[2].legend(loc="best")
    _style_grid(axes[2])

    fig2.align_ylabels(axes)
    fig2.tight_layout(rect=(0, 0, 1, 0.94))
    p_quad = out / f"{det}_pulsar_{pid:02d}_quadrature_phase.png"
    fig2.savefig(p_quad, bbox_inches="tight")
    plt.close(fig2)
    saved["quadrature"] = p_quad

    # 3. Cumulative Strain Amplitude Convergence
    fig3, ax3 = plt.subplots(figsize=(8.0, 4.8))
    ax3.errorbar(
        utc_times,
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
    ax3.set_ylabel(r"Strain Amplitude $h_0$")
    ax3.set_xlabel("Observation Time [UTC]")
    loc3 = mdates.AutoDateLocator()
    ax3.xaxis.set_major_locator(loc3)
    ax3.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc3))
    ax3.legend(loc="upper right")
    _style_grid(ax3)
    fig3.tight_layout()
    p_h0 = out / f"{det}_pulsar_{pid:02d}_strain_convergence.png"
    fig3.savefig(p_h0, bbox_inches="tight")
    plt.close(fig3)
    saved["strain"] = p_h0

    return saved


def plot_ensemble_summary_suite(
    summary: EnsembleCalibrationSummary, output_dir: str | Path
) -> dict[str, Path]:
    """
    Render the 2x2 flagship ensemble calibration dashboard figure across all pulsars
    for a `(detector, gating_mode)` run.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_publication_style(plt)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ordered = sorted(summary.results, key=lambda r: r.pulsar.f0_hz)
    pids = [r.pulsar.pulsar_id for r in ordered]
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
    f_span = (float(np.min(freqs)) * 0.85, float(np.max(freqs)) * 1.18)

    w_fd = summary.weighted_fractional_diff
    s_fd = summary.sigma_weighted_fractional_diff
    w_to = summary.weighted_time_offset_us
    s_to = summary.sigma_weighted_time_offset_us
    chi2_h0 = summary.reduced_chi2_amplitude

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.8))
    subtitle = (
        rf"Weighted $\langle \delta h_0 / h_0 \rangle = {w_fd:+.4f} \pm {s_fd:.4f}$"
        rf"   |   Weighted $\langle \Delta t \rangle = {w_to:+.2f} \pm {s_to:.2f}\ \mu\mathrm{{s}}$"
        rf"   |   $\chi^2_\nu(h_0) = {chi2_h0:.2f}$"
    )
    fig.suptitle(
        f"{summary.detector.full_name} [{mode}] — Coherent Templated CW Calibration Summary\n"
        f"{subtitle}",
        fontsize=13.5,
        y=0.98,
    )

    # Panel (a): Recovered vs Injected Strain Spectrum
    ax_a = axes[0, 0]
    yerr_h0 = logsafe_asymmetric_yerr(rec_h0, sig_h0)
    ax_a.errorbar(
        freqs,
        rec_h0,
        yerr=yerr_h0,
        fmt="s",
        markersize=6.5,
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
    for pid, fx, fy, (dx, dy, va) in zip(pids, freqs, rec_h0, offsets, strict=True):
        ax_a.annotate(
            f"P{pid}",
            xy=(fx, fy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.5,
        )
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(*f_span)
    ax_a.set_ylim(float(np.min(inj_h0)) * 0.35, float(np.max(inj_h0)) * 2.8)
    ax_a.set_title(r"(a) Multi-Pulsar Strain Spectrum $\hat{h}_0(f)$")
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
        markersize=6.0,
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
    # Place callout labels outward away from zero to avoid colliding with adjacent bars
    for pid, fx, fy in zip(pids, freqs, frac_diff, strict=True):
        dy, va = (9, "bottom") if fy >= 0.0 else (-11, "top")
        ax_b.annotate(
            f"P{pid}",
            xy=(fx, fy),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.5,
        )
    ax_b.set_xscale("log")
    ax_b.set_xlim(*f_span)
    bound_fd = max(0.22, float(np.max(np.abs(frac_diff) + sig_frac)) * 1.25)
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
        markersize=6.0,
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
    for pid, fx, fy, (dx, dy, va) in zip(pids, freqs, phases, offsets, strict=True):
        ax_c.annotate(
            f"P{pid}",
            xy=(fx, fy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.5,
        )
    ax_c.set_xscale("log")
    ax_c.set_xlim(*f_span)
    bound_ph = max(0.25, float(np.max(np.abs(phases) + sig_phases)) * 1.28)
    ax_c.set_ylim(-bound_ph, bound_ph)
    ax_c.set_title(r"(c) Coherent Relative Phase Residual $\Delta\phi(f)$")
    ax_c.set_xlabel("Frequency [Hz]")
    ax_c.set_ylabel("Phase Residual [radians]")
    ax_c.legend(loc="upper right")
    _style_grid(ax_c)

    # Panel (d): Timing Offset [microseconds]
    ax_d = axes[1, 1]
    ax_d.errorbar(
        freqs,
        toff,
        yerr=sig_toff,
        fmt="D",
        markersize=5.8,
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
    for pid, fx, fy, (dx, dy, va) in zip(pids, freqs, toff, offsets, strict=True):
        ax_d.annotate(
            f"P{pid}",
            xy=(fx, fy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.5,
        )
    ax_d.set_xscale("log")
    ax_d.set_xlim(*f_span)
    bound_to = max(80.0, float(np.max(np.abs(toff) + sig_toff)) * 1.22)
    ax_d.set_ylim(-bound_to, bound_to)
    ax_d.set_title(r"(d) Interferometer Timing Calibration Offset $\Delta t(f)$")
    ax_d.set_xlabel("Frequency [Hz]")
    ax_d.set_ylabel(r"Timing Offset [$\mu$s]")
    ax_d.legend(loc="upper right")
    _style_grid(ax_d)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    dashboard_png = out / f"{det}_{mode.lower()}_ensemble_overview.png"
    fig.savefig(dashboard_png, bbox_inches="tight")
    plt.close(fig)

    return {"ensemble_overview": dashboard_png}


def plot_gated_vs_ungated_comparison(
    ungated: EnsembleCalibrationSummary,
    gated: EnsembleCalibrationSummary,
    output_path: str | Path,
) -> Path:
    """
    Render a 2-panel Gated vs. Ungated glitch-mitigation comparison plot showing:
      - Top: Log-log Recovered `h0` (Ungated vs. Gated + Injected `h0`) with log-safe bars
      - Bottom: Matched-Filter SNR Gain (`SNR_Gated / SNR_Ungated`) across frequency
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _configure_publication_style(plt)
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
        2, 1, figsize=(9.6, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.65, 1.0]}
    )
    det_name = ungated.detector.full_name
    fig.suptitle(
        f"{det_name} — Gated vs. Ungated Templated CW Recovery Under Transient Glitches",
        fontsize=13,
        y=0.98,
    )

    # Apply slight multiplicative horizontal dodge on log-x so paired error bars remain distinct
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
    ax_top.set_ylabel(r"Strain Amplitude $h_0$")
    ax_top.set_ylim(float(np.min(inj_h0)) * 0.35, float(np.max(inj_h0)) * 3.0)
    ax_top.legend(loc="upper left", ncol=3)
    _style_grid(ax_top)

    gain_lbl = (
        r"Matched-Filter SNR Gain "
        r"($\mathrm{SNR}_{\mathrm{Gated}} / \mathrm{SNR}_{\mathrm{Ungated}}$)"
    )
    ax_bot.plot(
        freqs,
        snr_gain,
        "o-",
        color=COLOR_GATED,
        linewidth=1.8,
        markersize=6.5,
        label=gain_lbl,
    )
    ax_bot.axhline(1.0, color="#627D98", linestyle="--", linewidth=1.3, label="Parity (1.0x)")
    mean_gain = float(np.mean(snr_gain))
    ax_bot.axhline(
        mean_gain,
        color=COLOR_WEIGHTED_MEAN,
        linestyle="-.",
        linewidth=1.6,
        label=f"Mean SNR Improvement ({mean_gain:.2f}x)",
    )
    ax_bot.set_xscale("log")
    ax_bot.set_xlabel("Frequency [Hz]")
    ax_bot.set_ylabel("SNR Gain Ratio")
    ax_bot.legend(loc="best")
    _style_grid(ax_bot)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
