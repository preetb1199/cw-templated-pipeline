#!/usr/bin/env python3
"""
Deterministically generate the publication-grade pipeline architecture diagram
(`docs/assets/architecture/pipeline_architecture.{png,svg}`).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    *,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0f172a",
    badge: str | None = None,
    badge_color: str = "#1d4ed8",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(box)

    if badge is not None:
        badge_w = min(w * 0.48, 0.11)
        badge_box = FancyBboxPatch(
            (x + 0.010, y + h - 0.036),
            badge_w,
            0.026,
            boxstyle="round,pad=0.003,rounding_size=0.008",
            facecolor=badge_color,
            edgecolor="none",
            zorder=4,
        )
        ax.add_patch(badge_box)
        ax.text(
            x + 0.010 + badge_w / 2.0,
            y + h - 0.023,
            badge,
            fontsize=6.9,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=5,
        )
        title_y = y + h - 0.056
    else:
        title_y = y + h - 0.028

    ax.text(
        x + w / 2.0,
        title_y,
        title,
        fontsize=9.2,
        fontweight="bold",
        color=title_color,
        ha="center",
        va="top",
        zorder=5,
    )
    title_lines = title.count("\n") + 1
    body_y = title_y - (0.032 if title_lines == 1 else 0.058)
    body = "\n".join(lines)
    ax.text(
        x + w / 2.0,
        body_y,
        body,
        fontsize=7.6,
        color="#334155",
        ha="center",
        va="top",
        linespacing=1.36,
        zorder=5,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#475569",
    rad: float = 0.0,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.0,head_width=3.6",
        color=color,
        linewidth=1.6,
        zorder=6,
    )
    ax.add_patch(arrow)


def generate_architecture_diagram(output_dir: Path) -> None:
    """Render the end-to-end CW templated matched-filter architecture diagram."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14.0, 7.0), dpi=220)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Header banner
    ax.text(
        0.5,
        0.968,
        "CW Templated Matched-Filter Pipeline — Architecture & Scientific Data Flow",
        fontsize=14.2,
        fontweight="bold",
        color="#0f172a",
        ha="center",
        va="top",
    )
    ax.text(
        0.5,
        0.924,
        (
            "Coherent Frequency-Domain Recovery of Continuous-Wave Hardware "
            "Injections (LIGO O4 / Baxi et al. 2026)"
        ),
        fontsize=9.3,
        color="#475569",
        ha="center",
        va="top",
    )

    # Four stage panels with clear horizontal gutters for arrows
    stage_specs = [
        (0.012, 0.214, "1. INPUTS & TEMPLATING", "#eff6ff", "#bfdbfe"),
        (0.262, 0.232, "2. COHERENT MATCHED FILTER", "#f0fdf4", "#bbf7d0"),
        (0.530, 0.214, "3. CUMULATIVE ESTIMATION", "#fefce8", "#fde68a"),
        (0.780, 0.208, "4. MONITORING & OUTPUTS", "#faf5ff", "#e9d5ff"),
    ]
    for sx, sw, label, bg, border in stage_specs:
        panel = FancyBboxPatch(
            (sx, 0.082),
            sw,
            0.798,
            boxstyle="round,pad=0.005,rounding_size=0.018",
            facecolor=bg,
            edgecolor=border,
            linewidth=1.2,
            zorder=1,
        )
        ax.add_patch(panel)
        ax.text(
            sx + sw / 2.0,
            0.864,
            label,
            fontsize=8.1,
            fontweight="bold",
            color="#334155",
            ha="center",
            va="top",
            zorder=2,
        )

    # Stage 1 boxes (y: 0.618..0.822, 0.365..0.569, 0.106..0.310)
    _draw_box(
        ax,
        0.025,
        0.618,
        0.188,
        0.204,
        "Detector SFT Stream",
        [
            "H1 / L1 narrowband SFTs",
            "T_SFT = 1800 s (Gated & Ungated)",
            "Science-segment filtering",
            "O(N log M) bisection (segments.py)",
        ],
        facecolor="white",
        edgecolor="#2563eb",
        badge="REAL / SYNTH",
        badge_color="#2563eb",
    )
    _draw_box(
        ax,
        0.025,
        0.365,
        0.188,
        0.204,
        "Injection Catalog",
        [
            "18 O4 CW sources (12–2991 Hz)",
            "16 isolated + 2 binary (Sco X-1-like)",
            "Spin-down, sky pos., polarization",
            "JSON / CFG loader (models.py)",
        ],
        facecolor="white",
        edgecolor="#2563eb",
        badge="18 PULSARS",
        badge_color="#0284c7",
    )
    _draw_box(
        ax,
        0.025,
        0.106,
        0.188,
        0.204,
        "Signal Template Engine",
        [
            "LALSuite MFDv5 (production)",
            "AnalyticCWSimulator (standalone)",
            "SSB + exact Keplerian binary phase",
            "Antenna F+(t), Fx(t) (templates.py)",
        ],
        facecolor="white",
        edgecolor="#2563eb",
        badge="DUAL BACKEND",
        badge_color="#0369a1",
    )

    # Stage 2 boxes
    _draw_box(
        ax,
        0.275,
        0.618,
        0.206,
        0.204,
        "Grid & Support Selection",
        [
            "Strict DFT bin & freq-grid alignment",
            "Adaptive 99% power window [i_min, i_max]",
            "Normalization scale  Λ_k = Σ|s_T|² / h_inj²",
            "Non-finite & zero-power guards",
        ],
        facecolor="white",
        edgecolor="#16a34a",
        badge="STEP 2A",
        badge_color="#15803d",
    )
    _draw_box(
        ax,
        0.275,
        0.365,
        0.206,
        0.204,
        "Quadrature Inner Product",
        [
            "Complex projection  P[k] = Σ d[i] · s_T[i]*",
            "Cosine: h_cos[k] = Re{P[k]} / (Λ_k h_inj)",
            "Sine:   h_sin[k] = Im{P[k]} / (Λ_k h_inj)",
            "Per-SFT amplitude & phase estimates",
        ],
        facecolor="white",
        edgecolor="#16a34a",
        badge="STEP 2B",
        badge_color="#15803d",
    )
    _draw_box(
        ax,
        0.275,
        0.106,
        0.206,
        0.204,
        "Empirical Noise Sidebands",
        [
            "2K = 10 adjacent control windows",
            "(m = ±1 … ±5, same width n_win)",
            "Empirical V_cos[k], V_sin[k] (ddof=1)",
            "Inverse-variance weights w = 1 / V",
        ],
        facecolor="white",
        edgecolor="#16a34a",
        badge="STEP 2C",
        badge_color="#15803d",
    )

    # Stage 3 boxes
    _draw_box(
        ax,
        0.543,
        0.510,
        0.188,
        0.280,
        "Cumulative Estimator",
        [
            "Median-scaled O(N) prefix sums",
            "(prevents float cancellation)",
            "ĥ_cos, ĥ_sin  &  σ_cos, σ_sin",
            "ĥ₀ = √(ĥ_cos² + ĥ_sin²)",
            "ΔΦ = atan2(ĥ_sin, ĥ_cos)",
        ],
        facecolor="white",
        edgecolor="#ca8a04",
        badge="O(N) CUMSUM",
        badge_color="#b45309",
    )
    _draw_box(
        ax,
        0.543,
        0.145,
        0.188,
        0.285,
        "Uncertainty & Calibration",
        [
            "First-order σ(ĥ₀), σ(ΔΦ) propagation",
            "Low-SNR regime flag (SNR < 5)",
            "SNR = ĥ₀ / σ(ĥ₀) vs. expected √T",
            "Fractional residual  δh₀ / h₀",
            "Timing offset  Δt = ΔΦ / (2π f₀)",
        ],
        facecolor="white",
        edgecolor="#ca8a04",
        badge="DIAGNOSTICS",
        badge_color="#a16207",
    )

    # Stage 4 boxes
    _draw_box(
        ax,
        0.793,
        0.618,
        0.182,
        0.204,
        "Atomic .npz Archive",
        [
            "Compressed .npz per pulsar/IFO",
            "allow_pickle=False + os.replace",
            "Incremental daily caching",
            "Parallel workers (pipeline.py)",
        ],
        facecolor="white",
        edgecolor="#9333ea",
        badge="STORAGE",
        badge_color="#7e22ce",
    )
    _draw_box(
        ax,
        0.793,
        0.365,
        0.182,
        0.204,
        "Publication Diagnostics",
        [
            "Cumulative SNR & h₀ convergence",
            "Quadrature (cos/sin) & phase plots",
            "Ensemble δh₀/h₀ & Δt summaries",
            "Gated vs. ungated comparison",
        ],
        facecolor="white",
        edgecolor="#9333ea",
        badge="PNG + SVG",
        badge_color="#7e22ce",
    )
    _draw_box(
        ax,
        0.793,
        0.106,
        0.182,
        0.204,
        "Daily Monitoring Portal",
        [
            "HTML5 dashboard + subpages",
            "Machine-readable JSON / TSV / CSV",
            "Calibration anomaly alerts",
            "CLI: cw-templated (reporting.py)",
        ],
        facecolor="white",
        edgecolor="#9333ea",
        badge="HTML5 / CLI",
        badge_color="#6b21a8",
    )

    # Clean visible arrows with margins outside rounded box pads
    # Stage 1 internal
    _draw_arrow(ax, (0.119, 0.358), (0.119, 0.317), color="#2563eb")
    # Stage 1 -> Stage 2
    _draw_arrow(ax, (0.220, 0.720), (0.268, 0.720), color="#1e40af")
    _draw_arrow(ax, (0.220, 0.215), (0.268, 0.665), color="#1e40af", rad=-0.10)
    # Stage 2 internal
    _draw_arrow(ax, (0.378, 0.611), (0.378, 0.576), color="#15803d")
    _draw_arrow(ax, (0.378, 0.358), (0.378, 0.317), color="#15803d")
    # Stage 2 -> Stage 3
    _draw_arrow(ax, (0.488, 0.467), (0.536, 0.675), color="#b45309", rad=-0.08)
    _draw_arrow(ax, (0.488, 0.208), (0.536, 0.605), color="#b45309", rad=0.08)
    # Stage 3 internal
    _draw_arrow(ax, (0.637, 0.503), (0.637, 0.437), color="#a16207")
    # Stage 3 -> Stage 4
    _draw_arrow(ax, (0.738, 0.680), (0.786, 0.720), color="#7e22ce")
    _draw_arrow(ax, (0.738, 0.335), (0.786, 0.467), color="#7e22ce")
    _draw_arrow(ax, (0.738, 0.245), (0.786, 0.208), color="#7e22ce")

    # Footer note
    ax.text(
        0.5,
        0.036,
        (
            "Reference: P. Baxi et al., Class. Quantum Grav. 43 (2026) 135019 "
            "(DOI: 10.1088/1361-6382/ae7adb)  •  github.com/preetb1199/cw-templated-pipeline"
        ),
        fontsize=8.0,
        color="#64748b",
        ha="center",
        va="center",
    )

    fig.tight_layout(pad=0.3)
    png_path = output_dir / "pipeline_architecture.png"
    svg_path = output_dir / "pipeline_architecture.svg"
    fig.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated architecture diagram -> {png_path} and {svg_path}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    generate_architecture_diagram(repo_root / "docs" / "assets" / "architecture")


if __name__ == "__main__":
    main()
