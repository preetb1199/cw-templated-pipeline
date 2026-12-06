"""
Self-Contained Static HTML5 Portal, TSV/CSV Calibration Tables, and JSON Metrics Exporter.

Produces portable, zero-external-dependency scientific reports using strictly
relative asset paths (safe for local viewing, static hosting, or GitHub Pages),
including per-pulsar diagnostic subpages, provenance/seed metadata, and explicit
synthetic-data indicators.
"""

from __future__ import annotations

import csv
import html
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cw_templated.models import EnsembleCalibrationSummary, PulsarRecoverySeries


def export_calibration_tsv(summary: EnsembleCalibrationSummary, path: str | Path) -> Path:
    """Write tab-separated per-pulsar calibration recovery metrics."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header_comment = (
        "# Expected phase residual is 0 rad; timing offset is dphi / (2 * pi * f0) in us."
    )
    lines = [
        header_comment,
        "\t".join(
            [
                "PulsarID",
                "Kind",
                "Freq_Hz",
                "Injected_h0",
                "Recovered_h0",
                "Sigma_h0",
                "Phase_rad",
                "Sigma_Phase_rad",
                "Frac_Diff",
                "Sigma_Frac_Diff",
                "Time_Offset_us",
                "Sigma_Time_Offset_us",
                "Recovered_SNR",
                "Expected_SNR",
                "N_SFTs",
                "Low_SNR_Regime",
            ]
        ),
    ]
    for r in summary.results:
        p = r.pulsar
        kind = "binary" if p.is_binary else "isolated"
        lines.append(
            "\t".join(
                [
                    str(p.pulsar_id),
                    kind,
                    f"{p.f0_hz:.6f}",
                    f"{p.h0:.6e}",
                    f"{r.final_h0:.6e}",
                    f"{r.final_sigma_h0:.6e}",
                    f"{r.final_phase_rad:+.6f}",
                    f"{r.final_sigma_phase_rad:.6f}",
                    f"{r.fractional_h0_diff:+.6f}",
                    f"{r.sigma_fractional_h0_diff:.6f}",
                    f"{r.time_offset_us:+.3f}",
                    f"{r.sigma_time_offset_us:.3f}",
                    f"{r.final_snr:.2f}",
                    f"{r.final_expected_snr:.2f}",
                    str(r.n_sfts),
                    "true" if r.low_snr_regime else "false",
                ]
            )
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_calibration_csv(summary: EnsembleCalibrationSummary, path: str | Path) -> Path:
    """Write comma-separated per-pulsar summary values table (RFC 4180 CSV)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "PulsarID",
                "Kind",
                "Freq_Hz",
                "Injected_h0",
                "Recovered_h0",
                "Sigma_h0",
                "Phase_rad",
                "Sigma_Phase_rad",
                "Frac_Diff",
                "Sigma_Frac_Diff",
                "Time_Offset_us",
                "Sigma_Time_Offset_us",
                "Recovered_SNR",
                "Expected_SNR",
                "N_SFTs",
            ]
        )
        for r in summary.results:
            p = r.pulsar
            writer.writerow(
                [
                    p.pulsar_id,
                    "binary" if p.is_binary else "isolated",
                    f"{p.f0_hz:.8f}",
                    f"{p.h0:.12e}",
                    f"{r.final_h0:.12e}",
                    f"{r.final_sigma_h0:.12e}",
                    f"{r.final_phase_rad:.12e}",
                    f"{r.final_sigma_phase_rad:.12e}",
                    f"{r.fractional_h0_diff:.12e}",
                    f"{r.sigma_fractional_h0_diff:.12e}",
                    f"{r.time_offset_us:.6f}",
                    f"{r.sigma_time_offset_us:.6f}",
                    f"{r.final_snr:.4f}",
                    f"{r.final_expected_snr:.4f}",
                    r.n_sfts,
                ]
            )
    return out


def export_summary_json(
    summaries: Sequence[EnsembleCalibrationSummary],
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Export structured machine-readable JSON metrics with provenance & config metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "metadata": dict(metadata or {}),
        "ensembles": [
            {
                "detector": s.detector.value,
                "observatory": s.detector.observatory_code,
                "gating_mode": s.gating_mode.value,
                "n_pulsars": len(s.results),
                "weighted_fractional_h0_diff": s.weighted_fractional_diff,
                "sigma_weighted_fractional_h0_diff": s.sigma_weighted_fractional_diff,
                "weighted_time_offset_us": s.weighted_time_offset_us,
                "sigma_weighted_time_offset_us": s.sigma_weighted_time_offset_us,
                "reduced_chi2_amplitude": s.reduced_chi2_amplitude,
                "reduced_chi2_phase": s.reduced_chi2_phase,
                "reduced_chi2_amplitude_about_mean": s.reduced_chi2_amplitude_about_mean,
                "reduced_chi2_timing_about_mean": s.reduced_chi2_timing_about_mean,
                "pulsars": [
                    {
                        "pulsar_id": r.pulsar.pulsar_id,
                        "is_binary": r.pulsar.is_binary,
                        "f0_hz": r.pulsar.f0_hz,
                        "f1dot_hz_per_s": r.pulsar.f1dot_hz_per_s,
                        "injected_h0": r.pulsar.h0,
                        "recovered_h0": r.final_h0,
                        "sigma_h0": r.final_sigma_h0,
                        "phase_rad": r.final_phase_rad,
                        "sigma_phase_rad": r.final_sigma_phase_rad,
                        "fractional_h0_diff": r.fractional_h0_diff,
                        "sigma_fractional_h0_diff": r.sigma_fractional_h0_diff,
                        "time_offset_us": r.time_offset_us,
                        "sigma_time_offset_us": r.sigma_time_offset_us,
                        "snr": r.final_snr,
                        "expected_snr": r.final_expected_snr,
                        "n_sfts": r.n_sfts,
                        "low_snr_regime": r.low_snr_regime,
                        "skipped_epochs": list(r.skipped_epochs),
                    }
                    for r in s.results
                ],
            }
            for s in summaries
        ],
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def _build_pulsar_detail_page(
    series: PulsarRecoverySeries,
    page_path: Path,
    report_root: Path,
    plot_paths: Mapping[str, Path],
    *,
    is_synthetic: bool,
) -> Path:
    """Render an individual pulsar HTML5 diagnostic subpage with strictly relative links."""
    page_path.parent.mkdir(parents=True, exist_ok=True)
    p = series.pulsar
    det = html.escape(series.detector.full_name)
    mode = html.escape(series.gating_mode.value)
    kind = "Binary" if p.is_binary else "Isolated"
    rel_home = html.escape(Path("..", "index.html").as_posix())

    banner = (
        '<div class="syn-banner"><strong>SYNTHETIC DATA NOTICE:</strong> '
        "Generated via <code>AnalyticCWSimulatorBackend</code> "
        "(not real LIGO detector strain).</div>"
        if is_synthetic
        else '<div class="arc-banner"><strong>ARCHIVE RUN:</strong> '
        "Computed from user-supplied narrowband SFT shards.</div>"
    )

    img_blocks: list[str] = []
    for title_lbl, key in (
        ("Cumulative Coherent SNR", "snr"),
        ("Coherent Quadrature & Phase Decomposition", "quadrature"),
        ("Cumulative Strain Amplitude Convergence", "strain"),
        ("Cumulative Phase Residual [degrees]", "phase_deg"),
    ):
        if key in plot_paths and plot_paths[key].exists():
            rel_from_root = plot_paths[key].relative_to(report_root).as_posix()
            rel_img = html.escape(f"../{rel_from_root}")
            alt_txt = html.escape(title_lbl)
            img_blocks.append(
                f'<section class="card"><h3>{alt_txt}</h3>'
                f'<div class="figure-wrap"><img src="{rel_img}" alt="{alt_txt}"></div>'
                f"</section>"
            )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pulsar P{p.pulsar_id:02d} — {det} ({mode})</title>
  <style>
    body {{
      margin: 0; background: #f4f7fb; color: #102a43; line-height: 1.5;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    header {{
      background: linear-gradient(135deg, #0b2545 0%, #134074 100%);
      color: #fff; padding: 1.5rem 2rem;
    }}
    header a {{ color: #bcccdc; text-decoration: none; font-size: 0.9rem; }}
    header h1 {{ margin: 0.3rem 0 0.25rem 0; font-size: 1.45rem; }}
    main {{ max-width: 1100px; margin: 1.5rem auto; padding: 0 1.25rem; }}
    .syn-banner {{
      background: #fffbeb; border: 1px solid #f59e0b; color: #92400e;
      padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 1.25rem; font-size: 0.92rem;
    }}
    .arc-banner {{
      background: #eff6ff; border: 1px solid #3b82f6; color: #1e40af;
      padding: 0.75rem 1rem; border-radius: 8px; margin-bottom: 1.25rem; font-size: 0.92rem;
    }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 0.85rem; margin-bottom: 1.25rem;
    }}
    .kpi-box {{
      background: #fff; border: 1px solid #d9e2ec; border-radius: 8px; padding: 0.85rem 1rem;
    }}
    .kpi-box span {{ display: block; font-size: 0.8rem; color: #486581; }}
    .kpi-box strong {{ font-size: 1.02rem; color: #0f3d75; }}
    .card {{
      background: #fff; border: 1px solid #d9e2ec; border-radius: 10px;
      padding: 1.25rem; margin-bottom: 1.25rem;
    }}
    .card h3 {{ margin-top: 0; color: #0f3d75; }}
    .figure-wrap {{ text-align: center; }}
    .figure-wrap img {{
      max-width: 100%; height: auto; border: 1px solid #d9e2ec; border-radius: 6px;
    }}
  </style>
</head>
<body>
  <header>
    <a href="{rel_home}">&larr; Back to Master Calibration Portal</a>
    <h1>{det} [{mode}] &mdash; Pulsar P{p.pulsar_id:02d} ({kind}, {p.f0_hz:.3f} Hz)</h1>
  </header>
  <main>
    {banner}
    <div class="kpi-grid">
      <div class="kpi-box"><span>Injected h<sub>0</sub></span>
        <strong>{p.h0:.3e}</strong></div>
      <div class="kpi-box"><span>Recovered h<sub>0</sub></span>
        <strong>{series.final_h0:.3e} &plusmn; {series.final_sigma_h0:.2e}</strong></div>
      <div class="kpi-box"><span>Fractional Diff</span>
        <strong>{series.fractional_h0_diff:+.4f} &plusmn;
        {series.sigma_fractional_h0_diff:.4f}</strong></div>
      <div class="kpi-box"><span>Phase Residual</span>
        <strong>{series.final_phase_rad:+.4f} &plusmn;
        {series.final_sigma_phase_rad:.4f} rad</strong></div>
      <div class="kpi-box"><span>Timing Offset</span>
        <strong>{series.time_offset_us:+.2f} &plusmn;
        {series.sigma_time_offset_us:.2f} &mu;s</strong></div>
      <div class="kpi-box"><span>SNR (Rec / Exp)</span>
        <strong>{series.final_snr:.1f} / {series.final_expected_snr:.1f}
        ({series.n_sfts} SFTs)</strong></div>
    </div>
    {''.join(img_blocks)}
  </main>
</body>
</html>
"""
    page_path.write_text(doc, encoding="utf-8")
    return page_path


def build_html_dashboard(
    summaries: Sequence[EnsembleCalibrationSummary],
    output_root: str | Path,
    *,
    overview_plots: Mapping[tuple[str, str], Path] | None = None,
    comparison_plots: Mapping[str, Path] | None = None,
    pulsar_plots: Mapping[tuple[str, str, int], Mapping[str, Path]] | None = None,
    download_links: Mapping[str, Path] | None = None,
    metadata: Mapping[str, Any] | None = None,
    is_synthetic: bool = True,
) -> Path:
    """
    Generate a responsive HTML5 master calibration dashboard (`index.html`) linking
    ensemble overview plots, Gated vs. Ungated comparisons, downloadable structured
    summaries, provenance metadata, and per-pulsar diagnostic subpages.
    """
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / "index.html"

    # Build individual per-pulsar subpages when diagnostic plots are supplied
    pulsar_page_links: dict[tuple[str, str, int], str] = {}
    if pulsar_plots:
        for s in summaries:
            for r in s.results:
                pkey = (s.detector.value, s.gating_mode.value, r.pulsar.pulsar_id)
                if pkey in pulsar_plots:
                    fname = (
                        f"{s.detector.value}_{s.gating_mode.value.lower()}"
                        f"_p{r.pulsar.pulsar_id:02d}.html"
                    )
                    sub_path = root / "pulsars" / fname
                    _build_pulsar_detail_page(
                        r,
                        sub_path,
                        root,
                        pulsar_plots[pkey],
                        is_synthetic=is_synthetic,
                    )
                    pulsar_page_links[pkey] = sub_path.relative_to(root).as_posix()

    # Provenance & Configuration banner
    meta = dict(metadata or {})
    meta_items: list[str] = []
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            meta_items.append(
                f"<span class='meta-pill'><strong>{html.escape(str(k))}:</strong> "
                f"{html.escape(str(v))}</span>"
            )

    dl_items: list[str] = []
    if download_links:
        for label, path in sorted(download_links.items()):
            if path.exists():
                rel_dl = html.escape(path.relative_to(root).as_posix())
                dl_items.append(
                    f'<a class="dl-btn" href="{rel_dl}" download>{html.escape(label)}</a>'
                )

    provenance_banner = (
        '<section class="syn-banner">'
        "<strong>SYNTHETIC DEMONSTRATION REPORT</strong> &mdash; "
        "All strain observations, noise realizations, and transient glitches in this report "
        "were synthesized locally via <code>AnalyticCWSimulatorBackend</code>. "
        "Zero proprietary LIGO interferometer datasets were used."
        "</section>"
        if is_synthetic
        else '<section class="arc-banner">'
        "<strong>ARCHIVE ANALYSIS REPORT</strong> &mdash; "
        "Results computed from user-supplied narrowband SFT shards and active segment indices."
        "</section>"
    )

    meta_section = ""
    if meta_items or dl_items:
        meta_section = (
            '<section class="card meta-card">'
            "<h2>Run Provenance, Configuration &amp; Structured Exports</h2>"
            f'<div class="meta-row">{"".join(meta_items)}</div>'
            + (f'<div class="dl-row">{"".join(dl_items)}</div>' if dl_items else "")
            + "</section>"
        )

    # Render one self-contained KPI + figure + pulsar table card per (detector, gating_mode)
    cards_html: list[str] = []
    for s in summaries:
        key = (s.detector.value, s.gating_mode.value)
        det_esc = html.escape(s.detector.full_name)
        mode_esc = html.escape(s.gating_mode.value)

        img_block = ""
        if overview_plots and key in overview_plots:
            rel_img = html.escape(overview_plots[key].relative_to(root).as_posix())
            img_block = (
                f'<div class="figure-wrap">'
                f'<img src="{rel_img}" alt="{det_esc} {mode_esc} Overview">'
                f"</div>"
            )

        rows_html: list[str] = []
        for r in s.results:
            kind_badge = "Binary" if r.pulsar.is_binary else "Isolated"
            cls_badge = kind_badge.lower()
            pkey = (s.detector.value, s.gating_mode.value, r.pulsar.pulsar_id)
            if pkey in pulsar_page_links:
                pid_cell = (
                    f'<a class="pid-link" href="{html.escape(pulsar_page_links[pkey])}">'
                    f"P{r.pulsar.pulsar_id:02d}</a>"
                )
            else:
                pid_cell = f"P{r.pulsar.pulsar_id:02d}"
            low_flag = " <span class='badge badge-warn'>Low SNR</span>" if r.low_snr_regime else ""
            rows_html.append(
                f"<tr>"
                f"<td>{pid_cell}</td>"
                f"<td><span class='badge badge-{cls_badge}'>{kind_badge}</span>{low_flag}</td>"
                f"<td>{r.pulsar.f0_hz:.2f}</td>"
                f"<td>{r.pulsar.h0:.2e}</td>"
                f"<td>{r.final_h0:.2e} &plusmn; {r.final_sigma_h0:.2e}</td>"
                f"<td>{r.fractional_h0_diff:+.4f} &plusmn; {r.sigma_fractional_h0_diff:.4f}</td>"
                f"<td>{r.final_phase_rad:+.4f} &plusmn; {r.final_sigma_phase_rad:.4f}</td>"
                f"<td>{r.time_offset_us:+.1f} &plusmn; {r.sigma_time_offset_us:.1f}</td>"
                f"<td>{r.final_snr:.1f} / {r.final_expected_snr:.1f}</td>"
                f"<td>{r.n_sfts}</td>"
                f"</tr>"
            )

        fd_str = (
            f"{s.weighted_fractional_diff:+.4f} &plusmn; "
            f"{s.sigma_weighted_fractional_diff:.4f}"
        )
        to_str = f"{s.weighted_time_offset_us:+.2f} &plusmn; {s.sigma_weighted_time_offset_us:.2f}"
        chi_str = f"{s.reduced_chi2_amplitude:.2f} / {s.reduced_chi2_phase:.2f}"

        sec_id = f"{html.escape(s.detector.value)}_{html.escape(s.gating_mode.value)}"
        cards_html.append(
            f"""
            <section class="card" id="{sec_id}">
              <div class="card-header">
                <h2>{det_esc} &mdash; {mode_esc}</h2>
                <div class="kpi-row">
                  <span class="kpi">Weighted &delta;h<sub>0</sub>/h<sub>0</sub>:
                    <strong>{fd_str}</strong>
                  </span>
                  <span class="kpi">Weighted &Delta;t:
                    <strong>{to_str} &mu;s</strong>
                  </span>
                  <span class="kpi">&chi;&sup2;<sub>&nu;</sub> (amp / phase):
                    <strong>{chi_str}</strong>
                  </span>
                </div>
              </div>
              {img_block}
              <div class="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>ID</th><th>Type</th><th>Freq [Hz]</th>
                      <th>Injected h<sub>0</sub></th><th>Recovered h<sub>0</sub></th>
                      <th>Frac. Diff</th><th>Phase [rad]</th>
                      <th>&Delta;t [&mu;s]</th><th>SNR (Rec / Exp)</th><th>SFTs</th>
                    </tr>
                  </thead>
                  <tbody>
                    {''.join(rows_html)}
                  </tbody>
                </table>
              </div>
            </section>
            """
        )

    comp_html = ""
    if comparison_plots:
        comp_imgs: list[str] = []
        for det_key, c_path in sorted(comparison_plots.items()):
            rel_c = html.escape(c_path.relative_to(root).as_posix())
            det_k = html.escape(det_key)
            comp_imgs.append(
                f'<div class="figure-wrap">'
                f"<h3>{det_k}: Controlled Gated vs. Ungated Recovery</h3>"
                f'<img src="{rel_c}" alt="{det_k} Gated vs Ungated">'
                f"</div>"
            )
        comp_html = (
            '<section class="card" id="gating-comparison">'
            "<h2>Glitch Mitigation: Gated vs. Ungated Comparison</h2>"
            f"{''.join(comp_imgs)}"
            "</section>"
        )

    nav_links = [
        f'<a href="#{html.escape(s.detector.value)}_{html.escape(s.gating_mode.value)}">'
        f"{html.escape(s.detector.value)} {html.escape(s.gating_mode.value)}</a>"
        for s in summaries
    ]
    if comparison_plots:
        nav_links.insert(0, '<a href="#gating-comparison">Gated vs. Ungated</a>')

    title_tag = "Synthetic " if is_synthetic else ""
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title_tag}CW Templated Matched-Filter Verification Portal</title>
  <style>
    :root {{
      --bg: #f4f7fb; --surface: #ffffff; --ink: #102a43;
      --muted: #486581; --accent: #0f3d75; --border: #d9e2ec;
    }}
    body {{
      margin: 0; background: var(--bg); color: var(--ink); line-height: 1.5;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    header {{
      background: linear-gradient(135deg, #0b2545 0%, #134074 100%);
      color: #fff; padding: 1.8rem 2.2rem;
    }}
    header h1 {{ margin: 0 0 0.35rem 0; font-size: 1.6rem; }}
    header p {{ margin: 0 0 0.85rem 0; opacity: 0.88; font-size: 0.96rem; }}
    nav {{ display: flex; flex-wrap: wrap; gap: 0.6rem; }}
    nav a {{
      color: #fff; background: rgba(255,255,255,0.14); text-decoration: none;
      padding: 0.25rem 0.7rem; border-radius: 6px; font-size: 0.85rem;
    }}
    nav a:hover {{ background: rgba(255,255,255,0.26); }}
    main {{ max-width: 1280px; margin: 1.6rem auto; padding: 0 1.4rem; }}
    .syn-banner {{
      background: #fffbeb; border: 1px solid #f59e0b; color: #92400e;
      padding: 0.9rem 1.2rem; border-radius: 8px; margin-bottom: 1.4rem; font-size: 0.92rem;
    }}
    .arc-banner {{
      background: #eff6ff; border: 1px solid #3b82f6; color: #1e40af;
      padding: 0.9rem 1.2rem; border-radius: 8px; margin-bottom: 1.4rem; font-size: 0.92rem;
    }}
    .card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 1.4rem; margin-bottom: 1.6rem;
      box-shadow: 0 2px 8px rgba(16, 42, 67, 0.05);
    }}
    .card-header {{
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; gap: 1rem; margin-bottom: 1rem;
    }}
    .card-header h2, .meta-card h2 {{
      margin: 0 0 0.5rem 0; font-size: 1.25rem; color: var(--accent);
    }}
    .kpi-row, .meta-row, .dl-row {{ display: flex; flex-wrap: wrap; gap: 0.65rem; }}
    .dl-row {{ margin-top: 0.85rem; }}
    .kpi, .meta-pill {{
      background: #f0f4f8; padding: 0.35rem 0.75rem;
      border-radius: 6px; font-size: 0.85rem; color: var(--muted);
    }}
    .kpi strong, .meta-pill strong {{ color: var(--ink); }}
    .dl-btn {{
      display: inline-block; background: #0f3d75; color: #fff; text-decoration: none;
      padding: 0.38rem 0.85rem; border-radius: 6px; font-size: 0.84rem; font-weight: 500;
    }}
    .dl-btn:hover {{ background: #134074; }}
    .figure-wrap {{ text-align: center; margin: 1rem 0 1.25rem 0; }}
    .figure-wrap img {{
      max-width: 100%; height: auto;
      border: 1px solid var(--border); border-radius: 6px;
    }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{
      padding: 0.52rem 0.65rem; border-bottom: 1px solid var(--border);
      text-align: right; white-space: nowrap;
    }}
    th:first-child, td:first-child,
    th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ background: #f8fafc; color: var(--muted); font-weight: 600; }}
    .pid-link {{ color: #0f3d75; font-weight: 600; text-decoration: none; }}
    .pid-link:hover {{ text-decoration: underline; }}
    .badge {{
      padding: 0.14rem 0.5rem; border-radius: 999px;
      font-size: 0.74rem; font-weight: 600;
    }}
    .badge-isolated {{ background: #e3f2fd; color: #0d47a1; }}
    .badge-binary {{ background: #fce4ec; color: #880e4f; }}
    .badge-warn {{ background: #fef3c7; color: #92400e; }}
    footer {{
      text-align: center; color: var(--muted); font-size: 0.82rem;
      padding: 1rem 0 2rem 0;
    }}
  </style>
</head>
<body>
  <header>
    <h1>{title_tag}CW Templated Matched-Filter Verification Portal</h1>
    <p>Coherent Frequency-Domain Strain Amplitude, Phase Residual
       &amp; Interferometer Timing Calibration</p>
    <nav>{''.join(nav_links)}</nav>
  </header>
  <main>
    {provenance_banner}
    {meta_section}
    {comp_html}
    {''.join(cards_html)}
  </main>
  <footer>
    Generated by <code>cw-templated-pipeline</code>
    (Baxi et al., <em>Class. Quantum Grav.</em> 43, 135019, 2026)
  </footer>
</body>
</html>
"""
    index_path.write_text(doc, encoding="utf-8")
    return index_path
