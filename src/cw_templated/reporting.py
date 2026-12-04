"""
Self-Contained Static HTML5 Portal, TSV Calibration Table, and JSON Metrics Exporter.

Produces portable, zero-external-dependency scientific reports using strictly
relative asset paths (safe for local viewing, static hosting, or GitHub Pages).
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from cw_templated.models import EnsembleCalibrationSummary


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
                ]
            )
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def export_summary_json(
    summaries: Sequence[EnsembleCalibrationSummary], path: str | Path
) -> Path:
    """Export structured machine-readable JSON metrics across all detector/mode runs."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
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
                "pulsars": [
                    {
                        "pulsar_id": r.pulsar.pulsar_id,
                        "is_binary": r.pulsar.is_binary,
                        "f0_hz": r.pulsar.f0_hz,
                        "injected_h0": r.pulsar.h0,
                        "recovered_h0": r.final_h0,
                        "sigma_h0": r.final_sigma_h0,
                        "phase_rad": r.final_phase_rad,
                        "sigma_phase_rad": r.final_sigma_phase_rad,
                        "fractional_h0_diff": r.fractional_h0_diff,
                        "time_offset_us": r.time_offset_us,
                        "snr": r.final_snr,
                        "expected_snr": r.final_expected_snr,
                        "n_sfts": r.n_sfts,
                    }
                    for r in s.results
                ],
            }
            for s in summaries
        ]
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def build_html_dashboard(
    summaries: Sequence[EnsembleCalibrationSummary],
    output_root: str | Path,
    *,
    overview_plots: Mapping[tuple[str, str], Path] | None = None,
    comparison_plots: Mapping[str, Path] | None = None,
) -> Path:
    """
    Generate a responsive HTML5 master calibration dashboard (`index.html`) linking
    ensemble overview plots, Gated vs. Ungated comparisons, and tabular results.
    """
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / "index.html"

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
            rows_html.append(
                f"<tr>"
                f"<td>P{r.pulsar.pulsar_id:02d}</td>"
                f"<td><span class='badge badge-{cls_badge}'>{kind_badge}</span></td>"
                f"<td>{r.pulsar.f0_hz:.2f}</td>"
                f"<td>{r.pulsar.h0:.2e}</td>"
                f"<td>{r.final_h0:.2e} &plusmn; {r.final_sigma_h0:.2e}</td>"
                f"<td>{r.fractional_h0_diff:+.4f} &plusmn; {r.sigma_fractional_h0_diff:.4f}</td>"
                f"<td>{r.final_phase_rad:+.4f} &plusmn; {r.final_sigma_phase_rad:.4f}</td>"
                f"<td>{r.time_offset_us:+.1f} &plusmn; {r.sigma_time_offset_us:.1f}</td>"
                f"<td>{r.final_snr:.1f} / {r.final_expected_snr:.1f}</td>"
                f"</tr>"
            )

        fd_str = (
            f"{s.weighted_fractional_diff:+.4f} &plusmn; "
            f"{s.sigma_weighted_fractional_diff:.4f}"
        )
        to_str = f"{s.weighted_time_offset_us:+.2f} &plusmn; {s.sigma_weighted_time_offset_us:.2f}"
        chi_str = f"{s.reduced_chi2_amplitude:.2f}"

        cards_html.append(
            f"""
            <section class="card">
              <div class="card-header">
                <h2>{det_esc} &mdash; {mode_esc}</h2>
                <div class="kpi-row">
                  <span class="kpi">Weighted &delta;h<sub>0</sub>/h<sub>0</sub>:
                    <strong>{fd_str}</strong>
                  </span>
                  <span class="kpi">Weighted &Delta;t:
                    <strong>{to_str} &mu;s</strong>
                  </span>
                  <span class="kpi">&chi;&sup2;<sub>&nu;</sub>(h<sub>0</sub>):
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
                      <th>&Delta;t [&mu;s]</th><th>SNR (Rec / Exp)</th>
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
                f"<h3>{det_k}: Gated vs. Ungated Recovery</h3>"
                f'<img src="{rel_c}" alt="{det_k} Gated vs Ungated">'
                f"</div>"
            )
        joined_comp = "".join(comp_imgs)
        comp_html = (
            '<section class="card">'
            "<h2>Glitch Mitigation: Gated vs. Ungated Comparison</h2>"
            f"{joined_comp}"
            "</section>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>O4 Continuous-Wave Templated Verification Portal</title>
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
      color: #fff; padding: 2rem 2.5rem;
    }}
    header h1 {{ margin: 0 0 0.4rem 0; font-size: 1.65rem; }}
    header p {{ margin: 0; opacity: 0.88; font-size: 0.98rem; }}
    main {{ max-width: 1280px; margin: 1.8rem auto; padding: 0 1.5rem; }}
    .card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 1.5rem; margin-bottom: 1.8rem;
      box-shadow: 0 2px 8px rgba(16, 42, 67, 0.05);
    }}
    .card-header {{
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; gap: 1rem; margin-bottom: 1rem;
    }}
    .card-header h2 {{ margin: 0; font-size: 1.3rem; color: var(--accent); }}
    .kpi-row {{ display: flex; flex-wrap: wrap; gap: 0.75rem; }}
    .kpi {{
      background: #f0f4f8; padding: 0.35rem 0.75rem;
      border-radius: 6px; font-size: 0.88rem; color: var(--muted);
    }}
    .kpi strong {{ color: var(--ink); }}
    .figure-wrap {{ text-align: center; margin: 1rem 0 1.25rem 0; }}
    .figure-wrap img {{
      max-width: 100%; height: auto;
      border: 1px solid var(--border); border-radius: 6px;
    }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
    th, td {{
      padding: 0.55rem 0.7rem; border-bottom: 1px solid var(--border);
      text-align: right; white-space: nowrap;
    }}
    th:first-child, td:first-child,
    th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    th {{ background: #f8fafc; color: var(--muted); font-weight: 600; }}
    .badge {{
      padding: 0.15rem 0.5rem; border-radius: 999px;
      font-size: 0.75rem; font-weight: 600;
    }}
    .badge-isolated {{ background: #e3f2fd; color: #0d47a1; }}
    .badge-binary {{ background: #fce4ec; color: #880e4f; }}
  </style>
</head>
<body>
  <header>
    <h1>O4 Continuous-Wave Templated Matched-Filter Verification Portal</h1>
    <p>Coherent Frequency-Domain Strain Amplitude, Phase Residual &amp; Timing Calibration</p>
  </header>
  <main>
    {comp_html}
    {''.join(cards_html)}
  </main>
</body>
</html>
"""
    index_path.write_text(doc, encoding="utf-8")
    return index_path
