"""
Self-Contained Static HTML5 Portal, TSV/CSV Calibration Tables, and Strict JSON Exporter.

Produces standards-compliant JSON (`allow_nan=False`, serializing undefined/non-finite
values as `null`), RFC 4180 CSV, TSV tables, and portable zero-JS HTML5 dashboards using
strictly relative links, HTML escaping, and explicit `DataProvenance` indicators.
"""

from __future__ import annotations

import csv
import html
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cw_templated.models import (
    DataProvenance,
    Detector,
    EnsembleCalibrationSummary,
    GatingMode,
    PulsarRecoverySeries,
)

REPORT_SCHEMA_VERSION = "1.1"


def _json_safe(obj: Any) -> Any:
    """Recursively convert non-finite floats to `None` so JSON output is strictly RFC 8259."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _fmt_float(val: float | None, fmt: str, fallback: str = "N/A") -> str:
    if val is None or not math.isfinite(val):
        return fallback
    return format(val, fmt)


def _fmt_pair_html(
    val: float | None, sig: float | None, vfmt: str, sfmt: str, unit: str = ""
) -> str:
    if val is None or sig is None or not (math.isfinite(val) and math.isfinite(sig)):
        return "N/A"
    suffix = f" {unit}" if unit else ""
    return f"{format(val, vfmt)} &plusmn; {format(sig, sfmt)}{suffix}"


def _resolve_provenance(
    summaries: Sequence[EnsembleCalibrationSummary],
    metadata: Mapping[str, Any] | None,
    is_synthetic: bool | None,
) -> DataProvenance:
    if metadata and "provenance" in metadata:
        try:
            return DataProvenance(str(metadata["provenance"]).lower())
        except ValueError:
            pass
    if is_synthetic is True:
        return DataProvenance.SYNTHETIC
    if summaries:
        provs = {s.provenance for s in summaries}
        if len(provs) == 1:
            only = next(iter(provs))
            if only is not DataProvenance.UNKNOWN:
                return only
    return DataProvenance.UNKNOWN if is_synthetic is None else DataProvenance.OBSERVATIONAL


def _provenance_banner_html(provenance: DataProvenance) -> str:
    if provenance is DataProvenance.SYNTHETIC:
        return (
            '<section class="syn-banner">'
            "<strong>SYNTHETIC DEMONSTRATION REPORT</strong> &mdash; "
            "All strain observations, noise realizations, and oracle-location transient glitches "
            "were synthesized locally via <code>AnalyticCWSimulatorBackend</code>. "
            "Zero real LIGO interferometer datasets were used."
            "</section>"
        )
    if provenance is DataProvenance.OBSERVATIONAL:
        return (
            '<section class="arc-banner">'
            "<strong>OBSERVATIONAL ARCHIVE REPORT</strong> &mdash; "
            "Computed from user-supplied narrowband SFT shards and active segment indices."
            "</section>"
        )
    return (
        '<section class="unk-banner">'
        "<strong>UNSPECIFIED DATA PROVENANCE</strong> &mdash; "
        "Data provenance was not declared as synthetic or observational; verify archive "
        "origin and template configuration before interpreting calibration metrics."
        "</section>"
    )


def export_calibration_tsv(summary: EnsembleCalibrationSummary, path: str | Path) -> Path:
    """Write tab-separated per-pulsar calibration recovery metrics with completeness fields."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header_comment = (
        f"# schema_version={REPORT_SCHEMA_VERSION} "
        f"provenance={summary.provenance.value} "
        f"detector={summary.detector.value} mode={summary.gating_mode.value} | "
        "Expected phase residual is 0 rad; timing offset is dphi / (2 * pi * f0) in us."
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
                "Phase_Defined",
                "Low_SNR_Regime",
                "Missing_Epochs",
                "Skipped_Epochs",
            ]
        ),
    ]
    for r in summary.results:
        p = r.pulsar
        kind = "binary" if p.is_binary else "isolated"
        missing_n = r.n_missing_real_epochs + r.n_missing_template_epochs
        lines.append(
            "\t".join(
                [
                    str(p.pulsar_id),
                    kind,
                    f"{p.f0_hz:.6f}",
                    f"{p.h0:.6e}",
                    _fmt_float(r.final_h0, ".6e", "NaN"),
                    _fmt_float(r.final_sigma_h0, ".6e", "NaN"),
                    _fmt_float(r.final_phase_rad, "+.6f", "NaN"),
                    _fmt_float(r.final_sigma_phase_rad, ".6f", "NaN"),
                    _fmt_float(r.fractional_h0_diff, "+.6f", "NaN"),
                    _fmt_float(r.sigma_fractional_h0_diff, ".6f", "NaN"),
                    _fmt_float(r.time_offset_us, "+.3f", "NaN"),
                    _fmt_float(r.sigma_time_offset_us, ".3f", "NaN"),
                    _fmt_float(r.final_snr, ".2f", "NaN"),
                    _fmt_float(r.final_expected_snr, ".2f", "NaN"),
                    str(r.n_sfts),
                    "true" if r.phase_defined else "false",
                    "true" if r.low_snr_regime else "false",
                    str(missing_n),
                    str(len(r.skipped_epochs)),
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
                "Phase_Defined",
                "Low_SNR_Regime",
                "Missing_Epochs",
                "Skipped_Epochs",
            ]
        )
        for r in summary.results:
            p = r.pulsar
            missing_n = r.n_missing_real_epochs + r.n_missing_template_epochs
            writer.writerow(
                [
                    p.pulsar_id,
                    "binary" if p.is_binary else "isolated",
                    f"{p.f0_hz:.8f}",
                    f"{p.h0:.12e}",
                    _fmt_float(r.final_h0, ".12e", ""),
                    _fmt_float(r.final_sigma_h0, ".12e", ""),
                    _fmt_float(r.final_phase_rad, ".12e", ""),
                    _fmt_float(r.final_sigma_phase_rad, ".12e", ""),
                    _fmt_float(r.fractional_h0_diff, ".12e", ""),
                    _fmt_float(r.sigma_fractional_h0_diff, ".12e", ""),
                    _fmt_float(r.time_offset_us, ".6f", ""),
                    _fmt_float(r.sigma_time_offset_us, ".6f", ""),
                    _fmt_float(r.final_snr, ".4f", ""),
                    _fmt_float(r.final_expected_snr, ".4f", ""),
                    r.n_sfts,
                    "true" if r.phase_defined else "false",
                    "true" if r.low_snr_regime else "false",
                    missing_n,
                    len(r.skipped_epochs),
                ]
            )
    return out


def export_summary_json(
    summaries: Sequence[EnsembleCalibrationSummary],
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Export standards-compliant RFC 8259 JSON (`allow_nan=False`) with provenance metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta_dict = dict(metadata or {})
    meta_dict.setdefault("schema_version", REPORT_SCHEMA_VERSION)
    if "provenance" not in meta_dict and summaries:
        meta_dict["provenance"] = summaries[0].provenance.value
    meta_dict.setdefault(
        "undefined_value_convention",
        "null represents mathematically or physically undefined quantities "
        "(e.g., phase at exact zero amplitude or reduced chi2 about mean for N <= 1).",
    )
    payload: dict[str, Any] = {
        "metadata": meta_dict,
        "ensembles": [
            {
                "detector": s.detector.value,
                "observatory": s.detector.observatory_code,
                "gating_mode": s.gating_mode.value,
                "provenance": s.provenance.value,
                "n_pulsars": len(s.results),
                "included_amplitude_pulsar_ids": list(s.included_amplitude_pulsar_ids),
                "included_timing_pulsar_ids": list(s.included_timing_pulsar_ids),
                "excluded_timing_pulsar_ids": list(s.excluded_timing_pulsar_ids),
                "low_snr_pulsar_ids": list(s.low_snr_pulsar_ids),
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
                        "phase_defined": r.phase_defined,
                        "fractional_h0_diff": r.fractional_h0_diff,
                        "sigma_fractional_h0_diff": r.sigma_fractional_h0_diff,
                        "time_offset_us": r.time_offset_us,
                        "sigma_time_offset_us": r.sigma_time_offset_us,
                        "snr": r.final_snr,
                        "expected_snr": r.final_expected_snr,
                        "n_sfts": r.n_sfts,
                        "low_snr_regime": r.low_snr_regime,
                        "skipped_epochs": list(r.skipped_epochs),
                        "epoch_accounting": {
                            "n_real_epochs": r.n_real_epochs,
                            "n_template_epochs": r.n_template_epochs,
                            "n_common_epochs": r.n_common_epochs,
                            "n_missing_real_epochs": r.n_missing_real_epochs,
                            "n_missing_template_epochs": r.n_missing_template_epochs,
                            "n_segment_excluded_epochs": r.n_segment_excluded_epochs,
                            "is_complete_epoch_match": r.is_complete_epoch_match,
                        },
                    }
                    for r in s.results
                ],
            }
            for s in summaries
        ],
    }
    sanitized = _json_safe(payload)
    out.write_text(json.dumps(sanitized, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def _build_pulsar_detail_page(
    series: PulsarRecoverySeries,
    page_path: Path,
    report_root: Path,
    plot_paths: Mapping[str, Path],
    *,
    provenance: DataProvenance,
) -> Path:
    """Render an individual pulsar HTML5 diagnostic subpage with strictly relative links."""
    page_path.parent.mkdir(parents=True, exist_ok=True)
    p = series.pulsar
    det = html.escape(series.detector.full_name)
    mode = html.escape(series.gating_mode.value)
    kind = "Binary" if p.is_binary else "Isolated"
    rel_home = html.escape(Path("..", "index.html").as_posix())
    banner = _provenance_banner_html(provenance)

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

    rec_h0_html = _fmt_pair_html(series.final_h0, series.final_sigma_h0, ".3e", ".2e")
    fd_html = _fmt_pair_html(
        series.fractional_h0_diff, series.sigma_fractional_h0_diff, "+.4f", ".4f"
    )
    ph_html = _fmt_pair_html(
        series.final_phase_rad, series.final_sigma_phase_rad, "+.4f", ".4f", "rad"
    )
    to_html = _fmt_pair_html(
        series.time_offset_us, series.sigma_time_offset_us, "+.2f", ".2f", "&mu;s"
    )
    snr_html = (
        f"{_fmt_float(series.final_snr, '.1f')} / "
        f"{_fmt_float(series.final_expected_snr, '.1f')}"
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
    .unk-banner {{
      background: #f1f5f9; border: 1px solid #64748b; color: #334155;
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
        <strong>{rec_h0_html}</strong></div>
      <div class="kpi-box"><span>Fractional Diff</span>
        <strong>{fd_html}</strong></div>
      <div class="kpi-box"><span>Phase Residual</span>
        <strong>{ph_html}</strong></div>
      <div class="kpi-box"><span>Timing Offset</span>
        <strong>{to_html}</strong></div>
      <div class="kpi-box"><span>SNR (Rec / Exp)</span>
        <strong>{snr_html} ({series.n_sfts} SFTs)</strong></div>
    </div>
    {"".join(img_blocks)}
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
    is_synthetic: bool | None = None,
    provenance: DataProvenance | None = None,
) -> Path:
    """
    Generate a responsive HTML5 master calibration dashboard (`index.html`) linking
    ensemble overview plots, Gated vs. Ungated comparisons, downloadable structured
    summaries, provenance metadata, and per-pulsar diagnostic subpages.
    """
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / "index.html"
    resolved_prov = provenance or _resolve_provenance(summaries, metadata, is_synthetic)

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
                        provenance=resolved_prov,
                    )
                    pulsar_page_links[pkey] = sub_path.relative_to(root).as_posix()

    meta = dict(metadata or {})
    meta.setdefault("provenance", resolved_prov.value)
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

    provenance_banner = _provenance_banner_html(resolved_prov)

    meta_section = ""
    if meta_items or dl_items:
        meta_section = (
            '<section class="card meta-card">'
            "<h2>Run Provenance, Configuration &amp; Structured Exports</h2>"
            f'<div class="meta-row">{"".join(meta_items)}</div>'
            + (f'<div class="dl-row">{"".join(dl_items)}</div>' if dl_items else "")
            + "</section>"
        )

    cards_html: list[str] = []
    for s in summaries:
        key = (s.detector.value, s.gating_mode.value)
        det_esc = html.escape(s.detector.full_name)
        mode_esc = html.escape(s.gating_mode.value)

        img_block = ""
        if overview_plots and key in overview_plots and overview_plots[key].exists():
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
            flags = ""
            if r.low_snr_regime:
                flags += " <span class='badge badge-warn'>Low SNR</span>"
            if not r.phase_defined:
                flags += " <span class='badge badge-undef'>Undef Phase</span>"
            h0_c = _fmt_pair_html(r.final_h0, r.final_sigma_h0, ".2e", ".2e")
            fd_c = _fmt_pair_html(
                r.fractional_h0_diff, r.sigma_fractional_h0_diff, "+.4f", ".4f"
            )
            ph_c = _fmt_pair_html(r.final_phase_rad, r.final_sigma_phase_rad, "+.4f", ".4f")
            to_c = _fmt_pair_html(r.time_offset_us, r.sigma_time_offset_us, "+.1f", ".1f")
            snr_c = (
                f"{_fmt_float(r.final_snr, '.1f')} / "
                f"{_fmt_float(r.final_expected_snr, '.1f')}"
            )
            rows_html.append(
                f"<tr>"
                f"<td>{pid_cell}</td>"
                f"<td><span class='badge badge-{cls_badge}'>{kind_badge}</span>{flags}</td>"
                f"<td>{r.pulsar.f0_hz:.2f}</td>"
                f"<td>{r.pulsar.h0:.2e}</td>"
                f"<td>{h0_c}</td>"
                f"<td>{fd_c}</td>"
                f"<td>{ph_c}</td>"
                f"<td>{to_c}</td>"
                f"<td>{snr_c}</td>"
                f"<td>{r.n_sfts}</td>"
                f"</tr>"
            )

        fd_str = _fmt_pair_html(
            s.weighted_fractional_diff, s.sigma_weighted_fractional_diff, "+.4f", ".4f"
        )
        to_str = _fmt_pair_html(
            s.weighted_time_offset_us, s.sigma_weighted_time_offset_us, "+.2f", ".2f", "&mu;s"
        )
        chi_str = (
            f"{_fmt_float(s.reduced_chi2_amplitude, '.2f')} / "
            f"{_fmt_float(s.reduced_chi2_phase, '.2f')}"
        )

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
                    <strong>{to_str}</strong>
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
                    {"".join(rows_html)}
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
            if not c_path.exists():
                continue
            rel_c = html.escape(c_path.relative_to(root).as_posix())
            det_k = html.escape(det_key)
            comp_imgs.append(
                f'<div class="figure-wrap">'
                f"<h3>{det_k}: Controlled Gated vs. Ungated Recovery</h3>"
                f'<img src="{rel_c}" alt="{det_k} Gated vs Ungated">'
                f"</div>"
            )
        if comp_imgs:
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
    if comp_html:
        nav_links.insert(0, '<a href="#gating-comparison">Gated vs. Ungated</a>')

    title_tag = "Synthetic " if resolved_prov is DataProvenance.SYNTHETIC else ""
    doc = _render_master_shell(
        title=f"{title_tag}CW Templated Matched-Filter Verification Portal",
        nav_links=nav_links,
        provenance_banner=provenance_banner,
        meta_section=meta_section,
        comp_html=comp_html,
        cards_html=cards_html,
    )
    index_path.write_text(doc, encoding="utf-8")
    return index_path


def _validate_opt_float(name: str, val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Summary JSON field '{name}' must be numeric or null, got {val!r}")
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _validate_req_float(name: str, val: Any) -> float:
    out = _validate_opt_float(name, val)
    if out is None:
        raise ValueError(f"Summary JSON field '{name}' must be a finite number, got {val!r}")
    return out


def render_report_from_summary_json(summary_json: str | Path, output_dir: str | Path) -> Path:
    """
    Safely rebuild a portable HTML5 summary portal and TSV/CSV tables from a saved
    `calibration_summary.json` file with strict schema validation, enum enforcement,
    HTML escaping, and output-directory path-containment protection.

    Note: Summary-only JSON files contain final ensemble/pulsar statistics (not epoch
    time series), so this command regenerates summary tables and HTML views rather than
    time-series figures.
    """
    raw_text = Path(summary_json).read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    if not isinstance(payload, dict) or not isinstance(payload.get("ensembles"), list):
        raise ValueError("Invalid calibration summary JSON: expected object with 'ensembles' list.")

    meta_raw = payload.get("metadata", {})
    if not isinstance(meta_raw, dict):
        raise ValueError("Invalid calibration summary JSON: 'metadata' must be a JSON object.")

    # Resolve provenance strictly from explicit field without guessing observational/synthetic
    prov_str = meta_raw.get("provenance")
    if isinstance(prov_str, str):
        try:
            provenance = DataProvenance(prov_str.lower())
        except ValueError as exc:
            raise ValueError(f"Unsupported data provenance value: {prov_str!r}") from exc
    else:
        dp_legacy = str(meta_raw.get("data_provenance", "")).lower()
        if dp_legacy.startswith("synthetic"):
            provenance = DataProvenance.SYNTHETIC
        else:
            provenance = DataProvenance.UNKNOWN

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tables_dir = (out / "tables").resolve()
    tables_dir.mkdir(parents=True, exist_ok=True)

    dl_links: list[str] = []
    cards_html: list[str] = []
    nav_links: list[str] = []

    for ens_idx, ens in enumerate(payload["ensembles"]):
        if not isinstance(ens, dict):
            raise ValueError(f"Ensemble entry {ens_idx} must be a JSON object.")
        # Strict enum validation prevents both XSS and path-traversal attacks
        try:
            det = Detector(str(ens["detector"]))
            mode = GatingMode(str(ens["gating_mode"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"Ensemble entry {ens_idx} has invalid detector/gating_mode: {exc}"
            ) from exc

        pulsars_raw = ens.get("pulsars")
        if not isinstance(pulsars_raw, list):
            raise ValueError(f"Ensemble {det.value}/{mode.value} missing 'pulsars' list.")

        tsv_path = (tables_dir / f"{det.value}_{mode.value}_table.tsv").resolve()
        csv_path = (tables_dir / f"{det.value}_{mode.value}_table.csv").resolve()
        if not tsv_path.is_relative_to(out) or not csv_path.is_relative_to(out):
            raise ValueError("Refusing to write report artifact outside output_dir.")

        cols = [
            "PulsarID",
            "Kind",
            "Freq_Hz",
            "Injected_h0",
            "Recovered_h0",
            "Sigma_h0",
            "Phase_rad",
            "Sigma_Phase_rad",
            "Frac_Diff",
            "Time_Offset_us",
            "Recovered_SNR",
            "Expected_SNR",
            "N_SFTs",
            "Phase_Defined",
            "Low_SNR_Regime",
        ]
        tsv_lines = ["\t".join(cols)]
        csv_rows: list[list[Any]] = [cols]
        row_html: list[str] = []

        for p_idx, p in enumerate(pulsars_raw):
            if not isinstance(p, dict):
                raise ValueError(f"Pulsar entry {p_idx} must be a JSON object.")
            pid_raw = p.get("pulsar_id")
            if isinstance(pid_raw, bool) or not isinstance(pid_raw, int) or pid_raw < 0:
                raise ValueError(f"Invalid pulsar_id: {pid_raw!r}")
            n_sfts_raw = p.get("n_sfts")
            if isinstance(n_sfts_raw, bool) or not isinstance(n_sfts_raw, int) or n_sfts_raw < 0:
                raise ValueError(f"Invalid n_sfts for pulsar {pid_raw}: {n_sfts_raw!r}")

            kind = "Binary" if bool(p.get("is_binary", False)) else "Isolated"
            f0_hz = _validate_req_float("f0_hz", p.get("f0_hz"))
            inj_h0 = _validate_req_float("injected_h0", p.get("injected_h0"))
            rec_h0 = _validate_opt_float("recovered_h0", p.get("recovered_h0"))
            sig_h0 = _validate_opt_float("sigma_h0", p.get("sigma_h0"))
            ph = _validate_opt_float("phase_rad", p.get("phase_rad"))
            sig_ph = _validate_opt_float("sigma_phase_rad", p.get("sigma_phase_rad"))
            fd = _validate_opt_float("fractional_h0_diff", p.get("fractional_h0_diff"))
            sig_fd = _validate_opt_float(
                "sigma_fractional_h0_diff", p.get("sigma_fractional_h0_diff")
            )
            toff = _validate_opt_float("time_offset_us", p.get("time_offset_us"))
            sig_to = _validate_opt_float("sigma_time_offset_us", p.get("sigma_time_offset_us"))
            snr = _validate_opt_float("snr", p.get("snr"))
            esnr = _validate_opt_float("expected_snr", p.get("expected_snr"))
            phase_def = bool(p.get("phase_defined", ph is not None and sig_ph is not None))
            low_snr = bool(p.get("low_snr_regime", False))

            tsv_lines.append(
                "\t".join(
                    [
                        str(pid_raw),
                        kind.lower(),
                        f"{f0_hz:.6f}",
                        f"{inj_h0:.6e}",
                        _fmt_float(rec_h0, ".6e", "NaN"),
                        _fmt_float(sig_h0, ".6e", "NaN"),
                        _fmt_float(ph, "+.6f", "NaN"),
                        _fmt_float(sig_ph, ".6f", "NaN"),
                        _fmt_float(fd, "+.6f", "NaN"),
                        _fmt_float(toff, "+.3f", "NaN"),
                        _fmt_float(snr, ".2f", "NaN"),
                        _fmt_float(esnr, ".2f", "NaN"),
                        str(n_sfts_raw),
                        "true" if phase_def else "false",
                        "true" if low_snr else "false",
                    ]
                )
            )
            csv_rows.append(
                [
                    pid_raw,
                    kind.lower(),
                    f"{f0_hz:.8f}",
                    f"{inj_h0:.12e}",
                    _fmt_float(rec_h0, ".12e", ""),
                    _fmt_float(sig_h0, ".12e", ""),
                    _fmt_float(ph, ".12e", ""),
                    _fmt_float(sig_ph, ".12e", ""),
                    _fmt_float(fd, ".12e", ""),
                    _fmt_float(toff, ".6f", ""),
                    _fmt_float(snr, ".4f", ""),
                    _fmt_float(esnr, ".4f", ""),
                    n_sfts_raw,
                    "true" if phase_def else "false",
                    "true" if low_snr else "false",
                ]
            )
            flags = ""
            if low_snr:
                flags += " <span class='badge badge-warn'>Low SNR</span>"
            if not phase_def:
                flags += " <span class='badge badge-undef'>Undef Phase</span>"
            row_html.append(
                f"<tr><td>P{pid_raw:02d}</td>"
                f"<td><span class='badge badge-{kind.lower()}'>{kind}</span>{flags}</td>"
                f"<td>{f0_hz:.2f}</td><td>{inj_h0:.2e}</td>"
                f"<td>{_fmt_pair_html(rec_h0, sig_h0, '.2e', '.2e')}</td>"
                f"<td>{_fmt_pair_html(fd, sig_fd, '+.4f', '.4f')}</td>"
                f"<td>{_fmt_pair_html(ph, sig_ph, '+.4f', '.4f')}</td>"
                f"<td>{_fmt_pair_html(toff, sig_to, '+.1f', '.1f')}</td>"
                f"<td>{_fmt_float(snr, '.1f')} / {_fmt_float(esnr, '.1f')}</td>"
                f"<td>{n_sfts_raw}</td></tr>"
            )

        tsv_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows(csv_rows)

        rel_tsv = html.escape(tsv_path.relative_to(out).as_posix())
        rel_csv = html.escape(csv_path.relative_to(out).as_posix())
        dl_links.append(
            f'<a class="dl-btn" href="{rel_tsv}" download>{det.value} {mode.value} TSV</a>'
        )
        dl_links.append(
            f'<a class="dl-btn" href="{rel_csv}" download>{det.value} {mode.value} CSV</a>'
        )

        w_fd = _validate_opt_float(
            "weighted_fractional_h0_diff", ens.get("weighted_fractional_h0_diff")
        )
        s_fd = _validate_opt_float(
            "sigma_weighted_fractional_h0_diff", ens.get("sigma_weighted_fractional_h0_diff")
        )
        w_to = _validate_opt_float("weighted_time_offset_us", ens.get("weighted_time_offset_us"))
        s_to = _validate_opt_float(
            "sigma_weighted_time_offset_us", ens.get("sigma_weighted_time_offset_us")
        )
        c_amp = _validate_opt_float("reduced_chi2_amplitude", ens.get("reduced_chi2_amplitude"))
        c_ph = _validate_opt_float("reduced_chi2_phase", ens.get("reduced_chi2_phase"))

        sec_id = f"{det.value}_{mode.value}"
        nav_links.append(f'<a href="#{sec_id}">{det.value} {mode.value}</a>')
        cards_html.append(
            f"""
            <section class="card" id="{sec_id}">
              <div class="card-header">
                <h2>{html.escape(det.full_name)} &mdash; {html.escape(mode.value)}</h2>
                <div class="kpi-row">
                  <span class="kpi">Weighted &delta;h<sub>0</sub>/h<sub>0</sub>:
                    <strong>{_fmt_pair_html(w_fd, s_fd, "+.4f", ".4f")}</strong>
                  </span>
                  <span class="kpi">Weighted &Delta;t:
                    <strong>{_fmt_pair_html(w_to, s_to, "+.2f", ".2f", "&mu;s")}</strong>
                  </span>
                  <span class="kpi">&chi;&sup2;<sub>&nu;</sub> (amp / phase):
                    <strong>{_fmt_float(c_amp, ".2f")} / {_fmt_float(c_ph, ".2f")}</strong>
                  </span>
                </div>
              </div>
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
                  <tbody>{"".join(row_html)}</tbody>
                </table>
              </div>
            </section>
            """
        )

    meta_items = [
        f"<span class='meta-pill'><strong>{html.escape(str(k))}:</strong> "
        f"{html.escape(str(v))}</span>"
        for k, v in meta_raw.items()
        if isinstance(v, (str, int, float, bool))
    ]
    meta_section = (
        '<section class="card meta-card">'
        "<h2>Regenerated Summary Provenance &amp; Table Exports</h2>"
        "<p class='note'>Rebuilt from summary-only JSON "
        "(time-series plots require archive data).</p>"
        f'<div class="meta-row">{"".join(meta_items)}</div>'
        + (f'<div class="dl-row">{"".join(dl_links)}</div>' if dl_links else "")
        + "</section>"
    )

    title_tag = "Synthetic " if provenance is DataProvenance.SYNTHETIC else ""
    index_path = out / "index.html"
    index_path.write_text(
        _render_master_shell(
            title=f"{title_tag}CW Templated Summary Report",
            nav_links=nav_links,
            provenance_banner=_provenance_banner_html(provenance),
            meta_section=meta_section,
            comp_html="",
            cards_html=cards_html,
        ),
        encoding="utf-8",
    )
    return index_path


def _render_master_shell(
    *,
    title: str,
    nav_links: Sequence[str],
    provenance_banner: str,
    meta_section: str,
    comp_html: str,
    cards_html: Sequence[str],
) -> str:
    safe_title = html.escape(title)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title}</title>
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
    .unk-banner {{
      background: #f1f5f9; border: 1px solid #64748b; color: #334155;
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
    .note {{ margin: 0 0 0.75rem 0; color: var(--muted); font-size: 0.88rem; }}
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
    .badge-undef {{ background: #fee2e2; color: #991b1b; }}
    footer {{
      text-align: center; color: var(--muted); font-size: 0.82rem;
      padding: 1rem 0 2rem 0;
    }}
  </style>
</head>
<body>
  <header>
    <h1>{safe_title}</h1>
    <p>Coherent Frequency-Domain Strain Amplitude, Phase Residual
       &amp; Interferometer Timing Calibration</p>
    <nav>{"".join(nav_links)}</nav>
  </header>
  <main>
    {provenance_banner}
    {meta_section}
    {comp_html}
    {"".join(cards_html)}
  </main>
  <footer>
    Generated by <code>cw-templated-pipeline</code>
    (Baxi et al., <em>Class. Quantum Grav.</em> 43, 135019, 2026)
  </footer>
</body>
</html>
"""
