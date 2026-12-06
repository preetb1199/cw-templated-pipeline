# Configuration & CLI Reference

## TOML Configuration Schema

`PipelineConfig.from_toml(path)` parses standard TOML 1.0.0 (`tomllib` on Python 3.11+, `tomli` on Python 3.10). Relative paths are resolved relative to the configuration file's parent directory.

```toml
[run]
name = "O4"
provenance = "observational"     # "observational", "synthetic", or "unknown" (default)
start_date = "2023-05-24"
end_date = "2025-11-18"
detectors = ["H1", "L1"]
gating_modes = ["Ungated", "Gated"]
workers = 8

[sft]
tsft_seconds = 1800
narrowband_hz = 2.0
power_capture_threshold = 0.99
off_source_sidebands = 5
sideband_ddof = 1                # 1 = unbiased sample std (default); 0 = legacy O4 parity
freq_alignment_tol_bins = 1e-4   # max allowed frequency mismatch [fraction of df]

[paths]
upstream_sft_root = "./workspace/upstream_sfts"
segments_root = "./workspace/segments"
archive_root = "./workspace/prepared_archive"
output_root = "./workspace/reports"
earth_ephemeris = "./workspace/ephemerides/earth_ephem.dat.gz"
sun_ephemeris = "./workspace/ephemerides/sun_ephem.dat.gz"
```

### Validation Rules
- Unknown TOML sections or keys, booleans/non-integral floats for integer parameters, and duplicate `detectors` or `gating_modes` are rejected with `ValueError`.
- `end_date >= start_date`, `workers >= 1`, `detectors` and `gating_modes` non-empty, `provenance in {"synthetic", "observational", "unknown"}`.
- `tsft_seconds > 0`, `narrowband_hz > 0`, `0.5 <= power_capture_threshold <= 1.0`.
- `off_source_sidebands >= 1`, `sideband_ddof in {0, 1}`, `freq_alignment_tol_bins >= 0`.

## CLI Subcommand Reference (`cw-templated`)

| Subcommand | Purpose | Exit Codes |
| :--- | :--- | :--- |
| `cw-templated demo` | Run standalone controlled paired synthetic `H1`/`L1` `Ungated` vs. `Gated` showcase (tables, strict JSON, PNG/SVG figures, HTML5 portal at `<output-dir>/index.html`). Pass `--overwrite` to write into a non-empty directory. | `0` success, `2` invalid args / non-empty dir |
| `cw-templated validate-config --config <toml>` | Parse and strictly validate a TOML pipeline configuration file. | `0` valid, `2` invalid |
| `cw-templated simulate --output-dir <dir>` | Synthesize a standalone `.npz` archive, active segment files, `catalog.json`, `simulation_manifest.json`, and `pipeline.toml` (`provenance = "synthetic"`). | `0` success, `2` invalid args / non-empty dir |
| `cw-templated audit-archive --config <toml> --catalog <json>` | Inspect every calendar day's `.npz` real & template shards (`self_consistency` mode by default, or `authoritative` mode with `--manifest <json>`; pass `--require-complete-manifest` to reject manifests with absent calendar dates). | `0` clean, `2` missing/partial/corrupt days or incomplete manifest |
| `cw-templated backfill-archive --config <toml> --catalog <json>` | Idempotently synthesize missing template shard entries (`--backend lalsuite` for observational configs; `--backend analytic` permitted on synthetic configs or with `--allow-analytic-backfill`; optional `--overwrite-conflicts` and `--fsync`). | `0` success, `2` config/conflict error |
| `cw-templated analyze --config <toml> --catalog <json>` | Load a prepared `.npz` archive + segment index (strict by default; pass `--permissive` to skip corrupt shards or `--require-segments` to enforce segment presence), run matched-filter analysis, and emit TSV/CSV/JSON/plots/HTML portal. | `0` success, `2` input/archive error |
| `cw-templated report --summary-json <json> --output-dir <dir>` | Validate and rebuild HTML-escaped portable HTML5, TSV, and CSV reports from an existing `calibration_summary.json`. | `0` success, `2` invalid summary JSON |
| `cw-templated benchmark --output-dir <dir>` | Execute reproducible local performance benchmarks (with equivalence verification, warm-up, median/IQR timings, and peak RSS) and emit JSON, Markdown tables, and PNG/SVG scaling plots. | `0` success |
