# Configuration & CLI Reference

## TOML Configuration Schema

`PipelineConfig.from_toml(path)` parses standard TOML 1.0.0 (`tomllib` on Python 3.11+, `tomli` on Python 3.10). Relative paths are resolved relative to the configuration file's parent directory.

```toml
[run]
name = "O4"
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
- `end_date >= start_date`, `workers >= 1`, `detectors` and `gating_modes` non-empty.
- `tsft_seconds > 0`, `narrowband_hz > 0`, `0.5 <= power_capture_threshold <= 1.0`.
- `off_source_sidebands >= 1`, `sideband_ddof in {0, 1}`, `freq_alignment_tol_bins >= 0`.

## CLI Subcommand Reference (`cw-templated`)

| Subcommand | Purpose | Exit Codes |
| :--- | :--- | :--- |
| `cw-templated demo` | Run standalone controlled paired synthetic `H1`/`L1` `Ungated` vs. `Gated` showcase (tables, JSON, PNG/SVG figures, HTML5 portal). | `0` on success |
| `cw-templated validate-config --config <toml>` | Parse and validate a TOML pipeline configuration file. | `0` valid, non-zero on error |
| `cw-templated simulate --output-dir <dir>` | Synthesize a standalone `.npz` archive, active segment files, `catalog.json`, and `pipeline.toml` on disk. | `0` on success |
| `cw-templated audit-archive --config <toml> --catalog <json>` | Inspect every calendar day's `.npz` real & template shards for completeness, missing entries, or corruption. | `0` complete, `2` if missing/partial/corrupt days detected |
| `cw-templated backfill-archive --config <toml> --catalog <json>` | Idempotently synthesize missing template shard entries matching existing real shards (`--backend analytic` or `--backend lalsuite`, optional `--fsync`). | `0` on success, `1` on config error |
| `cw-templated analyze --config <toml> --catalog <json>` | Load a prepared `.npz` archive + segment index, run parallel matched-filter analysis, and emit TSV/CSV/JSON/plots/HTML portal. | `0` on success |
| `cw-templated report --summary-json <json> --output-dir <dir>` | Rebuild portable HTML and TSV summary reports from an existing `calibration_summary.json`. | `0` on success |
| `cw-templated benchmark --output-dir <dir>` | Execute reproducible local performance benchmarks (`--quick` for fast CI smoke run) and emit JSON, Markdown tables, and PNG/SVG scaling plots. | `0` on success |
