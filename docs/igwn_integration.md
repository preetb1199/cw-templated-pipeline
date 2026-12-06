# IGWN & LALSuite Integration Guide

Researchers with authorized access to LIGO/IGWN computing environments, detector SFT archives, active hardware-injection segment files, and official pulsar injection `.cfg` files can run `cw-templated-pipeline` directly with `LALPulsarTemplateBackend`.

## 1. Installation in an IGWN Conda / Virtual Environment

```bash
pip install -e ".[igwn]"
```

Ensure `lalpulsar` (Python bindings) and `lalpulsar_Makefakedata_v5` (for binary pulsar template generation) are available on `PATH`.

## 2. Required External Inputs (Not Bundled in This Repository)

1. **JPL Solar-System Ephemerides:** Paths to `earth00-40-DE405.dat.gz` and `sun00-40-DE405.dat.gz` configured under `[paths]` in your local TOML config.
2. **Pulsar Injection Catalog:** Either a portable JSON catalog or a directory of standard LALSuite key=value `.cfg` files loaded via `load_pulsar_catalog(...)`.
3. **Active Injection Segments:** Daily two-column `[start_gps, end_gps]` ASCII segment files placed under `<segments_root>/<DET>/`.
4. **Prepared Narrowband `.npz` Real Shards:** SFT slices extracted with `slice_narrowband_spectrum(...)` and saved via `atomic_save_epoch_shard(...)`.

## 3. Running Template Backfill & Analysis with LALSuite

```bash
# 1. Validate your local configuration
cw-templated validate-config --config ./my_o4_config.toml

# 2. Audit shard completeness across your date span
cw-templated audit-archive \
  --config ./my_o4_config.toml \
  --catalog ./my_pulsar_cfg_dir

# 3. Synthesize missing templates via LALSuite (CWSimulator for isolated, Makefakedata_v5 for binary)
cw-templated backfill-archive \
  --config ./my_o4_config.toml \
  --catalog ./my_pulsar_cfg_dir \
  --backend lalsuite \
  --fsync

# 4. Run parallel coherent matched-filter analysis and generate reports
cw-templated analyze \
  --config ./my_o4_config.toml \
  --catalog ./my_pulsar_cfg_dir \
  --skip-invalid-epochs
```

## 4. Optional LALSuite Verification Tests

```bash
pytest -m igwn -v
```

When `lalpulsar` is not installed (e.g., on standard laptops and default GitHub Actions runners), `pytest -m igwn` skips `test_optional_real_lalsuite_import_when_available` rather than claiming live verification. In standard local and CI runs, only mocked interface tests (`test_lalsuite_isolated_dispatch_with_mocked_simulator`) execute; live LALSuite SFT synthesis and real LIGO archive ingestion have **not** been verified in CI and must be validated inside an authorized IGWN environment.
