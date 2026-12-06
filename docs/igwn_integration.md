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
# Availability + live antenna-pattern cross-check against lal.ComputeDetAMResponse:
pytest -m igwn -v

# Full live isolated (CWSimulator) + binary (lalpulsar_Makefakedata_v5) SFT synthesis
# and matched-filter amplitude/phase recovery with JPL DE405 ephemerides:
CW_EARTH_EPHEM=/path/to/earth00-40-DE405.dat.gz \
CW_SUN_EPHEM=/path/to/sun00-40-DE405.dat.gz \
pytest -m igwn -v
```

### Verification Scope (Transparent Separation)

- **Standard CI (`ubuntu-latest` / `macos-latest`):** `lalsuite` and JPL DE405 ephemerides are not installed in standard GitHub Actions runners, so `@pytest.mark.igwn` tests skip cleanly and CI verifies `LALPulsarTemplateBackend` via mocked interface tests (`test_lalsuite_isolated_dispatch_with_mocked_simulator`).
- **Local `v1.1.1` Live LALSuite Verification (`lalsuite 8.0.1.1` + DE405):** Verified locally in an isolated `venv_igwn` environment via `pytest -m igwn -v`, confirming `< 5 × 10⁻⁷` agreement between `compute_antenna_patterns` and `lal.ComputeDetAMResponse` (H1 & L1) as well as live isolated (`CWSimulator`) and eccentric binary (`lalpulsar_Makefakedata_v5`) SFT synthesis, authoritative SFT header reading, and exact matched-filter amplitude and phase recovery.
- **Real LIGO Strain Archives:** End-to-end ingestion of proprietary LIGO O4 strain SFTs requires an authorized IGWN computing environment and has not been re-run on live cluster strain data in this local release.
