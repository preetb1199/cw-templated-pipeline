# End-to-End Synthetic Tutorial

Every command below runs locally with **zero proprietary LIGO data**, **zero cluster credentials**, and **zero LALSuite dependencies**.

## 1. Quick Standalone Showcase (`demo`)

```bash
cw-templated demo --output-dir ./demo_output --epochs 96 --workers 2 --seed 2026
```

Inspect `./demo_output/index.html` in a browser. The output directory contains:
- `index.html` and `pulsars/*.html` (responsive static portal using relative paths),
- `calibration_summary.json` (machine-readable metrics + provenance + PRNG seed),
- `tables/{H1,L1}_{Ungated,Gated}_table.{tsv,csv}`,
- `figures/` (ensemble overviews, Gated vs. Ungated comparisons, and per-pulsar diagnostics).

## 2. Full Archive Lifecycle Workflow (`simulate` -> `audit` -> `backfill` -> `analyze`)

This workflow mirrors operational archive management using a locally synthesized `.npz` archive:

```bash
# Step A: Synthesize a standalone .npz archive, segment index, catalog.json, and pipeline.toml
cw-templated simulate --output-dir ./synthetic_ws --epochs 24 --seed 2026 --glitch-rate 0.20

# Step B: Validate the generated configuration
cw-templated validate-config --config ./synthetic_ws/pipeline.toml

# Step C: Audit archive integrity (exit code 0 = 100% complete)
cw-templated audit-archive \
  --config ./synthetic_ws/pipeline.toml \
  --catalog ./synthetic_ws/catalog.json \
  --json-out ./synthetic_ws/audit_report.json

# Step D: Demonstrate idempotent template backfill (re-generates only missing template shards)
cw-templated backfill-archive \
  --config ./synthetic_ws/pipeline.toml \
  --catalog ./synthetic_ws/catalog.json

# Step E: Run matched-filter analysis on the prepared archive
cw-templated analyze \
  --config ./synthetic_ws/pipeline.toml \
  --catalog ./synthetic_ws/catalog.json \
  --synthetic-label

# Step F: Regenerate a standalone HTML/TSV report directly from JSON
cw-templated report \
  --summary-json ./synthetic_ws/reports/calibration_summary.json \
  --output-dir ./synthetic_ws/regenerated_report
```

## 3. Programmatic Python API Example

```python
from cw_templated import (
    AnalyticCWSimulatorBackend,
    Detector,
    GatingMode,
    SFTConfig,
    TemplatedMatchedFilter,
    generate_synthetic_o4_catalog,
)

catalog = generate_synthetic_o4_catalog(seed=2026)
binary_pulsar = catalog[11]  # Eccentric synthetic binary pulsar (e = 0.12)
epochs = [1_368_979_218 + k * 3600 for k in range(48)]

sim = AnalyticCWSimulatorBackend(oversample_factor=4)
paired = sim.simulate_paired_observation_datasets(
    [binary_pulsar],
    Detector.H1,
    epochs,
    calibration_time_offset_us=12.5,
    glitch_rate=0.25,
    seed=2026,
)

engine = TemplatedMatchedFilter(SFTConfig(tsft_seconds=1800, off_source_sidebands=5))
res_ungated = engine.analyze(*paired.ungated[binary_pulsar.pulsar_id], binary_pulsar, gating_mode=GatingMode.UNGATED)
res_gated = engine.analyze(*paired.gated[binary_pulsar.pulsar_id], binary_pulsar, gating_mode=GatingMode.GATED)

print(f"Ungated: h0={res_ungated.final_h0:.3e} +/- {res_ungated.final_sigma_h0:.2e}, dt={res_ungated.time_offset_us:+.2f} us, SNR={res_ungated.final_snr:.1f}")
print(f"Gated  : h0={res_gated.final_h0:.3e} +/- {res_gated.final_sigma_h0:.2e}, dt={res_gated.time_offset_us:+.2f} us, SNR={res_gated.final_snr:.1f}")
```

An executable Jupyter notebook covering this walkthrough is provided at [notebooks/synthetic_cw_tutorial.ipynb](../notebooks/synthetic_cw_tutorial.ipynb).
