# Data Formats & Schemas

## 1. Narrowband SFT Archive Layout (`.npz`)

Prepared narrowband shards are stored in a deterministic directory hierarchy:

```text
<archive_root>/
├── real/
│   └── <DET>_<MODE>/              # e.g., H1_Ungated, H1_Gated, L1_Ungated, L1_Gated
│       └── pulsar_<ID:02d>/       # e.g., pulsar_00 .. pulsar_17
│           └── YYYY-MM-DD.npz
└── template/
    └── <DET>_<MODE>/
        └── pulsar_<ID:02d>/
            └── YYYY-MM-DD.npz
```

Each `.npz` file is a standard ZIP-compressed NumPy archive written and loaded with `allow_pickle=False` (duplicate ZIP member names are rejected as corrupt):
- **Metadata member (optional, v1.1+):** `__meta__.npy` stores a `uint8` UTF-8 JSON byte vector containing `format_version` (`"1.1"`), `pulsar_id`, `pulsar_fingerprint`, `detector`, `gating_mode`, `tsft_sec`, `provenance`, and `backend`. Legacy shards without `__meta__.npy` remain readable and untouched on full-coverage no-op backfills, but partial backfills refuse to mix newly synthesized templates into unverified legacy shards unless `overwrite_conflicts=True` (which regenerates the full shard so recorded provenance is truthful for every contained epoch).
- **Authoritative epoch manifest (`simulation_manifest.json` / `--manifest`):** Maps ISO calendar dates (`YYYY-MM-DD`) in `expected_epochs_by_date` to lists of expected GPS start epochs. Under the manifest contract, a date **present** with `[]` is an **explicitly confirmed empty observation day** (`AuditMode.AUTHORITATIVE`, `DayAuditStatus.EMPTY_UPSTREAM` when no shards exist on disk), whereas a date **absent** from the manifest is **uncovered** (`AuditMode.SELF_CONSISTENCY`, `DayAuditStatus.UNVERIFIED_EMPTY`, or `ValueError` when `require_complete_manifest=True` / `--require-complete-manifest`).
- **Epoch keys:** `gps_<int>` (e.g., `gps_1368979218`), one entry per SFT GPS start timestamp.
- **Values:** 2D `float64` arrays of shape `(N_bins, 4)` with columns:
  1. `col 0`: Exact non-negative integer DFT frequency bin index `b = round(f / df)` (non-integral or negative values are rejected)
  2. `col 1`: Frequency coordinate `f_b = b / T_SFT` [Hz]
  3. `col 2`: Real part $\operatorname{Re}[\tilde{x}(f_b)]$ [strain $\cdot$ s]
  4. `col 3`: Imaginary part $\operatorname{Im}[\tilde{x}(f_b)]$ [strain $\cdot$ s]

## 2. Active Injection Segment Files (`.txt`)

Stored under `<segments_root>/<DET>/` (e.g., `segments/H1/2024_06_15_CWINJ_segments.txt`):
- Plain whitespace-separated two-column ASCII files: `<start_gps> <end_gps>`.
- Leading `YYYY_MM_DD` or `YYYY-MM-DD` prefixes are used for optional date-range filtering in `SegmentIndex.from_directory`.
- Degenerate rows (`end <= start`) and non-finite entries are safely ignored; overlapping intervals are coalesced automatically.

## 3. Pulsar Catalog Formats

`load_pulsar_catalog(path)` accepts either:
1. **Portable JSON (`catalog.json`):**
   ```json
   {
     "pulsars": [
       {
         "pulsar_id": 0,
         "f0_hz": 138.0,
         "f1dot_hz_per_s": -1.2e-11,
         "ref_time_gps": 1368979218.0,
         "alpha_rad": 1.4,
         "delta_rad": -0.35,
         "psi_rad": 0.2,
         "phi0_rad": 0.5,
         "a_plus": 2.6075e-24,
         "a_cross": 2.45e-24,
         "orbital": null
       }
     ]
   }
   ```
   For binary pulsars, `"orbital"` is an object with `period_sec`, `asini_sec`, `t_asc_gps`, `eccentricity`, and `argp_rad`.
2. **Directory of LALSuite-style `.cfg` files:**
   Key-value text files containing standard keys (`Freq`, `f1dot`, `refTime`, `Alpha`, `Delta`, `psi`, `phi0`, either `(aPlus, aCross)` or `(h0, cosi)`, and optional `orbitasini`, `orbitPeriod`, `orbitTp`, `orbitEcc`, `orbitArgp`). Numeric `pulsar_id` is extracted from each filename.

## 4. Structured Output Schemas

- **TSV (`tables/<DET>_<MODE>_table.tsv`):** Tab-separated table with columns `PulsarID`, `Kind`, `Freq_Hz`, `Injected_h0`, `Recovered_h0`, `Sigma_h0`, `Phase_rad`, `Sigma_Phase_rad`, `Frac_Diff`, `Sigma_Frac_Diff`, `Time_Offset_us`, `Sigma_Time_Offset_us`, `Recovered_SNR`, `Expected_SNR`, `N_SFTs`, `Low_SNR_Regime`.
- **CSV (`tables/<DET>_<MODE>_table.csv`):** RFC 4180 comma-separated table with full double-precision scientific notation for downstream analysis scripts.
- **JSON (`calibration_summary.json`):** Strict RFC 8259 JSON (`allow_nan=False`, serializing mathematically undefined quantities such as phase at exact zero amplitude or $\chi^2_\nu$ about the mean for $N \le 1$ as `null`). Top-level keys:
  - `metadata`: `schema_version` (`"1.1"`), `pipeline_version`, `provenance` (`"synthetic"` / `"observational"` / `"unknown"`), `data_provenance`, `seed`, `tsft_seconds`, `sideband_ddof`, and simulation/run parameters.
  - `ensembles`: Array of per-`(detector, gating_mode)` calibration summaries including `included_amplitude_pulsar_ids`, `included_timing_pulsar_ids`, `excluded_timing_pulsar_ids`, `low_snr_pulsar_ids`, weighted fractional amplitude bias, weighted timing offset, $\chi^2_\nu$ against zero bias and about fitted mean, and per-pulsar recovery records (including `phase_defined` and `epoch_accounting`).
- **HTML5 Portal (`index.html` + `pulsars/*.html`):** Self-contained, HTML-escaped static HTML using strictly relative asset links and explicit 3-state provenance banners, portable across local directories and static web hosts.
