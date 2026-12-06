# Software Architecture

`cw-templated-pipeline` is structured as a modular, strictly typed (`mypy --strict`, PEP 561 `py.typed`) Python package under `src/cw_templated/`. Core numerical execution requires only `numpy` (and `tomli` on Python 3.10), while plotting (`matplotlib`) and IGWN SFT I/O (`lalsuite`, `astropy`) are cleanly isolated behind lazy optional imports.

## End-to-End Dataflow

![CW Templated Matched-Filter Pipeline Architecture](assets/architecture/pipeline_architecture.png)

*Vector original: [`docs/assets/architecture/pipeline_architecture.svg`](assets/architecture/pipeline_architecture.svg) (regenerated deterministically via `python scripts/generate_architecture_diagram.py`).*

```mermaid
flowchart LR
    subgraph Input["1. Ingestion & Active Segments"]
        SFT["Narrowband SFT Shards<br/>(.npz, allow_pickle=False)"]
        SEG["SegmentIndex<br/>O(M log M) Coalesced<br/>O(N log M) searchsorted"]
        CAT["Pulsar Catalog<br/>(JSON or .cfg)"]
    end

    subgraph Synthesis["2. TemplateBackend Protocol"]
        ANA["AnalyticCWSimulatorBackend<br/>JKS98 + Kepler Solver +<br/>Inverse-Tukey Time-Domain Gating"]
        LAL["LALPulsarTemplateBackend<br/>CWSimulator (Isolated)<br/>Makefakedata_v5 (Binary)"]
    end

    subgraph Core["3. TemplatedMatchedFilter"]
        VAL["Grid Alignment &<br/>Finiteness Validation"]
        SUP["99%-Power Support<br/>find_spectral_support"]
        MF["Zero-Lag P_0 + 2K Sidebands<br/>O(N) Vectorized IVW"]
        VAL --> SUP --> MF
    end

    subgraph Outputs["4. Calibration & Reporting"]
        ENS["EnsembleCalibrationSummary<br/>Weighted δh0/h0, Δt, χ²_ν"]
        FIG["Publication Plots<br/>(PNG + SVG, Provenance Tagged)"]
        REP["Static HTML5 Portal<br/>+ TSV / CSV / JSON"]
        ENS --> FIG --> REP
    end

    SFT --> VAL
    SEG --> VAL
    CAT --> Synthesis
    ANA --> VAL
    LAL --> VAL
    MF --> ENS
```

## Module Responsibilities

| Module | Responsibility | Key Public Symbols |
| :--- | :--- | :--- |
| `models.py` | Immutable frozen domain value objects (`@dataclass(frozen=True, slots=True)`), catalog JSON/CFG loaders, phase wrapping, ensemble IVW aggregation. | `Detector`, `GatingMode`, `OrbitalParameters`, `PulsarInjection`, `SFTBandSlice`, `PulsarRecoverySeries`, `EnsembleCalibrationSummary`, `wrap_phase_rad`, `load_pulsar_catalog` |
| `config.py` | Standards-compliant TOML configuration (`tomllib` / `tomli`) with strict validation and provenance serialization. | `SFTConfig`, `PathConfig`, `PipelineConfig` |
| `segments.py` | Coalesced GPS interval index supporting vectorized `numpy.searchsorted` containment queries with configurable inclusive/strict bounds. | `SegmentIndex` |
| `matched_filter.py` | Frequency-grid validation, greedy 99%-power spectral support, BLAS matrix-vector off-source sidebands, median-scaled $O(N)$ `cumsum` IVW accumulation with extreme-spread fallback, and unit-vector first-order error propagation with explicit `r = 0` undefined-phase handling. | `find_spectral_support`, `TemplatedMatchedFilter` |
| `templates.py` | Strategy-pattern `TemplateBackend` protocol, exact Newton-Raphson Kepler solver, JKS98 antenna patterns, controlled paired time-domain transient glitch + inverse-Tukey gating simulator, and `LALPulsarTemplateBackend`. | `TemplateBackend`, `AnalyticCWSimulatorBackend`, `LALPulsarTemplateBackend`, `solve_kepler_equation`, `compute_binary_roemer_delay`, `build_inverse_tukey_gate`, `compute_antenna_patterns` |
| `pipeline.py` | Pickle-free compressed `.npz` shard I/O with unique temporary files + `os.replace` (+ optional `fsync`), timestamp-level archive auditor, idempotent backfill, and serial/`ProcessPoolExecutor` orchestrator. | `atomic_save_epoch_shard`, `safe_load_epoch_shard`, `audit_archive_day`, `audit_archive_directory`, `backfill_day_templates`, `run_ensemble_analysis`, `load_and_analyze_archive` |
| `plotting.py` | Headless Matplotlib publication plotting suite (per-pulsar 4-plot diagnostics, 2×2 ensemble overview, Gated vs. Ungated comparison, Monte Carlo validation, benchmark scaling) supporting PNG and SVG outputs. | `plot_pulsar_diagnostics`, `plot_ensemble_summary_suite`, `plot_gated_vs_ungated_comparison`, `plot_statistical_validation`, `plot_benchmark_results`, `logsafe_asymmetric_yerr` |
| `reporting.py` | Zero-JS responsive HTML5 master portal with per-pulsar subpages, TSV/CSV exporters, and provenance-enriched JSON output using strictly relative links. | `export_calibration_tsv`, `export_calibration_csv`, `export_summary_json`, `build_html_dashboard` |
| `benchmarks.py` | Reproducible local performance and memory scaling benchmark suite. | `run_benchmark_suite`, `format_benchmark_markdown` |
| `cli.py` | Eight-subcommand CLI (`cw-templated`) exposing the full standalone synthetic and archive workflows. | `build_parser`, `main`, `run_synthetic_demo`, `run_simulate_archive` |

## Persistence, Atomic Replacement, and Concurrency Model

- **Pickle-Free Serialization:** Shards are written via `zipfile.ZipFile` + `numpy.save(..., allow_pickle=False)` and loaded via `np.load(..., allow_pickle=False)`, eliminating arbitrary code execution risks associated with pickled `.npy` object dictionaries.
- **Atomic Replacement vs. Crash Durability:** Each shard is written into a unique temporary file in the target directory (`tempfile.mkstemp`) and promoted via POSIX `os.replace`, guaranteeing that readers never observe a partially written file. Passing `fsync=True` additionally flushes OS page caches to disk prior to rename for stronger power-loss durability.
- **Parallel Partitioning:** `run_ensemble_analysis` parallelizes cleanly across disjoint `pulsar_id` workloads via `ProcessPoolExecutor`. Concurrent writers should never target the same `(detector, gating_mode, pulsar_id, date)` shard simultaneously without external locking.
