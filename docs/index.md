# Documentation Index

Welcome to the technical documentation for **`cw-templated-pipeline`** — a reproducible Python framework implementing the **Coherent Frequency-Domain Templated Matched-Filter Method** for continuous-wave (CW) gravitational-wave hardware-injection verification during Advanced LIGO's O4 observing run.

## Associated Research Publication

- **Paper:** P. Baxi, J. Leviton, E. Morag, M. Pitkin, and K. Riles, *"Monitoring of continuous-wave hardware injections in LIGO interferometers during the O4 observing run"*, *Classical and Quantum Gravity* **43** (13), 135019 (2026).
- **DOI:** [10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb)
- **Preprint:** [arXiv:2601.09918](https://arxiv.org/abs/2601.09918)

## Documentation Map

| Guide | Contents |
| :--- | :--- |
| [Scientific Background](scientific_background.md) | Continuous-wave hardware injections in LIGO O4, monitoring goals, relationship between the operational O4 pipeline, this public package, the synthetic simulator, and external comparison methods ($\mathcal{F}$-statistic & Bayesian). |
| [Mathematical Formulation](mathematical_formulation.md) | Complete derivations: SFT normalization, 99%-power spectral support, complex matched filter, off-source sidebands, finite-DOF inverse-$\chi^2$ statistics, $O(N)$ IVW accumulation, uncertainty propagation, timing sign convention, low-SNR Ricean limits, and Keplerian binary delays. |
| [Software Architecture](architecture.md) | Module layout, Strategy-pattern backends, `SegmentIndex` interval tree, pickle-free atomic `.npz` archive persistence, parallel execution model, and public Python API. |
| [Data Formats & Schemas](data_formats.md) | Narrowband `.npz` shard format, pulsar catalog JSON / `.cfg` schemas, GPS segment files, and TSV/CSV/JSON/HTML output schemas. |
| [Configuration Reference](configuration.md) | Full TOML configuration schema, `SFTConfig` / `PathConfig` / `PipelineConfig` validation rules, and CLI subcommand reference. |
| [Tutorial & Walkthrough](tutorial.md) | Step-by-step executable walkthrough using 100% synthetic data: `demo`, `simulate`, `audit-archive`, `backfill-archive`, `analyze`, `report`, and Python API usage (plus companion Jupyter notebook). |
| [Reproducibility Guide](reproducibility.md) | Deterministic PRNG seeding, environment pinning, figure regeneration commands, and wheel build verification. |
| [Statistical Validation](validation.md) | Monte Carlo unbiasedness, finite-sideband ($K=5$) vs. asymptotic ($K=25$) pull calibration, Kepler solver accuracy, and controlled paired inverse-Tukey gating experiments. |
| [Performance Benchmarks](benchmarks.md) | Measured local computational scaling (vectorized IVW, `SegmentIndex`, SFT/pulsar scaling, peak memory, serial vs. multiprocessing) with hardware metadata. |
| [IGWN / LALSuite Integration](igwn_integration.md) | Using `LALPulsarTemplateBackend` with authorized SFT archives, JPL DE405 ephemerides, and optional `pytest -m igwn` tests. |
| [Scope & Limitations](limitations.md) | Explicit physical, statistical, and operational boundaries of the public package and synthetic simulator compared to the operational LIGO O4 cluster pipeline. |
