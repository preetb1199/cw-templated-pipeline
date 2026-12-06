# Performance & Scalability Benchmarks

All benchmarks below were measured locally using `cw-templated benchmark --seed 2026` (invoked via `scripts/generate_showcase_assets.py`).

> **Scope Notice:** These measurements reflect local workstation execution on synthetic workloads and **do not** represent measured LIGO production-cluster performance.

## Hardware & Software Environment

- **Platform:** `macOS-27.0.1-arm64-arm-64bit` (`arm64`, 8 logical CPUs)
- **Python / NumPy:** Python `3.12.8`, NumPy `2.5.5`
- **PRNG Seed:** `2026`

![Measured Local Performance Benchmarks](assets/benchmarks/benchmark_scaling.png)

## 1. Cumulative IVW Accumulation: $O(N)$ Vectorized `cumsum` vs. $O(N^2)$ Prefix Loop

| SFT Epochs $N$ | Vectorized `cumsum` [ms] | Reference $O(N^2)$ Loop [ms] | Measured Speedup |
| ---: | ---: | ---: | ---: |
| 250 | 0.025 | 1.183 | 48.1x |
| 1,000 | 0.035 | 5.339 | 150.9x |
| 2,500 | 0.052 | 15.958 | 304.4x |
| 5,000 | 0.150 | 50.210 | 333.6x |
| 10,000 | 0.162 | 146.041 | 900.3x |

## 2. Segment Containment: $O(N \log M)$ `SegmentIndex` vs. $O(N \cdot M)$ Brute-Force

| Queries $N$ | Coalesced Segments $M$ | `SegmentIndex` [ms] | Brute-Force Scan [ms] | Measured Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 1,035 | 0.036 | 25.389 | 713.5x |
| 1,000 | 1,035 | 0.103 | 80.342 | 781.9x |
| 5,000 | 1,035 | 0.314 | 412.540 | 1,313.1x |
| 15,000 | 1,035 | 1.299 | 1,520.263 | 1,170.4x |

## 3. Matched-Filter Runtime & Peak Traced Memory vs. SFT Count

| SFT Count ($N_{\text{SFT}}$) | Matched Filter [ms] | Time / SFT [ms] | Peak Traced Memory [MB] |
| ---: | ---: | ---: | ---: |
| 24 | 29.43 | 1.226 | 0.12 |
| 72 | 70.18 | 0.975 | 0.12 |
| 160 | 129.95 | 0.812 | 0.14 |
| 320 | 253.94 | 0.794 | 0.17 |

Per-epoch spectral processing scales linearly at **~0.79–0.97 ms/SFT** (~1,000–1,260 SFTs/s on a single core) with sub-megabyte incremental working memory (`tracemalloc`).

## 4. Synthetic Baseband Waveform Synthesis Throughput

| Source Type | SFTs | Total [ms] | Time / SFT [ms] | Throughput [SFT/s] |
| :--- | ---: | ---: | ---: | ---: |
| Isolated pulsar (`AnalyticCWSimulatorBackend`) | 40 | 97.66 | 2.44 | 409.6 |
| Eccentric binary ($e = 0.12$, numerical Kepler solver) | 40 | 172.00 | 4.30 | 232.6 |

## 5. Multi-Pulsar Analysis: Serial vs. Multiprocessing & Pulsar Scaling

### Serial Scaling with Pulsar Count (64 SFTs/pulsar)

| Pulsars | Total Wall-Clock [ms] | Time / Pulsar [ms] |
| ---: | ---: | ---: |
| 2 | 22.09 | 11.04 |
| 4 | 55.00 | 13.75 |
| 8 | 98.51 | 12.31 |
| 12 | 99.06 | 8.26 |

### Serial vs. `ProcessPoolExecutor` (12 Pulsars × 64 SFTs In-Memory)

| Workers | Wall-Clock [s] | Speedup vs. Serial |
| ---: | ---: | ---: |
| 1 (Serial) | 0.078 | 1.00x |
| 2 (`ProcessPoolExecutor`) | 1.186 | 0.07x |
| 4 (`ProcessPoolExecutor`) | 1.473 | 0.05x |

**Practical Guidance:** Because vectorized NumPy matched filtering processes a 12-pulsar × 64-SFT in-memory workload in **78 ms**, spawning worker processes and pickling SFT arrays across IPC boundaries (`spawn` start method on macOS) dominates short runs. Use `workers = 1` for small/interactive workloads (< 500 SFTs/pulsar) and `workers > 1` for multi-month/full-run archive analyses involving thousands of SFTs per pulsar or I/O-heavy template backfill.

## Reproducing These Benchmarks Locally

```bash
cw-templated benchmark --output-dir ./benchmark_output --seed 2026
```
