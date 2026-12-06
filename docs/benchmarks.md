# Performance & Scalability Benchmarks

All benchmarks below were measured locally using `cw-templated benchmark --seed 2026`. Machine-readable JSON results (including interquartile ranges, thread environment variables, and process peak RSS) are archived at [`docs/assets/benchmarks/benchmark_results.json`](assets/benchmarks/benchmark_results.json).

> **Scope Notice:** These measurements reflect uncontended local workstation execution on synthetic workloads and **do not** represent measured LIGO production-cluster performance. All timing runs execute a warm-up pass, verify exact numerical equivalence against reference implementations prior to timing, and measure wall-clock latency separately from `tracemalloc` allocation tracing.

## Hardware & Software Environment

- **Platform:** `macOS-27.0.1-arm64-arm-64bit` (`arm64`, 8 logical CPUs, multiprocessing start method `spawn`)
- **Python / NumPy:** Python `3.12.8`, NumPy `2.5.5`
- **Process Peak RSS:** `507.62 MiB`
- **PRNG Seed:** `2026`

![Measured Local Performance Benchmarks](assets/benchmarks/benchmark_scaling.png)

## 1. Cumulative IVW Accumulation: $O(N)$ Vectorized `cumsum` vs. $O(N^2)$ Prefix Loop

*(Numerical equivalence verified to `rtol = 1e-12` at every size prior to timing.)*

| SFT Epochs $N$ | Vectorized `cumsum` [ms] | Reference $O(N^2)$ Loop [ms] | Measured Speedup |
| ---: | ---: | ---: | ---: |
| 250 | 0.033 | 1.999 | 59.9x |
| 1,000 | 0.056 | 12.542 | 223.6x |
| 2,500 | 0.134 | 39.203 | 291.6x |
| 5,000 | 0.170 | 104.151 | 612.1x |
| 10,000 | 0.364 | 305.123 | 837.3x |

## 2. Segment Containment: $O(N \log M)$ `SegmentIndex` vs. $O(N \cdot M)$ Brute-Force

*(Bitwise boolean mask equivalence verified at every query size prior to timing.)*

| Queries $N$ | Coalesced Segments $M$ | `SegmentIndex` [ms] | Brute-Force Scan [ms] | Measured Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 1,035 | 0.081 | 22.478 | 278.4x |
| 1,000 | 1,035 | 0.150 | 140.679 | 938.6x |
| 5,000 | 1,035 | 0.705 | 718.432 | 1,018.9x |
| 15,000 | 1,035 | 1.508 | 2,267.756 | 1,503.5x |

## 3. Matched-Filter Runtime & Peak Traced Memory vs. SFT Count

*(Wall-clock timing measured without `tracemalloc` active; peak Python heap measured in a separate tracing pass.)*

| SFT Count ($N_{\text{SFT}}$) | Matched Filter [ms] | Time / SFT [ms] | Peak Traced Memory [MB] |
| ---: | ---: | ---: | ---: |
| 24 | 12.43 | 0.518 | 0.15 |
| 72 | 35.11 | 0.488 | 0.16 |
| 160 | 61.77 | 0.386 | 0.19 |
| 320 | 119.63 | 0.374 | 0.26 |

Per-epoch spectral processing scales linearly at **~0.37–0.52 ms/SFT** (~1,900–2,675 SFTs/s on a single core) with sub-megabyte incremental working memory (`tracemalloc`).

## 4. Synthetic Baseband Waveform Synthesis Throughput

| Source Type | SFTs | Total [ms] | Time / SFT [ms] | Throughput [SFT/s] |
| :--- | ---: | ---: | ---: | ---: |
| Isolated pulsar (`AnalyticCWSimulatorBackend`) | 40 | 368.4 | 9.21 | 108.6 |
| Eccentric binary ($e = 0.12$, numerical Kepler solver) | 40 | 495.3 | 12.38 | 80.8 |

## 5. Multi-Pulsar Analysis: Serial vs. Multiprocessing & Pulsar Scaling

### Serial Scaling with Pulsar Count (64 SFTs/pulsar)

| Pulsars | Total Wall-Clock [ms] | Time / Pulsar [ms] |
| ---: | ---: | ---: |
| 2 | 28.45 | 14.23 |
| 4 | 66.73 | 16.68 |
| 8 | 163.08 | 20.38 |
| 12 | 277.38 | 23.11 |

### Serial vs. `ProcessPoolExecutor` (12 Pulsars × 64 SFTs In-Memory)

*(Ensemble output equivalence verified to `rtol = 1e-12` across worker counts.)*

| Workers | Wall-Clock [s] | Speedup vs. Serial |
| ---: | ---: | ---: |
| 1 (Serial) | 0.277 | 1.00x |
| 2 (`ProcessPoolExecutor`) | 1.097 | 0.25x |
| 4 (`ProcessPoolExecutor`) | 1.089 | 0.25x |

**Practical Guidance:** Because vectorized NumPy matched filtering processes a 12-pulsar × 64-SFT in-memory workload in **277 ms**, spawning worker processes and pickling SFT arrays across IPC boundaries (`spawn` start method on macOS) dominates short runs. Use `workers = 1` for small/interactive workloads (< 500 SFTs/pulsar) and `workers > 1` for multi-month/full-run archive analyses involving thousands of SFTs per pulsar or I/O-heavy template backfill.

## Reproducing These Benchmarks Locally

```bash
cw-templated benchmark --output-dir ./benchmark_output --seed 2026
```
