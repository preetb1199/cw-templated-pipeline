"""
Reproducible Local Performance & Scalability Benchmark Suite.

Measures actual wall-clock runtimes (with warm-up, median/IQR/min/max statistics, and
explicit numerical-equivalence assertions before timing) and peak memory (separate
`tracemalloc` pass plus OS peak RSS) across:
  1. Vectorized `O(N)` `cumsum` inverse-variance accumulation vs. reference `O(N^2)` loop
  2. Coalesced `O(N log M)` `SegmentIndex` vs. `O(N * M)` brute-force containment
  3. End-to-end matched-filter runtime & memory scaling with SFT count
  4. Synthetic waveform generation throughput (isolated vs. eccentric binary)
  5. Serial vs. `ProcessPoolExecutor` runtime across pulsar catalogs
  6. Serial runtime scaling with pulsar count

All measurements reflect the local execution host and must not be extrapolated as
measured LIGO production-cluster performance.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import platform
import resource
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cw_templated.config import SFTConfig
from cw_templated.matched_filter import TemplatedMatchedFilter
from cw_templated.models import Detector, GatingMode, SFTBandSlice
from cw_templated.pipeline import run_ensemble_analysis
from cw_templated.segments import SegmentIndex
from cw_templated.templates import AnalyticCWSimulatorBackend, generate_synthetic_o4_catalog


def _naive_ivw_prefix(
    vals: NDArray[np.float64], sigmas: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Straightforward O(N^2) prefix re-summation matching the original research loop."""
    n = vals.size
    best = np.empty(n, dtype=np.float64)
    sig_best = np.empty(n, dtype=np.float64)
    for idx in range(n):
        inv_v = 1.0 / np.square(sigmas[: idx + 1])
        w_sum = float(np.sum(inv_v))
        best[idx] = float(np.sum(vals[: idx + 1] * inv_v)) / w_sum
        sig_best[idx] = float(np.sqrt(1.0 / w_sum))
    return best, sig_best


def _vectorized_ivw_prefix(
    vals: NDArray[np.float64], sigmas: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized O(N) cumulative inverse-variance combination."""
    scale = float(np.median(sigmas))
    norm_w = np.square(scale / sigmas)
    cum_w = np.cumsum(norm_w)
    best = np.cumsum(vals * norm_w) / cum_w
    sig_best = scale / np.sqrt(cum_w)
    return best, sig_best


def _time_stats(
    fn: Callable[[], Any],
    *,
    repeats: int = 5,
    warmup: int = 1,
) -> dict[str, float]:
    """Run warm-up call(s) then return median, IQR, min, and max elapsed seconds."""
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    arr = np.asarray(samples, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median_s": float(q50),
        "iqr_s": float(q75 - q25),
        "min_s": float(np.min(arr)),
        "max_s": float(np.max(arr)),
    }


def _process_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB across macOS (bytes) and Linux (KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def run_benchmark_suite(
    *,
    quick: bool = False,
    seed: int = 2026,
    output_dir: Path | None = None,
    render_plots: bool = True,
) -> dict[str, Any]:
    """Execute the full reproducible benchmark suite and optionally write JSON/MD/PNG outputs."""
    rng = np.random.default_rng(seed)
    cpu_count = os.cpu_count() or 1
    repeats_fast = 3 if quick else 7
    repeats_slow = 2 if quick else 3

    # 1. Vectorized O(N) vs Naive O(N^2) cumulative IVW (with numerical equivalence check)
    ivw_sizes = [250, 1000, 2500] if quick else [250, 1000, 2500, 5000, 10000]
    ivw_rows: list[dict[str, float | int | bool]] = []
    for n in ivw_sizes:
        vals = rng.normal(3e-24, 2e-25, size=n)
        sigs = rng.uniform(1e-25, 4e-25, size=n)
        v_best, v_sig = _vectorized_ivw_prefix(vals, sigs)
        n_best, n_sig = _naive_ivw_prefix(vals, sigs)
        if not (
            np.allclose(v_best, n_best, rtol=1e-12, atol=0.0)
            and np.allclose(v_sig, n_sig, rtol=1e-12, atol=0.0)
        ):
            raise RuntimeError(f"IVW vectorized vs naive numerical mismatch at N={n}")

        def _run_vec(v: NDArray[np.float64] = vals, s: NDArray[np.float64] = sigs) -> Any:
            return _vectorized_ivw_prefix(v, s)

        def _run_naive(v: NDArray[np.float64] = vals, s: NDArray[np.float64] = sigs) -> Any:
            return _naive_ivw_prefix(v, s)

        st_vec = _time_stats(_run_vec, repeats=repeats_fast, warmup=1)
        st_naive = _time_stats(_run_naive, repeats=repeats_slow, warmup=1)
        ivw_rows.append(
            {
                "n_epochs": n,
                "vectorized_ms": st_vec["median_s"] * 1e3,
                "vectorized_iqr_ms": st_vec["iqr_s"] * 1e3,
                "naive_ms": st_naive["median_s"] * 1e3,
                "naive_iqr_ms": st_naive["iqr_s"] * 1e3,
                "speedup": st_naive["median_s"] / max(st_vec["median_s"], 1e-12),
                "equivalence_verified": True,
            }
        )

    # 2. SegmentIndex O(N log M) vs Brute-Force O(N * M) (exact mask equivalence check)
    n_intervals = 400 if quick else 1500
    raw_starts = np.cumsum(rng.uniform(3600.0, 14400.0, size=n_intervals)) + 1_368_979_218.0
    raw_ends = raw_starts + rng.uniform(2400.0, 10800.0, size=n_intervals)
    intervals = np.column_stack((raw_starts, raw_ends))
    seg_idx = SegmentIndex.from_intervals(intervals, strict_bounds=True)
    coalesced_pairs = [
        (float(seg_idx.starts[i]), float(seg_idx.ends[i]))
        for i in range(seg_idx.n_segments)
    ]

    query_sizes = [200, 1000, 3000] if quick else [200, 1000, 5000, 15000]
    seg_rows: list[dict[str, float | int | bool]] = []
    q_lo = float(raw_starts[0])
    q_hi = float(raw_ends[-1])
    for n_q in query_sizes:
        queries = rng.uniform(q_lo, q_hi, size=n_q)

        def _brute(qs: NDArray[np.float64] = queries) -> NDArray[np.bool_]:
            return np.array(
                [any((q > s and (q + 1800.0) < e) for s, e in coalesced_pairs) for q in qs],
                dtype=np.bool_,
            )

        mask_idx = seg_idx.contains(queries, tsft_sec=1800.0)
        mask_brute = _brute()
        if not np.array_equal(mask_idx, mask_brute):
            raise RuntimeError(f"SegmentIndex vs brute-force mask mismatch at N_q={n_q}")

        def _run_idx(qs: NDArray[np.float64] = queries) -> NDArray[np.bool_]:
            return seg_idx.contains(qs, tsft_sec=1800.0)

        st_idx = _time_stats(_run_idx, repeats=repeats_fast, warmup=1)
        st_brute = _time_stats(_brute, repeats=repeats_slow, warmup=1)
        seg_rows.append(
            {
                "n_queries": n_q,
                "n_segments": seg_idx.n_segments,
                "indexed_ms": st_idx["median_s"] * 1e3,
                "indexed_iqr_ms": st_idx["iqr_s"] * 1e3,
                "bruteforce_ms": st_brute["median_s"] * 1e3,
                "bruteforce_iqr_ms": st_brute["iqr_s"] * 1e3,
                "speedup": st_brute["median_s"] / max(st_idx["median_s"], 1e-12),
                "equivalence_verified": True,
            }
        )

    # 3. Matched-filter runtime (clean wall-clock) & separate peak traced memory vs SFT count
    catalog = generate_synthetic_o4_catalog(seed=seed)
    sim = AnalyticCWSimulatorBackend(oversample_factor=4)
    engine = TemplatedMatchedFilter(SFTConfig())
    sft_counts = [16, 48, 96] if quick else [24, 72, 160, 320]
    max_n = max(sft_counts)
    base_epochs = [1_368_979_218 + i * 3600 for i in range(max_n)]
    p_iso = catalog[4]
    ds_single = sim.simulate_observation_dataset(
        [p_iso],
        Detector.H1,
        base_epochs,
        gating_mode=GatingMode.UNGATED,
        glitch_rate=0.0,
        seed=seed,
    )[p_iso.pulsar_id]

    sft_rows: list[dict[str, float | int]] = []
    for n_s in sft_counts:
        sub_keys = base_epochs[:n_s]
        r_sub: dict[int, SFTBandSlice] = {k: ds_single[0][k] for k in sub_keys}
        t_sub: dict[int, SFTBandSlice] = {k: ds_single[1][k] for k in sub_keys}

        def _run_mf(
            r: dict[int, SFTBandSlice] = r_sub, t: dict[int, SFTBandSlice] = t_sub
        ) -> Any:
            return engine.analyze(r, t, p_iso)

        # Wall-clock timing WITHOUT tracemalloc overhead
        st_mf = _time_stats(_run_mf, repeats=repeats_slow, warmup=1)

        # Dedicated tracemalloc pass for peak Python heap allocation
        tracemalloc.start()
        try:
            engine.analyze(r_sub, t_sub, p_iso)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        elapsed_ms = st_mf["median_s"] * 1e3
        sft_rows.append(
            {
                "n_sfts": n_s,
                "matched_filter_ms": elapsed_ms,
                "matched_filter_iqr_ms": st_mf["iqr_s"] * 1e3,
                "ms_per_sft": elapsed_ms / n_s,
                "peak_memory_mb": peak_bytes / (1024.0 * 1024.0),
            }
        )

    # 4. Synthetic waveform generation throughput (isolated vs eccentric binary)
    n_wf = 12 if quick else 40
    wf_epochs = base_epochs[:n_wf]
    p_bin = catalog[-1]
    st_iso = _time_stats(
        lambda: [sim.synthesize_sft(p_iso, Detector.H1, g) for g in wf_epochs],
        repeats=repeats_slow,
        warmup=1,
    )
    st_bin = _time_stats(
        lambda: [sim.synthesize_sft(p_bin, Detector.H1, g) for g in wf_epochs],
        repeats=repeats_slow,
        warmup=1,
    )
    waveform_rows = [
        {
            "kind": "isolated",
            "n_sfts": n_wf,
            "total_ms": st_iso["median_s"] * 1e3,
            "iqr_ms": st_iso["iqr_s"] * 1e3,
            "ms_per_sft": (st_iso["median_s"] * 1e3) / n_wf,
            "sfts_per_sec": n_wf / max(st_iso["median_s"], 1e-12),
        },
        {
            "kind": "eccentric_binary",
            "n_sfts": n_wf,
            "total_ms": st_bin["median_s"] * 1e3,
            "iqr_ms": st_bin["iqr_s"] * 1e3,
            "ms_per_sft": (st_bin["median_s"] * 1e3) / n_wf,
            "sfts_per_sec": n_wf / max(st_bin["median_s"], 1e-12),
        },
    ]

    # 5. Serial vs multiprocessing & equivalence check
    par_epochs = base_epochs[: (24 if quick else 64)]
    par_catalog = catalog[: (6 if quick else 12)]
    par_ds = sim.simulate_observation_dataset(
        par_catalog,
        Detector.H1,
        par_epochs,
        gating_mode=GatingMode.UNGATED,
        glitch_rate=0.0,
        seed=seed,
    )
    worker_list = sorted({1, min(2, cpu_count), min(4, cpu_count)})
    par_rows: list[dict[str, float | int | bool]] = []
    serial_time = 0.0
    serial_h0_ref: list[float] | None = None
    for w in worker_list:
        ref_res = run_ensemble_analysis(
            par_ds, par_catalog, detector=Detector.H1, gating_mode=GatingMode.UNGATED, workers=w
        )
        cur_h0 = [r.final_h0 for r in ref_res.results]
        if w == 1:
            serial_h0_ref = cur_h0
        elif serial_h0_ref is not None and not np.allclose(
            cur_h0, serial_h0_ref, rtol=1e-12, atol=0.0
        ):
            raise RuntimeError(f"Multiprocessing workers={w} diverged from serial ensemble output.")

        def _run_par(nw: int = w) -> Any:
            return run_ensemble_analysis(
                par_ds,
                par_catalog,
                detector=Detector.H1,
                gating_mode=GatingMode.UNGATED,
                workers=nw,
            )

        st_par = _time_stats(_run_par, repeats=repeats_slow, warmup=0)
        elapsed_s = st_par["median_s"]
        if w == 1:
            serial_time = elapsed_s
        par_rows.append(
            {
                "workers": w,
                "n_pulsars": len(par_catalog),
                "n_sfts_per_pulsar": len(par_epochs),
                "wall_time_s": elapsed_s,
                "wall_time_iqr_s": st_par["iqr_s"],
                "speedup_vs_serial": serial_time / max(elapsed_s, 1e-12),
                "equivalence_verified": True,
            }
        )

    # 6. Runtime scaling with pulsar count (serial)
    pulsar_counts: Sequence[int] = [2, 4, 6] if quick else [2, 4, 8, 12]
    pulsar_rows: list[dict[str, float | int]] = []
    for n_p in pulsar_counts:
        sub_cat = par_catalog[:n_p]
        def _run_p(sc: Sequence[Any] = sub_cat) -> Any:
            return run_ensemble_analysis(
                par_ds, sc, detector=Detector.H1, gating_mode=GatingMode.UNGATED, workers=1
            )

        st_p = _time_stats(_run_p, repeats=repeats_slow, warmup=1)
        t_p = st_p["median_s"]
        pulsar_rows.append(
            {
                "n_pulsars": n_p,
                "n_sfts_per_pulsar": len(par_epochs),
                "wall_time_ms": t_p * 1e3,
                "wall_time_iqr_ms": st_p["iqr_s"] * 1e3,
                "ms_per_pulsar": (t_p * 1e3) / n_p,
            }
        )

    thread_env = {
        k: os.environ.get(k, "unset")
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    }

    results: dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "cpu_count": cpu_count,
            "mp_start_method": multiprocessing.get_start_method(),
            "thread_env": thread_env,
            "process_peak_rss_mb": round(_process_peak_rss_mb(), 2),
            "seed": seed,
            "quick_mode": quick,
        },
        "ivw_accumulation": ivw_rows,
        "segment_containment": seg_rows,
        "sft_scaling": sft_rows,
        "waveform_synthesis": waveform_rows,
        "parallel_scaling": par_rows,
        "pulsar_scaling": pulsar_rows,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "benchmark_results.json").write_text(
            json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (out / "benchmark_summary.md").write_text(
            format_benchmark_markdown(results), encoding="utf-8"
        )
        if render_plots:
            try:
                from cw_templated.plotting import plot_benchmark_results

                plot_benchmark_results(
                    results, out / "benchmark_scaling.png", save_svg=True
                )
            except ImportError:
                pass

    return results


def format_benchmark_markdown(results: dict[str, Any]) -> str:
    """Format measured benchmark outputs as reproducible GitHub-flavored Markdown tables."""
    env = results["environment"]
    lines = [
        "# Measured Local Performance Benchmarks",
        "",
        f"- **Platform:** `{env['platform']}` "
        f"(`{env['machine']}`, `{env['cpu_count']}` logical CPUs, "
        f"mp=`{env.get('mp_start_method', 'default')}`)",
        f"- **Python / NumPy:** Python `{env['python_version']}`, NumPy `{env['numpy_version']}`",
        f"- **Process Peak RSS:** `{env.get('process_peak_rss_mb', 'n/a')} MiB` "
        "(wall-clock timings exclude `tracemalloc` overhead; numerical equivalence verified)",
        f"- **Seed:** `{env['seed']}` (100% synthetic workloads; not LIGO cluster benchmarks)",
        "",
        "## 1. Cumulative IVW Accumulation: `O(N)` Vectorized vs. `O(N^2)` Reference",
        "",
        "| SFT Epochs `N` | Vectorized `cumsum` [ms] | Reference `O(N^2)` [ms] | Speedup |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for r in results["ivw_accumulation"]:
        lines.append(
            f"| {r['n_epochs']:,} | {r['vectorized_ms']:.3f} | "
            f"{r['naive_ms']:.3f} | {r['speedup']:.1f}x |"
        )

    lines.extend(
        [
            "",
            "## 2. Segment Containment: `O(N log M)` `SegmentIndex` vs. `O(N * M)` Brute-Force",
            "",
            "| Queries `N` | Coalesced `M` | `SegmentIndex` [ms] | Brute-Force [ms] | Speedup |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results["segment_containment"]:
        lines.append(
            f"| {r['n_queries']:,} | {r['n_segments']:,} | "
            f"{r['indexed_ms']:.3f} | {r['bruteforce_ms']:.3f} | {r['speedup']:.1f}x |"
        )

    lines.extend(
        [
            "",
            "## 3. Matched-Filter Runtime & Peak Traced Memory vs. SFT Count",
            "",
            "| SFT Count | Matched Filter [ms] | Time / SFT [ms] | Peak Traced Memory [MB] |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results["sft_scaling"]:
        lines.append(
            f"| {r['n_sfts']:,} | {r['matched_filter_ms']:.2f} | "
            f"{r['ms_per_sft']:.3f} | {r['peak_memory_mb']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Synthetic Baseband Waveform Generation Throughput",
            "",
            "| Source Type | SFTs | Total [ms] | Time / SFT [ms] | Throughput [SFT/s] |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results["waveform_synthesis"]:
        lines.append(
            f"| `{r['kind']}` | {r['n_sfts']} | {r['total_ms']:.1f} | "
            f"{r['ms_per_sft']:.2f} | {r['sfts_per_sec']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Multi-Pulsar Analysis: Serial vs. Multiprocessing",
            "",
            "| Workers | Pulsars | SFTs / Pulsar | Wall-Clock [s] | Speedup vs. Serial |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results["parallel_scaling"]:
        lines.append(
            f"| {r['workers']} | {r['n_pulsars']} | {r['n_sfts_per_pulsar']} | "
            f"{r['wall_time_s']:.3f} | {r['speedup_vs_serial']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## 6. Serial Runtime Scaling with Pulsar Count",
            "",
            "| Pulsars | SFTs / Pulsar | Total Wall-Clock [ms] | Time / Pulsar [ms] |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for r in results["pulsar_scaling"]:
        lines.append(
            f"| {r['n_pulsars']} | {r['n_sfts_per_pulsar']} | "
            f"{r['wall_time_ms']:.2f} | {r['ms_per_pulsar']:.2f} |"
        )

    return "\n".join(lines) + "\n"
