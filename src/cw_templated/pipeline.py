"""
Resumable Parallel SFT Archive Auditor, Narrowband Backfill, and Analysis Orchestrator.

Implements crash-safe, pickle-free `.npz` shard persistence (`os.replace`), exact
GPS-timestamp set-difference auditing, idempotent daily template backfill, and
multi-process matched-filter execution across detectors and gating modes.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cw_templated.config import PipelineConfig, SFTConfig
from cw_templated.matched_filter import TemplatedMatchedFilter
from cw_templated.models import (
    Detector,
    EnsembleCalibrationSummary,
    GatingMode,
    PulsarInjection,
    PulsarRecoverySeries,
    SFTBandSlice,
)
from cw_templated.segments import SegmentIndex
from cw_templated.templates import TemplateBackend, find_closest_bin_index


class DayAuditStatus(str, Enum):
    """Integrity state of a daily SFT archive shard."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    MISSING = "missing"
    CORRUPT = "corrupt"
    EMPTY_UPSTREAM = "empty_upstream"


@dataclass(frozen=True, slots=True)
class DayAuditRecord:
    """Per-`(detector, gating_mode, date)` timestamp-level audit result."""

    detector: Detector
    gating_mode: GatingMode
    date: datetime.date
    status: DayAuditStatus
    upstream_sft_count: int
    missing_real_entries: int
    missing_template_entries: int
    corrupt_shards: int
    incomplete_pulsars: tuple[int, ...]


def iter_calendar_dates(
    start_date: datetime.date, end_date: datetime.date
) -> Iterable[datetime.date]:
    """Yield every calendar date in the inclusive interval `[start_date, end_date]`."""
    cur = start_date
    step = datetime.timedelta(days=1)
    while cur <= end_date:
        yield cur
        cur += step


def atomic_save_epoch_shard(
    target_path: str | Path, epoch_map: Mapping[int, SFTBandSlice | NDArray[np.float64]]
) -> None:
    """
    Crash-safe atomic write of a daily GPS-keyed narrowband SFT shard using
    compressed `.npz` storage (zero Python `pickle` execution required on load).
    """
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a PID-scoped temporary file in the target directory, then atomically rename
    tmp_path = path.with_name(f"{path.stem}.tmp.{os.getpid()}.npz")

    arrays_to_save: dict[str, NDArray[np.float64]] = {}
    for gps, val in sorted(epoch_map.items()):
        arr = (
            val.to_four_column_array()
            if isinstance(val, SFTBandSlice)
            else np.asarray(val, dtype=np.float64)
        )
        arrays_to_save[f"gps_{int(gps)}"] = arr

    np.savez_compressed(tmp_path, **arrays_to_save)
    os.replace(tmp_path, path)


def safe_load_epoch_shard(
    shard_path: str | Path, tsft_sec: float = 1800.0
) -> tuple[dict[int, SFTBandSlice] | None, str]:
    """
    Safely load a `.npz` daily SFT shard with `allow_pickle=False`.
    Returns `(dict_or_None, status)` where `status` is `'ok'`, `'missing'`, or `'corrupt'`.
    """
    path = Path(shard_path)
    if not path.exists():
        return None, "missing"
    try:
        with np.load(path, allow_pickle=False) as npz:
            out: dict[int, SFTBandSlice] = {}
            for key in npz.files:
                if not key.startswith("gps_"):
                    return None, "corrupt"
                gps = int(key.split("_", 1)[1])
                out[gps] = SFTBandSlice.from_four_column_array(
                    gps, npz[key], tsft_sec=tsft_sec
                )
            return out, "ok"
    except Exception:
        return None, "corrupt"


def slice_narrowband_spectrum(
    frequencies_hz: NDArray[np.float64],
    fourier_data: NDArray[np.complex128],
    gps_epoch: int,
    pulsar: PulsarInjection,
    *,
    tsft_sec: float = 1800.0,
    narrowband_hz: float = 2.0,
) -> SFTBandSlice:
    """Extract a narrowband `SFTBandSlice` centered on the pulsar's instantaneous frequency."""
    # Guard against 1-bin floating-point np.arange overshoot relative to SFT array length
    if frequencies_hz.size > fourier_data.size:
        frequencies_hz = frequencies_hz[: fourier_data.size]
    f_center = pulsar.instantaneous_frequency(float(gps_epoch))
    start_idx = find_closest_bin_index(frequencies_hz, f_center - 0.5 * narrowband_hz)
    end_idx = find_closest_bin_index(frequencies_hz, f_center + 0.5 * narrowband_hz)
    if end_idx < start_idx:
        start_idx, end_idx = end_idx, start_idx

    df = 1.0 / float(tsft_sec)
    start_bin = int(round(float(frequencies_hz[start_idx]) / df))
    length = end_idx - start_idx + 1
    bins = np.arange(start_bin, start_bin + length, dtype=np.int64)

    return SFTBandSlice(
        gps_epoch=int(gps_epoch),
        tsft_sec=float(tsft_sec),
        bin_indices=bins,
        frequencies_hz=frequencies_hz[start_idx : end_idx + 1].astype(np.float64, copy=True),
        fourier_data=fourier_data[start_idx : end_idx + 1].astype(np.complex128, copy=True),
    )


def shard_path_for(
    archive_root: Path,
    category: str,
    detector: Detector,
    gating_mode: GatingMode,
    pulsar_id: int,
    date: datetime.date,
) -> Path:
    """Build canonical shard path `<root>/<category>/<det>_<mode>/pulsar_<id>/<YYYY-MM-DD>.npz`."""
    return (
        archive_root
        / category
        / f"{detector.value}_{gating_mode.value}"
        / f"pulsar_{pulsar_id:02d}"
        / f"{date.isoformat()}.npz"
    )


def audit_archive_day(
    archive_root: Path,
    detector: Detector,
    gating_mode: GatingMode,
    date: datetime.date,
    upstream_gps_epochs: Sequence[int],
    pulsar_ids: Sequence[int],
    *,
    tsft_sec: float = 1800.0,
) -> DayAuditRecord:
    """Verify exact GPS-epoch set completeness across all pulsars for a single calendar date."""
    if not upstream_gps_epochs:
        return DayAuditRecord(
            detector=detector,
            gating_mode=gating_mode,
            date=date,
            status=DayAuditStatus.EMPTY_UPSTREAM,
            upstream_sft_count=0,
            missing_real_entries=0,
            missing_template_entries=0,
            corrupt_shards=0,
            incomplete_pulsars=(),
        )

    up_set = {int(g) for g in upstream_gps_epochs}
    up_n = len(up_set)

    missing_real = 0
    missing_tmpl = 0
    corrupt_shards = 0
    missing_shards = 0
    incomplete: list[int] = []

    # Inspect both real-strain and template shards for every pulsar on this date
    for pid in pulsar_ids:
        r_file = shard_path_for(archive_root, "real", detector, gating_mode, pid, date)
        t_file = shard_path_for(archive_root, "template", detector, gating_mode, pid, date)

        r_map, r_st = safe_load_epoch_shard(r_file, tsft_sec=tsft_sec)
        t_map, t_st = safe_load_epoch_shard(t_file, tsft_sec=tsft_sec)

        r_miss = up_n if r_map is None else len(up_set - set(r_map.keys()))
        t_miss = up_n if t_map is None else len(up_set - set(t_map.keys()))

        if r_st == "corrupt":
            corrupt_shards += 1
        elif r_st == "missing":
            missing_shards += 1

        if t_st == "corrupt":
            corrupt_shards += 1
        elif t_st == "missing":
            missing_shards += 1

        if r_miss > 0 or t_miss > 0:
            missing_real += r_miss
            missing_tmpl += t_miss
            incomplete.append(pid)

    # Classify day status for resumable backfill scheduling
    if corrupt_shards > 0:
        status = DayAuditStatus.CORRUPT
    elif not incomplete:
        status = DayAuditStatus.COMPLETE
    elif missing_shards == 2 * len(pulsar_ids):
        status = DayAuditStatus.MISSING
    else:
        status = DayAuditStatus.PARTIAL

    return DayAuditRecord(
        detector=detector,
        gating_mode=gating_mode,
        date=date,
        status=status,
        upstream_sft_count=up_n,
        missing_real_entries=missing_real,
        missing_template_entries=missing_tmpl,
        corrupt_shards=corrupt_shards,
        incomplete_pulsars=tuple(incomplete),
    )


def backfill_day_templates(
    archive_root: Path,
    detector: Detector,
    gating_mode: GatingMode,
    date: datetime.date,
    upstream_real_bands: Mapping[int, Mapping[int, SFTBandSlice]],
    pulsars: Sequence[PulsarInjection],
    backend: TemplateBackend,
    *,
    tsft_sec: int = 1800,
    narrowband_hz: float = 2.0,
) -> int:
    """
    Idempotently top up missing real & template SFT entries for a single day using
    atomic shard writes; already-complete GPS epochs are never recomputed.
    """
    added_entries = 0
    for pulsar in pulsars:
        pid = pulsar.pulsar_id
        day_real_input = upstream_real_bands.get(pid, {})
        if not day_real_input:
            continue

        r_file = shard_path_for(archive_root, "real", detector, gating_mode, pid, date)
        t_file = shard_path_for(archive_root, "template", detector, gating_mode, pid, date)

        r_existing, _ = safe_load_epoch_shard(r_file, tsft_sec=tsft_sec)
        t_existing, _ = safe_load_epoch_shard(t_file, tsft_sec=tsft_sec)
        r_dict = dict(r_existing or {})
        t_dict = dict(t_existing or {})

        r_dirty = False
        t_dirty = False

        # Compute only the set-difference GPS epochs absent from existing shards
        for gps, real_slice in sorted(day_real_input.items()):
            if gps not in r_dict:
                r_dict[gps] = real_slice
                r_dirty = True
                added_entries += 1
            if gps not in t_dict:
                t_dict[gps] = backend.synthesize_sft(
                    pulsar,
                    detector,
                    gps,
                    tsft_sec=tsft_sec,
                    min_freq_hz=float(real_slice.frequencies_hz[0]),
                    max_freq_hz=float(real_slice.frequencies_hz[-1]),
                    narrowband_hz=narrowband_hz,
                )
                t_dirty = True
                added_entries += 1

        if r_dirty:
            atomic_save_epoch_shard(r_file, r_dict)
        if t_dirty:
            atomic_save_epoch_shard(t_file, t_dict)

    return added_entries


def _analyze_pulsar_worker(
    args: tuple[
        PulsarInjection,
        Detector,
        GatingMode,
        dict[int, SFTBandSlice],
        dict[int, SFTBandSlice],
        SegmentIndex | None,
        SFTConfig,
    ],
) -> PulsarRecoverySeries:
    """Top-level picklable worker entrypoint for `ProcessPoolExecutor` pulsar tasks."""
    pulsar, detector, gating_mode, real_sfts, tmpl_sfts, segments, sft_cfg = args
    if segments is not None:
        real_sfts = segments.filter_epoch_dict(real_sfts, tsft_sec=sft_cfg.tsft_seconds)
        tmpl_sfts = segments.filter_epoch_dict(tmpl_sfts, tsft_sec=sft_cfg.tsft_seconds)
    engine = TemplatedMatchedFilter(sft_cfg)
    return engine.analyze(
        real_sfts,
        tmpl_sfts,
        pulsar,
        detector=detector,
        gating_mode=gating_mode,
    )


def run_ensemble_analysis(
    dataset_by_pulsar: Mapping[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]],
    pulsars: Sequence[PulsarInjection],
    *,
    detector: Detector = Detector.H1,
    gating_mode: GatingMode = GatingMode.UNGATED,
    segments: SegmentIndex | None = None,
    sft_config: SFTConfig | None = None,
    workers: int = 1,
) -> EnsembleCalibrationSummary:
    """
    Execute templated matched filtering across an entire pulsar catalog (serially or
    across a `ProcessPoolExecutor`) and compute inverse-variance ensemble metrics.
    """
    cfg = sft_config or SFTConfig()
    tasks = [
        (
            p,
            detector,
            gating_mode,
            dataset_by_pulsar[p.pulsar_id][0],
            dataset_by_pulsar[p.pulsar_id][1],
            segments,
            cfg,
        )
        for p in pulsars
        if p.pulsar_id in dataset_by_pulsar
    ]

    results: list[PulsarRecoverySeries] = []
    if workers <= 1 or len(tasks) <= 1:
        results = [_analyze_pulsar_worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futs = [pool.submit(_analyze_pulsar_worker, t) for t in tasks]
            for fut in as_completed(futs):
                results.append(fut.result())

    return EnsembleCalibrationSummary.from_results(detector, gating_mode, results)


def load_and_analyze_archive(
    config: PipelineConfig,
    pulsars: Sequence[PulsarInjection],
    detector: Detector,
    gating_mode: GatingMode,
) -> EnsembleCalibrationSummary:
    """Load daily `.npz` shards across `[start_date, end_date]` and run ensemble analysis."""
    seg_dir = config.paths.segments_root / detector.value
    segments = (
        SegmentIndex.from_directory(
            seg_dir, start_date=config.start_date, end_date=config.end_date
        )
        if seg_dir.is_dir()
        else None
    )

    dataset: dict[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]] = {}
    for pulsar in pulsars:
        r_all: dict[int, SFTBandSlice] = {}
        t_all: dict[int, SFTBandSlice] = {}
        for d in iter_calendar_dates(config.start_date, config.end_date):
            r_file = shard_path_for(
                config.paths.archive_root, "real", detector, gating_mode, pulsar.pulsar_id, d
            )
            t_file = shard_path_for(
                config.paths.archive_root,
                "template",
                detector,
                gating_mode,
                pulsar.pulsar_id,
                d,
            )
            r_day, r_st = safe_load_epoch_shard(r_file, tsft_sec=config.sft.tsft_seconds)
            t_day, t_st = safe_load_epoch_shard(t_file, tsft_sec=config.sft.tsft_seconds)
            if r_st == "ok" and t_st == "ok" and r_day and t_day:
                r_all.update(r_day)
                t_all.update(t_day)
        if r_all and t_all:
            dataset[pulsar.pulsar_id] = (r_all, t_all)

    return run_ensemble_analysis(
        dataset,
        pulsars,
        detector=detector,
        gating_mode=gating_mode,
        segments=segments,
        sft_config=config.sft,
        workers=config.workers,
    )
