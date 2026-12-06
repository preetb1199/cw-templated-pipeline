"""
Resumable Parallel SFT Archive Auditor, Narrowband Backfill, and Analysis Orchestrator.

Implements pickle-free compressed `.npz` shard persistence with atomic directory-entry
replacement (`os.replace`), optional file + parent-directory `fsync`, versioned archive
metadata (`__meta__.npy` UTF-8 JSON bytes), authoritative vs. self-consistency auditing,
provenance-verified idempotent backfill, and strict/permissive parallel matched-filter
execution across detectors and gating modes.
"""

from __future__ import annotations

import datetime
import io
import json
import logging
import os
import tempfile
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cw_templated.config import PipelineConfig, SFTConfig
from cw_templated.matched_filter import TemplatedMatchedFilter
from cw_templated.models import (
    DataProvenance,
    Detector,
    EnsembleCalibrationSummary,
    GatingMode,
    PulsarInjection,
    PulsarRecoverySeries,
    SFTBandSlice,
)
from cw_templated.segments import SegmentIndex
from cw_templated.templates import TemplateBackend, find_closest_bin_index

logger = logging.getLogger(__name__)

ARCHIVE_FORMAT_VERSION = "1.1"
_META_MEMBER_KEY = "__meta__"


class AuditMode(str, Enum):
    """Whether an archive audit checked against an authoritative manifest or self-consistency."""

    AUTHORITATIVE = "authoritative"
    SELF_CONSISTENCY = "self_consistency"


class DayAuditStatus(str, Enum):
    """Integrity state of a daily SFT archive shard."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    MISSING = "missing"
    CORRUPT = "corrupt"
    EMPTY_UPSTREAM = "empty_upstream"
    UNVERIFIED_EMPTY = "unverified_empty"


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
    extra_entries: int = 0
    audit_mode: AuditMode = AuditMode.AUTHORITATIVE


def iter_calendar_dates(
    start_date: datetime.date, end_date: datetime.date
) -> Iterable[datetime.date]:
    """Yield every calendar date in the inclusive interval `[start_date, end_date]`."""
    cur = start_date
    step = datetime.timedelta(days=1)
    while cur <= end_date:
        yield cur
        cur += step


def _fsync_directory(directory: Path) -> None:
    """Best-effort POSIX parent-directory fsync after atomic rename."""
    if os.name != "posix":
        return
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def atomic_save_epoch_shard(
    target_path: str | Path,
    epoch_map: Mapping[int, SFTBandSlice | NDArray[np.float64]],
    *,
    fsync: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """
    Write a GPS-keyed narrowband SFT shard to compressed `.npz` storage using a unique
    same-directory temporary file followed by atomic POSIX replacement (`os.replace`).

    Notes on durability & concurrency
    ---------------------------------
    - Writing into a unique temporary file in the target directory and renaming via
      `os.replace` guarantees atomic replacement of the directory entry.
    - Setting `fsync=True` flushes both the file descriptor and (on POSIX) the parent
      directory entry to storage, improving crash durability on power loss.
    - Concurrent writers to the *same* shard are not lock-coordinated; callers should
      partition work across disjoint `(detector, gating_mode, pulsar_id, date)` shards.
    - Optional versioned metadata is embedded as pickle-free UTF-8 `uint8` bytes
      (`__meta__.npy`) with `allow_pickle=False`.
    """
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}.",
        suffix=".tmp.npz",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as raw_fh:
            with zipfile.ZipFile(raw_fh, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                if metadata is not None:
                    meta_payload = {"format_version": ARCHIVE_FORMAT_VERSION, **dict(metadata)}
                    meta_bytes = np.frombuffer(
                        json.dumps(meta_payload, sort_keys=True, allow_nan=False).encode("utf-8"),
                        dtype=np.uint8,
                    )
                    mbuf = io.BytesIO()
                    np.save(mbuf, meta_bytes, allow_pickle=False)
                    zf.writestr(f"{_META_MEMBER_KEY}.npy", mbuf.getvalue())

                for gps, val in sorted(epoch_map.items()):
                    arr = (
                        val.to_four_column_array()
                        if isinstance(val, SFTBandSlice)
                        else np.asarray(val, dtype=np.float64)
                    )
                    if arr.ndim != 2 or arr.shape[1] != 4:
                        raise ValueError(
                            f"Epoch {gps}: expected (N, 4) float64 array, got shape {arr.shape}"
                        )
                    buf = io.BytesIO()
                    np.save(buf, arr, allow_pickle=False)
                    zf.writestr(f"gps_{int(gps)}.npy", buf.getvalue())
            raw_fh.flush()
            if fsync:
                os.fsync(raw_fh.fileno())
        os.replace(tmp_path, path)
        if fsync:
            _fsync_directory(path.parent)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def safe_load_epoch_shard_with_metadata(
    shard_path: str | Path, tsft_sec: float = 1800.0
) -> tuple[dict[int, SFTBandSlice] | None, dict[str, Any] | None, str]:
    """
    Safely load a `.npz` daily SFT shard and optional versioned metadata (`allow_pickle=False`).

    Returns `(epochs_or_None, metadata_or_None, status)` where `status` is `'ok'`,
    `'missing'`, or `'corrupt'`. Legacy `.npz` shards without `__meta__.npy` load cleanly
    with `metadata = None`.
    """
    path = Path(shard_path)
    if not path.exists():
        return None, None, "missing"
    try:
        # Reject duplicate ZIP member entries explicitly
        with zipfile.ZipFile(path, mode="r") as zf:
            names = zf.namelist()
            if len(set(names)) != len(names):
                return None, None, "corrupt"

        with np.load(path, allow_pickle=False) as npz:
            out: dict[int, SFTBandSlice] = {}
            meta: dict[str, Any] | None = None
            for key in npz.files:
                if key == _META_MEMBER_KEY:
                    raw_u8 = np.asarray(npz[key], dtype=np.uint8)
                    parsed = json.loads(raw_u8.tobytes().decode("utf-8"))
                    if not isinstance(parsed, dict):
                        return None, None, "corrupt"
                    meta = parsed
                    continue
                if not key.startswith("gps_"):
                    return None, None, "corrupt"
                gps = int(key.split("_", 1)[1])
                arr = np.asarray(npz[key], dtype=np.float64)
                out[gps] = SFTBandSlice.from_four_column_array(gps, arr, tsft_sec=tsft_sec)
            return out, meta, "ok"
    except Exception:
        return None, None, "corrupt"


def safe_load_epoch_shard(
    shard_path: str | Path, tsft_sec: float = 1800.0
) -> tuple[dict[int, SFTBandSlice] | None, str]:
    """
    Safely load a `.npz` daily SFT shard with `allow_pickle=False`.
    Returns `(dict_or_None, status)` where `status` is `'ok'`, `'missing'`, or `'corrupt'`.
    """
    epochs, _, status = safe_load_epoch_shard_with_metadata(shard_path, tsft_sec=tsft_sec)
    return epochs, status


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
    if frequencies_hz.ndim != 1 or fourier_data.ndim != 1:
        raise ValueError("frequencies_hz and fourier_data must be 1D arrays.")
    if frequencies_hz.size > fourier_data.size:
        frequencies_hz = frequencies_hz[: fourier_data.size]
    elif frequencies_hz.size < fourier_data.size:
        raise ValueError(
            f"frequencies_hz length ({frequencies_hz.size}) < "
            f"fourier_data length ({fourier_data.size})."
        )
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
    audit_mode: AuditMode = AuditMode.AUTHORITATIVE,
) -> DayAuditRecord:
    """Verify exact GPS-epoch set completeness across all pulsars for a single calendar date."""
    if not upstream_gps_epochs:
        extra_on_empty = 0
        corrupt_on_empty = 0
        for pid in pulsar_ids:
            for cat in ("real", "template"):
                loaded, st = safe_load_epoch_shard(
                    shard_path_for(archive_root, cat, detector, gating_mode, pid, date),
                    tsft_sec=tsft_sec,
                )
                if st == "corrupt":
                    corrupt_on_empty += 1
                elif st == "ok" and loaded:
                    extra_on_empty += len(loaded)
        status = DayAuditStatus.CORRUPT if corrupt_on_empty > 0 else DayAuditStatus.EMPTY_UPSTREAM
        return DayAuditRecord(
            detector=detector,
            gating_mode=gating_mode,
            date=date,
            status=status,
            upstream_sft_count=0,
            missing_real_entries=0,
            missing_template_entries=0,
            corrupt_shards=corrupt_on_empty,
            incomplete_pulsars=(),
            extra_entries=extra_on_empty,
            audit_mode=audit_mode,
        )

    up_set = {int(g) for g in upstream_gps_epochs}
    up_n = len(up_set)

    missing_real = 0
    missing_tmpl = 0
    extra_entries = 0
    corrupt_shards = 0
    missing_shards = 0
    incomplete: list[int] = []

    for pid in pulsar_ids:
        r_file = shard_path_for(archive_root, "real", detector, gating_mode, pid, date)
        t_file = shard_path_for(archive_root, "template", detector, gating_mode, pid, date)

        r_map, r_st = safe_load_epoch_shard(r_file, tsft_sec=tsft_sec)
        t_map, t_st = safe_load_epoch_shard(t_file, tsft_sec=tsft_sec)

        r_miss = up_n if r_map is None else len(up_set - set(r_map.keys()))
        t_miss = up_n if t_map is None else len(up_set - set(t_map.keys()))
        if r_map is not None:
            extra_entries += len(set(r_map.keys()) - up_set)
        if t_map is not None:
            extra_entries += len(set(t_map.keys()) - up_set)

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
        extra_entries=extra_entries,
        audit_mode=audit_mode,
    )


def _audit_self_consistency_day(
    archive_root: Path,
    detector: Detector,
    gating_mode: GatingMode,
    day: datetime.date,
    pulsar_ids: Sequence[int],
    *,
    tsft_sec: float = 1800.0,
) -> DayAuditRecord:
    """Audit one day via internal archive self-consistency (no authoritative manifest entry)."""
    day_union: set[int] = set()
    any_file_present = False
    corrupt_count = 0
    corrupt_pids: list[int] = []
    for pid in pulsar_ids:
        pid_corrupt = False
        for cat in ("real", "template"):
            shard = shard_path_for(archive_root, cat, detector, gating_mode, pid, day)
            if shard.exists():
                any_file_present = True
                loaded, status = safe_load_epoch_shard(shard, tsft_sec=tsft_sec)
                if status == "ok" and loaded:
                    day_union.update(loaded.keys())
                elif status == "corrupt":
                    corrupt_count += 1
                    pid_corrupt = True
        if pid_corrupt:
            corrupt_pids.append(pid)

    if not any_file_present:
        return DayAuditRecord(
            detector=detector,
            gating_mode=gating_mode,
            date=day,
            status=DayAuditStatus.UNVERIFIED_EMPTY,
            upstream_sft_count=0,
            missing_real_entries=0,
            missing_template_entries=0,
            corrupt_shards=0,
            incomplete_pulsars=(),
            extra_entries=0,
            audit_mode=AuditMode.SELF_CONSISTENCY,
        )

    if not day_union:
        return DayAuditRecord(
            detector=detector,
            gating_mode=gating_mode,
            date=day,
            status=DayAuditStatus.CORRUPT,
            upstream_sft_count=0,
            missing_real_entries=0,
            missing_template_entries=0,
            corrupt_shards=corrupt_count,
            incomplete_pulsars=tuple(corrupt_pids),
            extra_entries=0,
            audit_mode=AuditMode.SELF_CONSISTENCY,
        )

    return audit_archive_day(
        archive_root,
        detector,
        gating_mode,
        day,
        sorted(day_union),
        pulsar_ids,
        tsft_sec=tsft_sec,
        audit_mode=AuditMode.SELF_CONSISTENCY,
    )


def audit_archive_directory(
    archive_root: Path,
    detector: Detector,
    gating_mode: GatingMode,
    start_date: datetime.date,
    end_date: datetime.date,
    pulsar_ids: Sequence[int],
    *,
    tsft_sec: float = 1800.0,
    expected_epochs_by_date: Mapping[datetime.date, Sequence[int]] | None = None,
    require_complete_manifest: bool = False,
) -> list[DayAuditRecord]:
    """
    Audit an existing `.npz` archive across `[start_date, end_date]`.

    Authoritative Manifest Contract
    -------------------------------
    When `expected_epochs_by_date` is supplied:
      - A calendar date **present** as a key with an empty sequence (`manifest[day] == []`)
        is an **explicitly confirmed empty observation day** and is audited in
        `AuditMode.AUTHORITATIVE` (`DayAuditStatus.EMPTY_UPSTREAM` if no shards exist on disk).
      - A calendar date **present** as a key with non-empty GPS epochs is verified
        authoritatively against that exact epoch set (`COMPLETE`, `PARTIAL`, `MISSING`,
        `CORRUPT`, plus `extra_entries`).
      - A calendar date **absent** from `expected_epochs_by_date` has **no authoritative
        coverage**: if `require_complete_manifest=True`, `ValueError` is raised; otherwise
        that uncovered date falls back to `AuditMode.SELF_CONSISTENCY` (`UNVERIFIED_EMPTY`
        if zero files exist on disk), never falsely claiming `EMPTY_UPSTREAM`.

    When `expected_epochs_by_date` is `None`, every day is audited in
    `AuditMode.SELF_CONSISTENCY`.
    """
    all_days = iter_calendar_dates(start_date, end_date)
    if expected_epochs_by_date is not None and require_complete_manifest:
        missing_dates = [d.isoformat() for d in all_days if d not in expected_epochs_by_date]
        if missing_dates:
            raise ValueError(
                "Authoritative epoch manifest is incomplete; absent calendar date(s): "
                f"{missing_dates}. Include empty lists [] for confirmed zero-SFT days."
            )

    records: list[DayAuditRecord] = []
    for day in all_days:
        if expected_epochs_by_date is not None and day in expected_epochs_by_date:
            records.append(
                audit_archive_day(
                    archive_root,
                    detector,
                    gating_mode,
                    day,
                    expected_epochs_by_date[day],
                    pulsar_ids,
                    tsft_sec=tsft_sec,
                    audit_mode=AuditMode.AUTHORITATIVE,
                )
            )
        else:
            records.append(
                _audit_self_consistency_day(
                    archive_root,
                    detector,
                    gating_mode,
                    day,
                    pulsar_ids,
                    tsft_sec=tsft_sec,
                )
            )
    return records


def _backend_identifier(backend: TemplateBackend) -> str:
    return type(backend).__name__


def _check_template_metadata_compatibility(
    existing_meta: Mapping[str, Any] | None,
    *,
    pulsar: PulsarInjection,
    detector: Detector,
    tsft_sec: int,
    backend_name: str,
    shard_path: Path,
) -> None:
    """Reject silent mixing of templates with conflicting or unknown provenance."""
    if existing_meta is None:
        raise ValueError(
            f"Legacy template shard {shard_path} has unknown provenance (missing __meta__.npy); "
            f"refusing to mix newly synthesized templates ({backend_name}) with unverified legacy "
            "entries. Pass overwrite_conflicts=True to regenerate the full shard cleanly."
        )
    expected_fp = pulsar.parameter_fingerprint()
    conflicts: list[str] = []
    if existing_meta.get("pulsar_fingerprint") != expected_fp:
        conflicts.append(
            f"pulsar_fingerprint ({existing_meta.get('pulsar_fingerprint')} != {expected_fp})"
        )
    if existing_meta.get("backend") != backend_name:
        conflicts.append(f"backend ({existing_meta.get('backend')} != {backend_name})")
    if existing_meta.get("tsft_sec") not in (None, float(tsft_sec), int(tsft_sec)):
        conflicts.append(f"tsft_sec ({existing_meta.get('tsft_sec')} != {tsft_sec})")
    if existing_meta.get("detector") not in (None, detector.value):
        conflicts.append(f"detector ({existing_meta.get('detector')} != {detector.value})")
    if conflicts:
        raise ValueError(
            f"Template provenance conflict in {shard_path}: {', '.join(conflicts)}. "
            "Pass overwrite_conflicts=True to regenerate conflicting template shards."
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
    fsync: bool = False,
    provenance: DataProvenance = DataProvenance.UNKNOWN,
    overwrite_conflicts: bool = False,
) -> int:
    """
    Idempotently top up missing real & template SFT entries for a single day using
    atomic shard writes, verifying provenance and frequency-grid compatibility before
    reusing existing template entries.

    Legacy template shards lacking `__meta__.npy` (or missing `backend` /
    `pulsar_fingerprint` fields) are left untouched when all requested epochs are already
    present, but refuse partial backfill unless `overwrite_conflicts=True` (in which case
    the full template shard is regenerated so shard-level provenance metadata is truthful
    for every contained epoch).
    """
    added_entries = 0
    backend_name = _backend_identifier(backend)
    for pulsar in pulsars:
        pid = pulsar.pulsar_id
        day_real_input = upstream_real_bands.get(pid, {})
        if not day_real_input:
            continue

        r_file = shard_path_for(archive_root, "real", detector, gating_mode, pid, date)
        t_file = shard_path_for(archive_root, "template", detector, gating_mode, pid, date)

        r_existing, r_meta, r_st = safe_load_epoch_shard_with_metadata(r_file, tsft_sec=tsft_sec)
        t_existing, t_meta, t_st = safe_load_epoch_shard_with_metadata(t_file, tsft_sec=tsft_sec)

        if t_st == "corrupt":
            logger.warning("Replacing corrupted template shard %s during backfill.", t_file)
            t_existing = None
            t_meta = None

        if t_st == "ok" and t_existing:
            needs_template_write = any(
                (gps not in t_existing)
                or (not np.array_equal(t_existing[gps].bin_indices, real_slice.bin_indices))
                for gps, real_slice in day_real_input.items()
            )
            # Check metadata compatibility whenever metadata exists OR partial backfill would
            # write shard-level provenance onto an unverified legacy shard.
            if t_meta is not None or needs_template_write:
                try:
                    _check_template_metadata_compatibility(
                        t_meta,
                        pulsar=pulsar,
                        detector=detector,
                        tsft_sec=tsft_sec,
                        backend_name=backend_name,
                        shard_path=t_file,
                    )
                except ValueError:
                    if not overwrite_conflicts:
                        raise
                    logger.warning(
                        "Regenerating template shard %s with verified provenance "
                        "(overwrite_conflicts=True).",
                        t_file,
                    )
                    t_existing = None
                    t_meta = None

        r_dict = dict(r_existing or {})
        t_dict = dict(t_existing or {})
        r_dirty = False
        t_dirty = False

        for gps, real_slice in sorted(day_real_input.items()):
            if gps not in r_dict:
                r_dict[gps] = real_slice
                r_dirty = True
                added_entries += 1
            if gps in t_dict:
                # Verify frequency-grid compatibility with existing cached template
                if not np.array_equal(t_dict[gps].bin_indices, real_slice.bin_indices):
                    if not overwrite_conflicts:
                        raise ValueError(
                            f"Existing template at GPS {gps} in {t_file} has incompatible "
                            "DFT bin grid relative to real SFT."
                        )
                    del t_dict[gps]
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

        base_meta: dict[str, Any] = {
            "detector": detector.value,
            "gating_mode": gating_mode.value,
            "pulsar_id": pid,
            "tsft_sec": int(tsft_sec),
            "pulsar_fingerprint": pulsar.parameter_fingerprint(),
            "provenance": provenance.value,
        }
        if r_dirty:
            atomic_save_epoch_shard(
                r_file,
                r_dict,
                fsync=fsync,
                metadata={**base_meta, "category": "real"},
            )
        if t_dirty:
            atomic_save_epoch_shard(
                t_file,
                t_dict,
                fsync=fsync,
                metadata={**base_meta, "category": "template", "backend": backend_name},
            )

    return added_entries


def backfill_missing_templates_from_real_shards(
    archive_root: Path,
    detector: Detector,
    gating_mode: GatingMode,
    start_date: datetime.date,
    end_date: datetime.date,
    pulsars: Sequence[PulsarInjection],
    backend: TemplateBackend,
    *,
    tsft_sec: int = 1800,
    narrowband_hz: float = 2.0,
    fsync: bool = False,
    provenance: DataProvenance = DataProvenance.UNKNOWN,
    overwrite_conflicts: bool = False,
) -> int:
    """
    Scan existing `real` shards across `[start_date, end_date]` and idempotently synthesize
    any missing `template` shard entries on the exact matching frequency grids.
    """
    total_added = 0
    for day in iter_calendar_dates(start_date, end_date):
        day_real: dict[int, dict[int, SFTBandSlice]] = {}
        for pulsar in pulsars:
            r_file = shard_path_for(
                archive_root, "real", detector, gating_mode, pulsar.pulsar_id, day
            )
            loaded, status = safe_load_epoch_shard(r_file, tsft_sec=tsft_sec)
            if status == "ok" and loaded:
                day_real[pulsar.pulsar_id] = loaded
        if day_real:
            total_added += backfill_day_templates(
                archive_root,
                detector,
                gating_mode,
                day,
                day_real,
                pulsars,
                backend,
                tsft_sec=tsft_sec,
                narrowband_hz=narrowband_hz,
                fsync=fsync,
                provenance=provenance,
                overwrite_conflicts=overwrite_conflicts,
            )
    return total_added


def _analyze_pulsar_worker(
    args: tuple[
        PulsarInjection,
        Detector,
        GatingMode,
        dict[int, SFTBandSlice],
        dict[int, SFTBandSlice],
        SegmentIndex | None,
        SFTConfig,
        bool,
    ],
) -> PulsarRecoverySeries:
    """Top-level picklable worker entrypoint for `ProcessPoolExecutor` pulsar tasks."""
    pulsar, detector, gating_mode, real_sfts, tmpl_sfts, segments, sft_cfg, skip_invalid = args
    n_seg_excluded = 0
    if segments is not None:
        n_before = len(set(real_sfts.keys()) & set(tmpl_sfts.keys()))
        real_sfts = segments.filter_epoch_dict(real_sfts, tsft_sec=sft_cfg.tsft_seconds)
        tmpl_sfts = segments.filter_epoch_dict(tmpl_sfts, tsft_sec=sft_cfg.tsft_seconds)
        n_after = len(set(real_sfts.keys()) & set(tmpl_sfts.keys()))
        n_seg_excluded = max(0, n_before - n_after)
    engine = TemplatedMatchedFilter(sft_cfg)
    return engine.analyze(
        real_sfts,
        tmpl_sfts,
        pulsar,
        detector=detector,
        gating_mode=gating_mode,
        skip_invalid_epochs=skip_invalid,
        n_segment_excluded=n_seg_excluded,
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
    skip_invalid_epochs: bool = False,
    provenance: DataProvenance = DataProvenance.UNKNOWN,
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
            skip_invalid_epochs,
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

    return EnsembleCalibrationSummary.from_results(
        detector, gating_mode, results, provenance=provenance
    )


def load_and_analyze_archive(
    config: PipelineConfig,
    pulsars: Sequence[PulsarInjection],
    detector: Detector,
    gating_mode: GatingMode,
    *,
    skip_invalid_epochs: bool = False,
    strict: bool = False,
    require_segments: bool = False,
) -> EnsembleCalibrationSummary:
    """
    Load daily `.npz` shards across `[start_date, end_date]` and run ensemble analysis.

    When `strict=True`, any corrupted shard or missing catalog pulsar raises `ValueError`
    rather than continuing with partial coverage. When `require_segments=True`, a missing
    detector segment directory raises `FileNotFoundError` rather than analyzing unfiltered data.
    """
    seg_dir = config.paths.segments_root / detector.value
    if seg_dir.is_dir():
        segments: SegmentIndex | None = SegmentIndex.from_directory(
            seg_dir,
            start_date=config.start_date,
            end_date=config.end_date,
            strict=strict,
        )
    else:
        if require_segments:
            raise FileNotFoundError(
                f"Required active-segments directory not found for {detector.value}: {seg_dir}"
            )
        segments = None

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
            if r_st == "corrupt" or t_st == "corrupt":
                msg = (
                    f"Corrupt shard detected for {detector.value} {gating_mode.value} "
                    f"pulsar {pulsar.pulsar_id} on {d.isoformat()} (real={r_st}, tmpl={t_st})"
                )
                if strict:
                    raise ValueError(msg)
                logger.warning("%s; skipping day.", msg)
                continue
            if r_st == "ok" and t_st == "ok" and r_day and t_day:
                r_all.update(r_day)
                t_all.update(t_day)
        if r_all and t_all:
            dataset[pulsar.pulsar_id] = (r_all, t_all)
        elif strict:
            raise ValueError(
                f"Missing valid real/template archive shards for pulsar {pulsar.pulsar_id} "
                f"({detector.value} {gating_mode.value}) in {config.start_date}..{config.end_date}."
            )

    return run_ensemble_analysis(
        dataset,
        pulsars,
        detector=detector,
        gating_mode=gating_mode,
        segments=segments,
        sft_config=config.sft,
        workers=config.workers,
        skip_invalid_epochs=skip_invalid_epochs,
        provenance=config.provenance,
    )
