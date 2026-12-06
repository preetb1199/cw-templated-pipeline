"""O(N log M) coalesced interval index for science & hardware-injection active segments."""

from __future__ import annotations

import datetime
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

logger = logging.getLogger(__name__)

T = TypeVar("T")

IntervalInput = (
    NDArray[np.floating[Any]]
    | NDArray[np.integer[Any]]
    | Sequence[Sequence[float]]
    | Iterable[tuple[float, float]]
)


@dataclass(frozen=True, slots=True)
class SegmentIndex:
    """
    Immutable, coalesced GPS interval index supporting O(N log M) vectorized
    containment queries for Short Fourier Transform (SFT) epochs.

    Replaces O(N * M) linear scans across thousands of daily segment rows with
    sorted interval merging (`O(M log M)`) + binary search (`numpy.searchsorted`).
    Direct construction validates sorted, disjoint, finite intervals with `starts < ends`.
    """

    starts: NDArray[np.float64]
    ends: NDArray[np.float64]
    strict_bounds: bool = False

    def __post_init__(self) -> None:
        s = np.array(self.starts, dtype=np.float64, copy=True)
        e = np.array(self.ends, dtype=np.float64, copy=True)
        if s.ndim != 1 or e.ndim != 1 or s.size != e.size:
            raise ValueError(
                f"SegmentIndex starts {s.shape} and ends {e.shape} must be equal-length 1D arrays."
            )
        if s.size > 0:
            if not (np.all(np.isfinite(s)) and np.all(np.isfinite(e))):
                raise ValueError("SegmentIndex intervals must be strictly finite.")
            if np.any(e <= s):
                raise ValueError("Every SegmentIndex interval must satisfy end > start.")
            if s.size > 1:
                if self.strict_bounds:
                    if np.any(s[1:] < e[:-1]):
                        raise ValueError(
                            "Directly constructed SegmentIndex intervals must be sorted and "
                            "non-overlapping (use SegmentIndex.from_intervals to coalesce)."
                        )
                else:
                    if np.any(s[1:] <= e[:-1]):
                        raise ValueError(
                            "Directly constructed SegmentIndex intervals must be sorted and "
                            "strictly disjoint (use SegmentIndex.from_intervals to coalesce)."
                        )
        s.setflags(write=False)
        e.setflags(write=False)
        object.__setattr__(self, "starts", s)
        object.__setattr__(self, "ends", e)

    @classmethod
    def from_intervals(
        cls,
        intervals: IntervalInput,
        *,
        strict_bounds: bool = False,
    ) -> SegmentIndex:
        """Build a merged, non-overlapping SegmentIndex from raw `[start, end]` pairs."""
        if isinstance(intervals, np.ndarray):
            arr = np.asarray(intervals, dtype=np.float64)
        else:
            arr = np.asarray(list(intervals), dtype=np.float64)

        if arr.size == 0:
            return cls(
                starts=np.empty(0, dtype=np.float64),
                ends=np.empty(0, dtype=np.float64),
                strict_bounds=strict_bounds,
            )
        if arr.ndim == 1:
            if arr.size != 2:
                raise ValueError(f"Expected 2 columns for intervals, got 1D size {arr.size}")
            arr = arr.reshape(1, 2)
        elif arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Expected (M, 2) interval array, got shape {arr.shape}")

        # Discard non-finite rows and degenerate/sentinel rows such as [0, 0] where end <= start
        finite_rows = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
        valid = finite_rows & (arr[:, 1] > arr[:, 0])
        arr = arr[valid, :2]
        if arr.shape[0] == 0:
            return cls(
                starts=np.empty(0, dtype=np.float64),
                ends=np.empty(0, dtype=np.float64),
                strict_bounds=strict_bounds,
            )

        # Stable mergesort by start GPS timestamp followed by single-pass interval coalescing
        order = np.argsort(arr[:, 0], kind="mergesort")
        sorted_arr = arr[order]

        merged_starts: list[float] = [float(sorted_arr[0, 0])]
        merged_ends: list[float] = [float(sorted_arr[0, 1])]

        for s, e in sorted_arr[1:]:
            s_f = float(s)
            e_f = float(e)
            can_merge = (s_f < merged_ends[-1]) if strict_bounds else (s_f <= merged_ends[-1])
            if can_merge:
                if e_f > merged_ends[-1]:
                    merged_ends[-1] = e_f
            else:
                merged_starts.append(s_f)
                merged_ends.append(e_f)

        return cls(
            starts=np.asarray(merged_starts, dtype=np.float64),
            ends=np.asarray(merged_ends, dtype=np.float64),
            strict_bounds=strict_bounds,
        )

    @classmethod
    def from_file(
        cls,
        segment_file: str | Path,
        *,
        strict_bounds: bool = False,
        missing_ok: bool = True,
        strict: bool = False,
    ) -> SegmentIndex:
        """Load a single two-column GPS segment text file (`start_gps end_gps`)."""
        path = Path(segment_file)
        if not path.is_file():
            if not missing_ok or strict:
                raise FileNotFoundError(f"Segment file not found: {path}")
            logger.warning("Segment file missing (returning empty index): %s", path)
            return cls.from_intervals([], strict_bounds=strict_bounds)
        if path.stat().st_size == 0:
            return cls.from_intervals([], strict_bounds=strict_bounds)
        try:
            loaded = np.loadtxt(path, dtype=np.float64, ndmin=2)
        except ValueError as exc:
            if strict:
                raise ValueError(f"Malformed segment file {path}: {exc}") from exc
            logger.warning("Skipping malformed segment file %s: %s", path, exc)
            return cls.from_intervals([], strict_bounds=strict_bounds)
        if loaded.size == 0:
            return cls.from_intervals([], strict_bounds=strict_bounds)
        if loaded.shape[1] < 2:
            msg = f"Segment file {path} has {loaded.shape[1]} column(s); expected >= 2."
            if strict:
                raise ValueError(msg)
            logger.warning("%s", msg)
            return cls.from_intervals([], strict_bounds=strict_bounds)
        return cls.from_intervals(loaded[:, :2], strict_bounds=strict_bounds)

    @classmethod
    def from_directory(
        cls,
        segments_dir: str | Path,
        *,
        start_date: datetime.date | None = None,
        end_date: datetime.date | None = None,
        strict_bounds: bool = False,
        missing_ok: bool = True,
        strict: bool = False,
    ) -> SegmentIndex:
        """Load two-column GPS segment text files (`[start_gps, end_gps]`) from a directory."""
        seg_path = Path(segments_dir)
        if not seg_path.is_dir():
            if not missing_ok or strict:
                raise FileNotFoundError(f"Segments directory not found: {seg_path}")
            logger.warning("Segments directory missing (returning empty index): %s", seg_path)
            return cls.from_intervals([], strict_bounds=strict_bounds)

        chunks: list[NDArray[np.float64]] = []
        for txt_file in sorted(seg_path.glob("*.txt")):
            if txt_file.stat().st_size == 0:
                continue
            if start_date is not None or end_date is not None:
                maybe_date = _extract_date_prefix(txt_file.name)
                if maybe_date is not None:
                    # Include +/- 1 day margin so segments spanning UTC midnight are retained
                    margin = datetime.timedelta(days=1)
                    if start_date is not None and maybe_date < (start_date - margin):
                        continue
                    if end_date is not None and maybe_date > (end_date + margin):
                        continue
            try:
                loaded = np.loadtxt(txt_file, dtype=np.float64, ndmin=2)
                if loaded.size == 0:
                    continue
                if loaded.shape[1] < 2:
                    msg = (
                        f"Malformed segment file {txt_file}: expected >= 2 columns, "
                        f"got {loaded.shape[1]}"
                    )
                    if strict:
                        raise ValueError(msg)
                    logger.warning("%s", msg)
                    continue
                chunks.append(loaded[:, :2])
            except ValueError as exc:
                if strict:
                    raise ValueError(f"Malformed segment file {txt_file}: {exc}") from exc
                logger.warning("Skipping malformed segment file %s: %s", txt_file, exc)
                continue

        if not chunks:
            return cls.from_intervals([], strict_bounds=strict_bounds)
        return cls.from_intervals(np.vstack(chunks), strict_bounds=strict_bounds)

    def to_intervals(self) -> NDArray[np.float64]:
        """Return coalesced intervals as an `(M, 2)` float64 array."""
        if self.starts.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        return np.column_stack((self.starts, self.ends))

    @property
    def n_segments(self) -> int:
        """Count of disjoint coalesced active intervals."""
        return int(self.starts.size)

    @property
    def total_livetime_sec(self) -> float:
        """Total coalesced active injection duration [seconds]."""
        if self.starts.size == 0:
            return 0.0
        return float(np.sum(self.ends - self.starts))

    def contains(self, gps_epochs: ArrayLike, tsft_sec: float = 1800.0) -> NDArray[np.bool_]:
        """
        Vectorized binary-search query returning True for each GPS epoch whose full
        SFT integration window `[t, t + tsft_sec]` lies inside an active segment.
        """
        if not math.isfinite(tsft_sec) or tsft_sec <= 0.0:
            raise ValueError(f"tsft_sec must be finite and > 0, got {tsft_sec}")

        t = np.asarray(gps_epochs, dtype=np.float64)
        scalar_input = t.ndim == 0
        t_1d = np.atleast_1d(t)

        if self.starts.size == 0 or t_1d.size == 0:
            empty_out: NDArray[np.bool_] = np.zeros(t_1d.shape, dtype=np.bool_)
            return np.asarray(empty_out.squeeze(), dtype=np.bool_) if scalar_input else empty_out

        # Locate the rightmost segment whose start precedes (or equals) each query epoch
        side: Literal["left", "right"] = "left" if self.strict_bounds else "right"
        idx = np.searchsorted(self.starts, t_1d, side=side) - 1
        valid_idx = np.isfinite(t_1d) & (idx >= 0)
        safe_idx = np.clip(idx, 0, self.starts.size - 1)

        if self.strict_bounds:
            in_seg: NDArray[np.bool_] = np.asarray(
                valid_idx
                & (t_1d > self.starts[safe_idx])
                & ((t_1d + tsft_sec) < self.ends[safe_idx]),
                dtype=np.bool_,
            )
        else:
            in_seg = np.asarray(
                valid_idx
                & (t_1d >= self.starts[safe_idx])
                & ((t_1d + tsft_sec) <= self.ends[safe_idx]),
                dtype=np.bool_,
            )

        return np.asarray(in_seg.squeeze(), dtype=np.bool_) if scalar_input else in_seg

    def filter_epoch_dict(
        self, data_by_gps: Mapping[int, T], tsft_sec: float = 1800.0
    ) -> dict[int, T]:
        """Return a filtered dictionary retaining only SFTs fully inside active segments."""
        if not data_by_gps:
            return {}
        keys = np.fromiter(data_by_gps.keys(), dtype=np.int64, count=len(data_by_gps))
        mask = self.contains(keys, tsft_sec=tsft_sec)
        return {int(k): data_by_gps[int(k)] for k, keep in zip(keys, mask, strict=True) if keep}


def _extract_date_prefix(filename: str) -> datetime.date | None:
    """Parse leading `YYYY_MM_DD` or `YYYY-MM-DD` date prefix if present in a filename."""
    if len(filename) < 10:
        return None
    prefix = filename[:10].replace("_", "-")
    try:
        return datetime.date.fromisoformat(prefix)
    except ValueError:
        return None
