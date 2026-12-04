"""O(N log M) coalesced interval index for science & hardware-injection active segments."""

from __future__ import annotations

import datetime
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class SegmentIndex:
    """
    Immutable, coalesced GPS interval index supporting O(N log M) vectorized
    containment queries for Short Fourier Transform (SFT) epochs.

    Replaces O(N * M) linear scans across thousands of daily segment rows with
    sorted interval merging (`O(M log M)`) + binary search (`numpy.searchsorted`).
    """

    starts: NDArray[np.float64]
    ends: NDArray[np.float64]
    strict_bounds: bool = False

    @classmethod
    def from_intervals(
        cls,
        intervals: ArrayLike | Iterable[tuple[float, float]],
        *,
        strict_bounds: bool = False,
    ) -> SegmentIndex:
        """Build a merged, non-overlapping SegmentIndex from raw `[start, end]` pairs."""
        raw = list(intervals) if not isinstance(intervals, np.ndarray) else intervals
        arr = np.asarray(raw, dtype=np.float64)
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

        # Discard degenerate or sentinel placeholder rows such as [0, 0] where end <= start
        valid = arr[:, 1] > arr[:, 0]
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
            # When strict_bounds=True (open containment s < t and t + Tsft < e), only coalesce
            # strictly overlapping segments; otherwise coalesce abutting segments as well.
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
    def from_directory(
        cls,
        segments_dir: str | Path,
        *,
        start_date: datetime.date | None = None,
        end_date: datetime.date | None = None,
        strict_bounds: bool = False,
    ) -> SegmentIndex:
        """Load two-column GPS segment text files (`[start_gps, end_gps]`) from a directory."""
        seg_path = Path(segments_dir)
        if not seg_path.is_dir():
            return cls.from_intervals([], strict_bounds=strict_bounds)

        chunks: list[NDArray[np.float64]] = []
        for txt_file in sorted(seg_path.glob("*.txt")):
            if txt_file.stat().st_size == 0:
                continue
            if start_date is not None or end_date is not None:
                maybe_date = _extract_date_prefix(txt_file.name)
                if maybe_date is not None:
                    if start_date is not None and maybe_date < start_date:
                        continue
                    if end_date is not None and maybe_date > end_date:
                        continue
            try:
                loaded = np.loadtxt(txt_file, dtype=np.float64, ndmin=2)
                if loaded.size >= 2:
                    chunks.append(loaded[:, :2])
            except ValueError:
                continue

        if not chunks:
            return cls.from_intervals([], strict_bounds=strict_bounds)
        return cls.from_intervals(np.vstack(chunks), strict_bounds=strict_bounds)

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
        t = np.asarray(gps_epochs, dtype=np.float64)
        scalar_input = t.ndim == 0
        t_1d = np.atleast_1d(t)

        if self.starts.size == 0 or t_1d.size == 0:
            out = np.zeros_like(t_1d, dtype=np.bool_)
            return out.squeeze() if scalar_input else out

        # Locate the rightmost segment whose start precedes (or equals) each query epoch
        side = "left" if self.strict_bounds else "right"
        idx = np.searchsorted(self.starts, t_1d, side=side) - 1
        valid_idx = idx >= 0
        safe_idx = np.clip(idx, 0, self.starts.size - 1)

        if self.strict_bounds:
            in_seg = (
                valid_idx
                & (t_1d > self.starts[safe_idx])
                & ((t_1d + tsft_sec) < self.ends[safe_idx])
            )
        else:
            in_seg = (
                valid_idx
                & (t_1d >= self.starts[safe_idx])
                & ((t_1d + tsft_sec) <= self.ends[safe_idx])
            )

        return in_seg.squeeze() if scalar_input else in_seg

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
