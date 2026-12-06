"""
Declarative TOML and programmatic configuration for the CW Templated Pipeline.

Decouples all filesystem paths, observing-run date bounds, detector selections, and
spectral hyperparameters from analysis code so zero environment-specific paths are hardcoded.
"""

from __future__ import annotations

import datetime
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cw_templated.models import Detector, GatingMode

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10 standard TOML 1.0.0 backport
    import tomli as tomllib


@dataclass(frozen=True, slots=True)
class SFTConfig:
    """Spectral windowing and matched-filter background estimation hyperparameters."""

    tsft_seconds: int = 1800
    narrowband_hz: float = 2.0
    power_capture_threshold: float = 0.99
    off_source_sidebands: int = 5
    sideband_ddof: int = 1
    freq_alignment_tol_bins: float = 1e-4

    def __post_init__(self) -> None:
        if self.tsft_seconds <= 0:
            raise ValueError(f"tsft_seconds must be > 0, got {self.tsft_seconds}")
        if not math.isfinite(self.narrowband_hz) or self.narrowband_hz <= 0.0:
            raise ValueError(f"narrowband_hz must be finite and > 0, got {self.narrowband_hz}")
        if not math.isfinite(self.power_capture_threshold) or not (
            0.5 <= self.power_capture_threshold <= 1.0
        ):
            raise ValueError(
                "power_capture_threshold must lie in [0.5, 1.0], "
                f"got {self.power_capture_threshold}"
            )
        if self.off_source_sidebands < 1:
            raise ValueError(f"off_source_sidebands must be >= 1, got {self.off_source_sidebands}")
        if self.sideband_ddof not in (0, 1):
            raise ValueError(
                f"sideband_ddof must be 0 (population std) or 1 (unbiased sample std), "
                f"got {self.sideband_ddof}"
            )
        if not math.isfinite(self.freq_alignment_tol_bins) or self.freq_alignment_tol_bins < 0.0:
            raise ValueError(
                f"freq_alignment_tol_bins must be finite and >= 0, "
                f"got {self.freq_alignment_tol_bins}"
            )

    def to_dict(self) -> dict[str, int | float]:
        """Serialize spectral configuration to a JSON-compatible dictionary."""
        return {
            "tsft_seconds": self.tsft_seconds,
            "narrowband_hz": self.narrowband_hz,
            "power_capture_threshold": self.power_capture_threshold,
            "off_source_sidebands": self.off_source_sidebands,
            "sideband_ddof": self.sideband_ddof,
            "freq_alignment_tol_bins": self.freq_alignment_tol_bins,
        }


@dataclass(frozen=True, slots=True)
class PathConfig:
    """Environment-agnostic filesystem layout for SFT archives, segments, and reports."""

    upstream_sft_root: Path
    segments_root: Path
    archive_root: Path
    output_root: Path
    earth_ephemeris: Path | None = None
    sun_ephemeris: Path | None = None

    @classmethod
    def from_workspace(cls, workspace_dir: Path) -> PathConfig:
        """Construct standard subdirectories beneath a single root workspace folder."""
        base = workspace_dir.resolve()
        return cls(
            upstream_sft_root=base / "upstream_sfts",
            segments_root=base / "segments",
            archive_root=base / "prepared_archive",
            output_root=base / "reports",
        )

    def to_dict(self) -> dict[str, str | None]:
        """Serialize path configuration to strings for provenance records."""
        return {
            "upstream_sft_root": str(self.upstream_sft_root),
            "segments_root": str(self.segments_root),
            "archive_root": str(self.archive_root),
            "output_root": str(self.output_root),
            "earth_ephemeris": str(self.earth_ephemeris) if self.earth_ephemeris else None,
            "sun_ephemeris": str(self.sun_ephemeris) if self.sun_ephemeris else None,
        }


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Top-level execution configuration for O4 continuous-wave verification."""

    run_name: str
    start_date: datetime.date
    end_date: datetime.date
    detectors: tuple[Detector, ...]
    gating_modes: tuple[GatingMode, ...]
    workers: int
    sft: SFTConfig
    paths: PathConfig

    def __post_init__(self) -> None:
        if not self.run_name.strip():
            raise ValueError("run_name must be a non-empty string.")
        if self.end_date < self.start_date:
            raise ValueError(
                f"end_date ({self.end_date}) cannot precede start_date ({self.start_date})"
            )
        if not self.detectors:
            raise ValueError("detectors must contain at least one detector.")
        if not self.gating_modes:
            raise ValueError("gating_modes must contain at least one gating mode.")
        if self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize full configuration to a JSON-compatible dictionary."""
        return {
            "run_name": self.run_name,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "detectors": [d.value for d in self.detectors],
            "gating_modes": [m.value for m in self.gating_modes],
            "workers": self.workers,
            "sft": self.sft.to_dict(),
            "paths": self.paths.to_dict(),
        }

    @classmethod
    def default(cls, workspace_dir: str | Path = "./workspace") -> PipelineConfig:
        """Return default O4 full-run parameters rooted under `workspace_dir`."""
        return cls(
            run_name="O4",
            start_date=datetime.date(2023, 5, 24),
            end_date=datetime.date(2025, 11, 18),
            detectors=(Detector.H1, Detector.L1),
            gating_modes=(GatingMode.UNGATED, GatingMode.GATED),
            workers=4,
            sft=SFTConfig(),
            paths=PathConfig.from_workspace(Path(workspace_dir)),
        )

    @classmethod
    def from_toml(cls, toml_path: str | Path) -> PipelineConfig:
        """Load and validate pipeline configuration from a declarative `.toml` file."""
        path = Path(toml_path)
        raw_text = path.read_text(encoding="utf-8")
        data: dict[str, Any] = tomllib.loads(raw_text)

        run_sec = data.get("run", {})
        sft_sec = data.get("sft", {})
        path_sec = data.get("paths", {})
        base_dir = path.parent.resolve()

        def _resolve(p_str: str | None) -> Path | None:
            if not p_str:
                return None
            p = Path(p_str)
            return p if p.is_absolute() else (base_dir / p).resolve()

        def _parse_date(raw_val: Any, default_iso: str) -> datetime.date:
            if raw_val is None:
                return datetime.date.fromisoformat(default_iso)
            if isinstance(raw_val, datetime.date) and not isinstance(raw_val, datetime.datetime):
                return raw_val
            return datetime.date.fromisoformat(str(raw_val))

        detectors = tuple(Detector(d) for d in run_sec.get("detectors", ["H1", "L1"]))
        modes = tuple(GatingMode(m) for m in run_sec.get("gating_modes", ["Ungated", "Gated"]))

        up_root = _resolve(path_sec.get("upstream_sft_root", "./upstream_sfts"))
        seg_root = _resolve(path_sec.get("segments_root", "./segments"))
        arc_root = _resolve(path_sec.get("archive_root", "./prepared_archive"))
        out_root = _resolve(path_sec.get("output_root", "./reports"))

        return cls(
            run_name=str(run_sec.get("name", "O4")),
            start_date=_parse_date(run_sec.get("start_date"), "2023-05-24"),
            end_date=_parse_date(run_sec.get("end_date"), "2025-11-18"),
            detectors=detectors,
            gating_modes=modes,
            workers=int(run_sec.get("workers", 4)),
            sft=SFTConfig(
                tsft_seconds=int(sft_sec.get("tsft_seconds", 1800)),
                narrowband_hz=float(sft_sec.get("narrowband_hz", 2.0)),
                power_capture_threshold=float(sft_sec.get("power_capture_threshold", 0.99)),
                off_source_sidebands=int(sft_sec.get("off_source_sidebands", 5)),
                sideband_ddof=int(sft_sec.get("sideband_ddof", 1)),
                freq_alignment_tol_bins=float(sft_sec.get("freq_alignment_tol_bins", 1e-4)),
            ),
            paths=PathConfig(
                upstream_sft_root=up_root or (base_dir / "upstream_sfts"),
                segments_root=seg_root or (base_dir / "segments"),
                archive_root=arc_root or (base_dir / "prepared_archive"),
                output_root=out_root or (base_dir / "reports"),
                earth_ephemeris=_resolve(path_sec.get("earth_ephemeris")),
                sun_ephemeris=_resolve(path_sec.get("sun_ephemeris")),
            ),
        )
