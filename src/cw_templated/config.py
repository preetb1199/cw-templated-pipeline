"""Declarative TOML and programmatic configuration for the CW Templated Pipeline."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from cw_templated.models import Detector, GatingMode


@dataclass(frozen=True, slots=True)
class SFTConfig:
    """Spectral and matched-filter hyperparameters."""

    tsft_seconds: int = 1800
    narrowband_hz: float = 2.0
    power_capture_threshold: float = 0.99
    off_source_sidebands: int = 5

    def __post_init__(self) -> None:
        if self.tsft_seconds <= 0:
            raise ValueError("tsft_seconds must be > 0")
        if self.narrowband_hz <= 0.0:
            raise ValueError("narrowband_hz must be > 0")
        if not (0.5 <= self.power_capture_threshold <= 1.0):
            raise ValueError("power_capture_threshold must lie in [0.5, 1.0]")
        if self.off_source_sidebands < 1:
            raise ValueError("off_source_sidebands must be >= 1")


@dataclass(frozen=True, slots=True)
class PathConfig:
    """Environment-agnostic filesystem layout for archives, segments, and reports."""

    upstream_sft_root: Path
    segments_root: Path
    archive_root: Path
    output_root: Path
    earth_ephemeris: Path | None = None
    sun_ephemeris: Path | None = None

    @classmethod
    def from_workspace(cls, workspace_dir: Path) -> PathConfig:
        base = workspace_dir.resolve()
        return cls(
            upstream_sft_root=base / "upstream_sfts",
            segments_root=base / "segments",
            archive_root=base / "prepared_archive",
            output_root=base / "reports",
        )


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
        if self.end_date < self.start_date:
            raise ValueError(
                f"end_date ({self.end_date}) cannot precede start_date ({self.start_date})"
            )
        if self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers}")

    @classmethod
    def default(cls, workspace_dir: str | Path = "./workspace") -> PipelineConfig:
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
        """Load pipeline configuration from a TOML file."""
        path = Path(toml_path)
        raw_bytes = path.read_bytes()
        if tomllib is not None:
            data: dict[str, Any] = tomllib.loads(raw_bytes.decode("utf-8"))
        else:  # pragma: no cover - lightweight fallback for Python 3.10 without tomli
            data = _minimal_toml_parse(raw_bytes.decode("utf-8"))

        run_sec = data.get("run", {})
        sft_sec = data.get("sft", {})
        path_sec = data.get("paths", {})
        base_dir = path.parent.resolve()

        def _resolve(p_str: str | None) -> Path | None:
            if not p_str:
                return None
            p = Path(p_str)
            return p if p.is_absolute() else (base_dir / p).resolve()

        detectors = tuple(Detector(d) for d in run_sec.get("detectors", ["H1", "L1"]))
        modes = tuple(GatingMode(m) for m in run_sec.get("gating_modes", ["Ungated", "Gated"]))

        return cls(
            run_name=str(run_sec.get("name", "O4")),
            start_date=datetime.date.fromisoformat(run_sec.get("start_date", "2023-05-24")),
            end_date=datetime.date.fromisoformat(run_sec.get("end_date", "2025-11-18")),
            detectors=detectors,
            gating_modes=modes,
            workers=int(run_sec.get("workers", 4)),
            sft=SFTConfig(
                tsft_seconds=int(sft_sec.get("tsft_seconds", 1800)),
                narrowband_hz=float(sft_sec.get("narrowband_hz", 2.0)),
                power_capture_threshold=float(sft_sec.get("power_capture_threshold", 0.99)),
                off_source_sidebands=int(sft_sec.get("off_source_sidebands", 5)),
            ),
            paths=PathConfig(
                upstream_sft_root=_resolve(path_sec.get("upstream_sft_root", "./upstream_sfts"))
                or (base_dir / "upstream_sfts"),
                segments_root=_resolve(path_sec.get("segments_root", "./segments"))
                or (base_dir / "segments"),
                archive_root=_resolve(path_sec.get("archive_root", "./prepared_archive"))
                or (base_dir / "prepared_archive"),
                output_root=_resolve(path_sec.get("output_root", "./reports"))
                or (base_dir / "reports"),
                earth_ephemeris=_resolve(path_sec.get("earth_ephemeris")),
                sun_ephemeris=_resolve(path_sec.get("sun_ephemeris")),
            ),
        )


def _minimal_toml_parse(text: str) -> dict[str, Any]:
    """Minimal dependency-free parser for flat [section] TOML files on Python 3.10."""
    import ast

    result: dict[str, Any] = {}
    current: dict[str, Any] = result
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec_name = line[1:-1].strip()
            current = result.setdefault(sec_name, {})
        elif "=" in line:
            key, val = line.split("=", 1)
            current[key.strip()] = ast.literal_eval(val.strip())
    return result
