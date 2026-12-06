"""
Immutable domain models for the Continuous-Wave Templated Verification Pipeline.

Defines strongly typed value objects (`@dataclass(frozen=True, slots=True)`) representing
interferometer geometry, isolated/binary pulsar injection parameters, narrowband SFT
spectral slices, cumulative matched-filter time series, and ensemble calibration metrics.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

LOW_SNR_WARNING_THRESHOLD = 3.0


def wrap_phase_rad(angle_rad: float) -> float:
    """Wrap an angle in radians onto the principal interval `(-pi, pi]`."""
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi:
        return math.pi
    return wrapped


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


class Detector(str, Enum):
    """Supported gravitational-wave laser interferometers with public WGS84 geometry."""

    H1 = "H1"
    L1 = "L1"

    @property
    def observatory_code(self) -> str:
        """Three-letter observatory designation (LHO for Hanford, LLO for Livingston)."""
        return "LHO" if self is Detector.H1 else "LLO"

    @property
    def full_name(self) -> str:
        """Human-readable observatory title used in plot headers and reports."""
        return "LIGO Hanford (H1)" if self is Detector.H1 else "LIGO Livingston (L1)"

    @property
    def latitude_rad(self) -> float:
        """Geodetic latitude of the interferometer beam-splitter vertex [radians]."""
        return math.radians(46.45514666) if self is Detector.H1 else math.radians(30.56289433)

    @property
    def longitude_rad(self) -> float:
        """Geodetic longitude of the interferometer vertex [radians, East positive]."""
        return math.radians(-119.40765714) if self is Detector.H1 else math.radians(-90.77424039)

    @property
    def x_arm_azimuth_rad(self) -> float:
        """Orientation of the X-arm measured counter-clockwise from East [radians]."""
        return math.radians(125.9994) if self is Detector.H1 else math.radians(197.7165)


class GatingMode(str, Enum):
    """Strain time-series transient-glitch mitigation mode."""

    UNGATED = "Ungated"
    GATED = "Gated"


@dataclass(frozen=True, slots=True)
class OrbitalParameters:
    """
    Keplerian binary orbital parameters governing Rømer Doppler phase modulation.

    Follows standard LALSuite / pulsar-timing convention where `t_asc_gps` corresponds to
    `orbitTp` (epoch of periapsis passage, reducing to ascending node for `eccentricity = 0`
    and `argp_rad = 0`).
    """

    period_sec: float
    asini_sec: float
    t_asc_gps: float
    eccentricity: float = 0.0
    argp_rad: float = 0.0

    def __post_init__(self) -> None:
        _require_finite("period_sec", self.period_sec)
        _require_finite("asini_sec", self.asini_sec)
        _require_finite("t_asc_gps", self.t_asc_gps)
        _require_finite("eccentricity", self.eccentricity)
        _require_finite("argp_rad", self.argp_rad)
        if self.period_sec <= 0.0:
            raise ValueError(f"Orbital period must be positive, got {self.period_sec}")
        if self.asini_sec < 0.0:
            raise ValueError(f"Projected semi-major axis must be >= 0, got {self.asini_sec}")
        if not (0.0 <= self.eccentricity < 1.0):
            raise ValueError(f"Eccentricity must be in [0, 1), got {self.eccentricity}")

    def to_dict(self) -> dict[str, float]:
        """Serialize orbital parameters to a JSON-compatible dictionary."""
        return {
            "period_sec": self.period_sec,
            "asini_sec": self.asini_sec,
            "t_asc_gps": self.t_asc_gps,
            "eccentricity": self.eccentricity,
            "argp_rad": self.argp_rad,
        }


@dataclass(frozen=True, slots=True)
class PulsarInjection:
    """
    Coherent continuous-wave pulsar signal specification.

    Supports parameterization via either polarization amplitudes `(a_plus, a_cross)` or
    physical strain `(h0, cosi)`, automatically enforcing `|a_cross| <= a_plus`.
    """

    pulsar_id: int
    f0_hz: float
    f1dot_hz_per_s: float
    ref_time_gps: float
    alpha_rad: float
    delta_rad: float
    psi_rad: float
    phi0_rad: float
    a_plus: float
    a_cross: float
    orbital: OrbitalParameters | None = None

    def __post_init__(self) -> None:
        for field_name, val in (
            ("f0_hz", self.f0_hz),
            ("f1dot_hz_per_s", self.f1dot_hz_per_s),
            ("ref_time_gps", self.ref_time_gps),
            ("alpha_rad", self.alpha_rad),
            ("delta_rad", self.delta_rad),
            ("psi_rad", self.psi_rad),
            ("phi0_rad", self.phi0_rad),
            ("a_plus", self.a_plus),
            ("a_cross", self.a_cross),
        ):
            _require_finite(field_name, val)

        if self.f0_hz <= 0.0:
            raise ValueError(f"Spin-wave frequency f0_hz must be > 0, got {self.f0_hz}")
        if self.a_plus <= 0.0:
            raise ValueError(
                f"Plus polarization amplitude a_plus must be > 0, got {self.a_plus}"
            )
        # Allow 1e-12 relative tolerance for IEEE-754 rounding when cosi == +/-1.0
        if abs(self.a_cross) > self.a_plus * (1.0 + 1e-12):
            raise ValueError(
                f"|a_cross| ({abs(self.a_cross)}) cannot exceed a_plus ({self.a_plus})"
            )

    @classmethod
    def from_h0_cosi(
        cls,
        *,
        pulsar_id: int,
        f0_hz: float,
        f1dot_hz_per_s: float,
        ref_time_gps: float,
        alpha_rad: float,
        delta_rad: float,
        psi_rad: float,
        phi0_rad: float,
        h0: float,
        cosi: float,
        orbital: OrbitalParameters | None = None,
    ) -> PulsarInjection:
        """
        Construct from characteristic strain `h0` and inclination `cos(iota)` using:
        `A_+ = 0.5 * h0 * (1 + cos^2(iota))` and `A_x = h0 * cos(iota)`.
        """
        _require_finite("h0", h0)
        _require_finite("cosi", cosi)
        if h0 <= 0.0:
            raise ValueError(f"h0 must be strictly positive, got {h0}")
        if not (-1.0 <= cosi <= 1.0):
            raise ValueError(f"cosi must lie in [-1, 1], got {cosi}")
        a_plus = 0.5 * h0 * (1.0 + cosi * cosi)
        a_cross = h0 * cosi
        return cls(
            pulsar_id=pulsar_id,
            f0_hz=f0_hz,
            f1dot_hz_per_s=f1dot_hz_per_s,
            ref_time_gps=ref_time_gps,
            alpha_rad=alpha_rad,
            delta_rad=delta_rad,
            psi_rad=psi_rad,
            phi0_rad=phi0_rad,
            a_plus=a_plus,
            a_cross=a_cross,
            orbital=orbital,
        )

    @classmethod
    def from_parameter_mapping(
        cls, pulsar_id: int, params: Mapping[str, float]
    ) -> PulsarInjection:
        """Parse standard LALSuite-style injection parameter key-value mappings."""
        orbital: OrbitalParameters | None = None
        if "orbitasini" in params and float(params["orbitasini"]) > 0.0:
            period = float(params.get("orbitPeriod", 86400.0))
            orbital = OrbitalParameters(
                period_sec=period,
                asini_sec=float(params["orbitasini"]),
                t_asc_gps=float(params.get("orbitTp", params.get("refTime", 0.0))),
                eccentricity=float(params.get("orbitEcc", 0.0)),
                argp_rad=float(params.get("orbitArgp", 0.0)),
            )

        if "aPlus" in params and "aCross" in params:
            return cls(
                pulsar_id=pulsar_id,
                f0_hz=float(params["Freq"]),
                f1dot_hz_per_s=float(params.get("f1dot", 0.0)),
                ref_time_gps=float(params["refTime"]),
                alpha_rad=float(params["Alpha"]),
                delta_rad=float(params["Delta"]),
                psi_rad=float(params["psi"]),
                phi0_rad=float(params["phi0"]),
                a_plus=float(params["aPlus"]),
                a_cross=float(params["aCross"]),
                orbital=orbital,
            )
        if "h0" in params and "cosi" in params:
            return cls.from_h0_cosi(
                pulsar_id=pulsar_id,
                f0_hz=float(params["Freq"]),
                f1dot_hz_per_s=float(params.get("f1dot", 0.0)),
                ref_time_gps=float(params["refTime"]),
                alpha_rad=float(params["Alpha"]),
                delta_rad=float(params["Delta"]),
                psi_rad=float(params["psi"]),
                phi0_rad=float(params["phi0"]),
                h0=float(params["h0"]),
                cosi=float(params["cosi"]),
                orbital=orbital,
            )
        raise KeyError("Parameter mapping must define either (aPlus, aCross) or (h0, cosi).")

    def to_dict(self) -> dict[str, Any]:
        """Serialize pulsar injection specification to a JSON-compatible dictionary."""
        return {
            "pulsar_id": self.pulsar_id,
            "f0_hz": self.f0_hz,
            "f1dot_hz_per_s": self.f1dot_hz_per_s,
            "ref_time_gps": self.ref_time_gps,
            "alpha_rad": self.alpha_rad,
            "delta_rad": self.delta_rad,
            "psi_rad": self.psi_rad,
            "phi0_rad": self.phi0_rad,
            "a_plus": self.a_plus,
            "a_cross": self.a_cross,
            "h0": self.h0,
            "cosi": self.cosi,
            "orbital": self.orbital.to_dict() if self.orbital is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PulsarInjection:
        """Deserialize a `PulsarInjection` from a JSON-compatible dictionary."""
        orb_raw = data.get("orbital")
        orbital = (
            OrbitalParameters(
                period_sec=float(orb_raw["period_sec"]),
                asini_sec=float(orb_raw["asini_sec"]),
                t_asc_gps=float(orb_raw["t_asc_gps"]),
                eccentricity=float(orb_raw.get("eccentricity", 0.0)),
                argp_rad=float(orb_raw.get("argp_rad", 0.0)),
            )
            if isinstance(orb_raw, Mapping)
            else None
        )
        if "a_plus" in data and "a_cross" in data:
            return cls(
                pulsar_id=int(data["pulsar_id"]),
                f0_hz=float(data["f0_hz"]),
                f1dot_hz_per_s=float(data.get("f1dot_hz_per_s", 0.0)),
                ref_time_gps=float(data["ref_time_gps"]),
                alpha_rad=float(data["alpha_rad"]),
                delta_rad=float(data["delta_rad"]),
                psi_rad=float(data["psi_rad"]),
                phi0_rad=float(data["phi0_rad"]),
                a_plus=float(data["a_plus"]),
                a_cross=float(data["a_cross"]),
                orbital=orbital,
            )
        return cls.from_h0_cosi(
            pulsar_id=int(data["pulsar_id"]),
            f0_hz=float(data["f0_hz"]),
            f1dot_hz_per_s=float(data.get("f1dot_hz_per_s", 0.0)),
            ref_time_gps=float(data["ref_time_gps"]),
            alpha_rad=float(data["alpha_rad"]),
            delta_rad=float(data["delta_rad"]),
            psi_rad=float(data["psi_rad"]),
            phi0_rad=float(data["phi0_rad"]),
            h0=float(data["h0"]),
            cosi=float(data["cosi"]),
            orbital=orbital,
        )

    @property
    def h0(self) -> float:
        """
        Invert `(A_+, A_x)` to recover characteristic strain amplitude:
        `h0 = A_+ + sqrt(A_+^2 - A_x^2)`.
        """
        discriminant = max(0.0, self.a_plus * self.a_plus - self.a_cross * self.a_cross)
        return self.a_plus + math.sqrt(discriminant)

    @property
    def cosi(self) -> float:
        """Cosine of spin-axis inclination angle `cos(iota) = A_x / h0`."""
        return self.a_cross / self.h0 if self.h0 > 0.0 else 0.0

    @property
    def is_binary(self) -> bool:
        """Return True if the pulsar resides in a binary system requiring orbital templates."""
        return self.orbital is not None

    def instantaneous_frequency(self, gps_time: float) -> float:
        """Intrinsic barycentric GW frequency `f(t) = f0 + f1dot * (t - t_ref)` [Hz]."""
        return self.f0_hz + self.f1dot_hz_per_s * (gps_time - self.ref_time_gps)


def save_pulsar_catalog_json(pulsars: Sequence[PulsarInjection], path: str | Path) -> Path:
    """Write a pulsar injection catalog to a portable JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pulsars": [p.to_dict() for p in sorted(pulsars, key=lambda x: x.pulsar_id)]}
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def load_pulsar_catalog(path: str | Path) -> list[PulsarInjection]:
    """
    Load a pulsar catalog from either a JSON file (`{"pulsars": [...]}` or `[...]`)
    or a directory of LALSuite-style key=value `.cfg` files.
    """
    src = Path(path)
    if src.is_dir():
        pulsars: list[PulsarInjection] = []
        ws = re.compile(r"\s+")
        for cfg_file in sorted(src.glob("*.cfg")):
            digits = re.findall(r"\d+", cfg_file.stem)
            if not digits:
                raise ValueError(f"Cannot extract numeric pulsar_id from filename: {cfg_file.name}")
            pid = int(digits[0])
            params: dict[str, float] = {}
            for raw_line in cfg_file.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.split("#", 1)[0].strip()
                if not stripped or stripped.startswith("["):
                    continue
                compact = ws.sub("", stripped)
                if "=" not in compact:
                    continue
                key, val = compact.split("=", 1)
                params[key] = float(val)
            pulsars.append(PulsarInjection.from_parameter_mapping(pid, params))
        return sorted(pulsars, key=lambda p: p.pulsar_id)

    raw = json.loads(src.read_text(encoding="utf-8"))
    entries = raw["pulsars"] if isinstance(raw, Mapping) and "pulsars" in raw else raw
    if not isinstance(entries, list):
        raise ValueError(f"Expected JSON list or {{'pulsars': [...]}} in {src}")
    return sorted((PulsarInjection.from_dict(item) for item in entries), key=lambda p: p.pulsar_id)


@dataclass(frozen=True, slots=True)
class SFTBandSlice:
    """Narrowband Short Fourier Transform (SFT) slice centered on a pulsar's signal track."""

    gps_epoch: int
    tsft_sec: float
    bin_indices: NDArray[np.int64]
    frequencies_hz: NDArray[np.float64]
    fourier_data: NDArray[np.complex128]

    def __post_init__(self) -> None:
        if not math.isfinite(self.tsft_sec) or self.tsft_sec <= 0.0:
            raise ValueError(f"tsft_sec must be finite and > 0, got {self.tsft_sec}")
        if (
            self.bin_indices.ndim != 1
            or self.frequencies_hz.ndim != 1
            or self.fourier_data.ndim != 1
        ):
            raise ValueError("SFTBandSlice arrays must all be 1D.")
        if not (
            self.bin_indices.size == self.frequencies_hz.size == self.fourier_data.size
        ):
            raise ValueError(
                "SFTBandSlice array lengths must match: "
                f"bins={self.bin_indices.size}, freqs={self.frequencies_hz.size}, "
                f"data={self.fourier_data.size}"
            )
        if self.fourier_data.size == 0:
            raise ValueError("SFTBandSlice must contain at least one frequency bin.")

    @property
    def delta_f_hz(self) -> float:
        """DFT frequency resolution `df = 1 / T_SFT` [Hz]."""
        return 1.0 / self.tsft_sec

    @property
    def n_bins(self) -> int:
        """Number of narrowband frequency bins stored in this SFT slice."""
        return int(self.fourier_data.shape[0])

    def to_four_column_array(self) -> NDArray[np.float64]:
        """Serialize into canonical `(N, 4)` real matrix `[bin_idx, freq_hz, Re(X), Im(X)]`."""
        arr = np.empty((self.n_bins, 4), dtype=np.float64)
        arr[:, 0] = self.bin_indices
        arr[:, 1] = self.frequencies_hz
        arr[:, 2] = np.real(self.fourier_data)
        arr[:, 3] = np.imag(self.fourier_data)
        return arr

    @classmethod
    def from_four_column_array(
        cls, gps_epoch: int, arr: NDArray[np.float64], tsft_sec: float = 1800.0
    ) -> SFTBandSlice:
        """Deserialize from a `(N, 4)` matrix `[bin_idx, freq_hz, Re(X), Im(X)]`."""
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"Expected (N, 4) SFT array, got shape {arr.shape}")
        return cls(
            gps_epoch=int(gps_epoch),
            tsft_sec=float(tsft_sec),
            bin_indices=np.rint(arr[:, 0]).astype(np.int64),
            frequencies_hz=arr[:, 1].astype(np.float64, copy=True),
            fourier_data=(arr[:, 2] + 1j * arr[:, 3]).astype(np.complex128),
        )


@dataclass(frozen=True, slots=True)
class PulsarRecoverySeries:
    """Cumulative coherent matched-filter recovery time series for a single pulsar."""

    pulsar: PulsarInjection
    detector: Detector
    gating_mode: GatingMode
    gps_epochs: NDArray[np.int64]
    h0_cos_epoch: NDArray[np.float64]
    sigma_h0_cos_epoch: NDArray[np.float64]
    h0_sin_epoch: NDArray[np.float64]
    sigma_h0_sin_epoch: NDArray[np.float64]
    h0_cos_cum: NDArray[np.float64]
    sigma_h0_cos_cum: NDArray[np.float64]
    h0_sin_cum: NDArray[np.float64]
    sigma_h0_sin_cum: NDArray[np.float64]
    h0_epoch: NDArray[np.float64]
    sigma_h0_epoch: NDArray[np.float64]
    h0_cum: NDArray[np.float64]
    sigma_h0_cum: NDArray[np.float64]
    phase_rad_cum: NDArray[np.float64]
    sigma_phase_rad_cum: NDArray[np.float64]
    snr_cum: NDArray[np.float64]
    expected_snr_cum: NDArray[np.float64]
    support_widths: NDArray[np.int64] | None = None
    valid_sideband_counts: NDArray[np.int64] | None = None
    captured_power_fractions: NDArray[np.float64] | None = None
    skipped_epochs: tuple[int, ...] = ()

    @property
    def n_sfts(self) -> int:
        """Total number of valid science SFT epochs coherently integrated."""
        return int(self.gps_epochs.size)

    @property
    def final_h0(self) -> float:
        """Full-run inverse-variance weighted strain amplitude estimate."""
        return float(self.h0_cum[-1])

    @property
    def final_sigma_h0(self) -> float:
        """1-sigma statistical uncertainty on `final_h0`."""
        return float(self.sigma_h0_cum[-1])

    @property
    def final_phase_rad(self) -> float:
        """Full-run recovered phase residual `atan2(h0_sin, h0_cos)` [radians]."""
        return float(self.phase_rad_cum[-1])

    @property
    def final_sigma_phase_rad(self) -> float:
        """1-sigma uncertainty on `final_phase_rad` [radians]."""
        return float(self.sigma_phase_rad_cum[-1])

    @property
    def final_snr(self) -> float:
        """Full-run empirical matched-filter signal-to-noise ratio `h0_best / sigma_h0`."""
        return float(self.snr_cum[-1])

    @property
    def final_expected_snr(self) -> float:
        """Expected SNR for the nominal injected amplitude `h0_inj / sigma_h0`."""
        return float(self.expected_snr_cum[-1])

    @property
    def low_snr_regime(self) -> bool:
        """
        True when SNR < 3.0, indicating Ricean positive bias on `h0 = hypot(cos, sin)`
        and potential breakdown of first-order linearized phase uncertainty propagation.
        """
        return (
            self.final_expected_snr < LOW_SNR_WARNING_THRESHOLD
            or self.final_snr < LOW_SNR_WARNING_THRESHOLD
        )

    @property
    def fractional_h0_diff(self) -> float:
        """Dimensionless relative strain calibration residual `(h0_rec - h0_inj) / h0_inj`."""
        return (self.final_h0 - self.pulsar.h0) / self.pulsar.h0

    @property
    def sigma_fractional_h0_diff(self) -> float:
        """1-sigma statistical uncertainty on `fractional_h0_diff`."""
        return self.final_sigma_h0 / self.pulsar.h0

    @property
    def time_offset_us(self) -> float:
        """Equivalent interferometer timing offset `dt = dphi / (2 * pi * f0)` [microseconds]."""
        return (self.final_phase_rad / (2.0 * math.pi * self.pulsar.f0_hz)) * 1e6

    @property
    def sigma_time_offset_us(self) -> float:
        """1-sigma uncertainty on `time_offset_us` [microseconds]."""
        return (self.final_sigma_phase_rad / (2.0 * math.pi * self.pulsar.f0_hz)) * 1e6

    @property
    def time_offset_series_us(self) -> NDArray[np.float64]:
        """Cumulative equivalent timing offset time series [microseconds]."""
        return (self.phase_rad_cum / (2.0 * math.pi * self.pulsar.f0_hz)) * 1e6

    @property
    def sigma_time_offset_series_us(self) -> NDArray[np.float64]:
        """Cumulative 1-sigma timing uncertainty time series [microseconds]."""
        return (self.sigma_phase_rad_cum / (2.0 * math.pi * self.pulsar.f0_hz)) * 1e6


@dataclass(frozen=True, slots=True)
class EnsembleCalibrationSummary:
    """Inverse-variance weighted calibration metrics aggregated across a pulsar catalog."""

    detector: Detector
    gating_mode: GatingMode
    results: tuple[PulsarRecoverySeries, ...]
    weighted_fractional_diff: float
    sigma_weighted_fractional_diff: float
    weighted_time_offset_us: float
    sigma_weighted_time_offset_us: float
    reduced_chi2_amplitude: float
    reduced_chi2_phase: float
    reduced_chi2_amplitude_about_mean: float = 0.0
    reduced_chi2_timing_about_mean: float = 0.0

    @classmethod
    def from_results(
        cls,
        detector: Detector,
        gating_mode: GatingMode,
        results: Sequence[PulsarRecoverySeries],
    ) -> EnsembleCalibrationSummary:
        """Combine per-pulsar estimates via minimum-variance inverse-variance weighting."""
        if not results:
            raise ValueError("Cannot compute EnsembleCalibrationSummary from empty results.")
        ordered = tuple(sorted(results, key=lambda r: r.pulsar.pulsar_id))

        # Ensemble amplitude calibration bias: sum(fd_i / sig_i^2) / sum(1 / sig_i^2)
        fd = np.array([r.fractional_h0_diff for r in ordered], dtype=np.float64)
        fd_sig = np.array([r.sigma_fractional_h0_diff for r in ordered], dtype=np.float64)
        if not (np.all(np.isfinite(fd)) and np.all(np.isfinite(fd_sig)) and np.all(fd_sig > 0.0)):
            raise ValueError("Non-finite or non-positive fractional amplitude uncertainties.")
        fd_weights = 1.0 / np.square(fd_sig)
        w_fd = float(np.sum(fd * fd_weights) / np.sum(fd_weights))
        sig_w_fd = float(np.sqrt(1.0 / np.sum(fd_weights)))

        # Ensemble timing calibration bias [microseconds]
        to = np.array([r.time_offset_us for r in ordered], dtype=np.float64)
        to_sig = np.array([r.sigma_time_offset_us for r in ordered], dtype=np.float64)
        if not (np.all(np.isfinite(to)) and np.all(np.isfinite(to_sig)) and np.all(to_sig > 0.0)):
            raise ValueError("Non-finite or non-positive timing uncertainties.")
        to_weights = 1.0 / np.square(to_sig)
        w_to = float(np.sum(to * to_weights) / np.sum(to_weights))
        sig_w_to = float(np.sqrt(1.0 / np.sum(to_weights)))

        # Reduced chi-squared against zero-bias null hypothesis (dof = N)
        n_pulsars = len(ordered)
        chi2_amp = float(np.sum(np.square(fd / fd_sig)) / n_pulsars)
        phases = np.array([r.final_phase_rad for r in ordered], dtype=np.float64)
        phase_sigs = np.array([r.final_sigma_phase_rad for r in ordered], dtype=np.float64)
        chi2_phase = float(np.sum(np.square(phases / phase_sigs)) / n_pulsars)

        # Internal consistency reduced chi-squared about fitted weighted means (dof = N - 1)
        if n_pulsars > 1:
            chi2_amp_mean = float(np.sum(np.square((fd - w_fd) / fd_sig)) / (n_pulsars - 1))
            chi2_to_mean = float(np.sum(np.square((to - w_to) / to_sig)) / (n_pulsars - 1))
        else:
            chi2_amp_mean = 0.0
            chi2_to_mean = 0.0

        return cls(
            detector=detector,
            gating_mode=gating_mode,
            results=ordered,
            weighted_fractional_diff=w_fd,
            sigma_weighted_fractional_diff=sig_w_fd,
            weighted_time_offset_us=w_to,
            sigma_weighted_time_offset_us=sig_w_to,
            reduced_chi2_amplitude=chi2_amp,
            reduced_chi2_phase=chi2_phase,
            reduced_chi2_amplitude_about_mean=chi2_amp_mean,
            reduced_chi2_timing_about_mean=chi2_to_mean,
        )
