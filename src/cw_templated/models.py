"""
Immutable domain models for the Continuous-Wave Templated Verification Pipeline.

Defines strongly typed value objects (`@dataclass(frozen=True, slots=True)`) representing
interferometer geometry, explicit data provenance, isolated/binary pulsar injection
parameters, read-only narrowband SFT spectral slices, cumulative matched-filter time
series with epoch accounting, and ensemble calibration metrics.
"""

from __future__ import annotations

import hashlib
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
    if not math.isfinite(angle_rad):
        return math.nan
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi:
        return math.pi
    return wrapped


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


def _freeze_array(arr: NDArray[Any]) -> NDArray[Any]:
    """Return a read-only NumPy array (copying if writable to enforce immutability)."""
    out = np.array(arr, copy=True) if arr.flags.writeable else arr
    out.setflags(write=False)
    return out


class DataProvenance(str, Enum):
    """Explicit scientific data provenance classification carried across outputs."""

    SYNTHETIC = "synthetic"
    OBSERVATIONAL = "observational"
    UNKNOWN = "unknown"


class Detector(str, Enum):
    """Supported gravitational-wave laser interferometers with public LAL/WGS84 geometry."""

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
        return (
            math.radians(46.45514666665509)
            if self is Detector.H1
            else math.radians(30.562894333574896)
        )

    @property
    def longitude_rad(self) -> float:
        """Geodetic longitude of the interferometer vertex [radians, East positive]."""
        return (
            math.radians(-119.40765713911102)
            if self is Detector.H1
            else math.radians(-90.77424038872107)
        )

    @property
    def x_arm_azimuth_rad(self) -> float:
        """Orientation of the X-arm measured counter-clockwise from East [radians]."""
        deg = 125.99940358761 if self is Detector.H1 else 197.71649915577
        return math.radians(deg)

    @property
    def x_arm_azimuth_east_of_north_rad(self) -> float:
        """LAL convention X-arm azimuth measured clockwise (East) from North [radians]."""
        return (
            math.radians(324.00059641239)
            if self is Detector.H1
            else math.radians(252.28350084422942)
        )

    @property
    def y_arm_azimuth_east_of_north_rad(self) -> float:
        """LAL convention Y-arm azimuth measured clockwise (East) from North [radians]."""
        return (
            math.radians(234.00058707772268)
            if self is Detector.H1
            else math.radians(162.2835051699404)
        )

    @property
    def x_arm_altitude_rad(self) -> float:
        """X-arm local tilt altitude above horizontal [radians] (LIGO-T980044 / LAL)."""
        return -0.0006195000023581088 if self is Detector.H1 else -0.00031209998996928334

    @property
    def y_arm_altitude_rad(self) -> float:
        """Y-arm local tilt altitude above horizontal [radians] (LIGO-T980044 / LAL)."""
        return 1.249999968422344e-05 if self is Detector.H1 else -0.000610699993558228

    @property
    def response_tensor(self) -> NDArray[np.float64]:
        """3x3 symmetric ECEF detector tensor `D = 0.5 * (u_x u_x^T - u_y u_y^T)`."""
        lat = self.latitude_rad
        lon = self.longitude_rad
        e_east = np.array([-math.sin(lon), math.cos(lon), 0.0], dtype=np.float64)
        e_north = np.array(
            [
                -math.sin(lat) * math.cos(lon),
                -math.sin(lat) * math.sin(lon),
                math.cos(lat),
            ],
            dtype=np.float64,
        )
        e_up = np.array(
            [
                math.cos(lat) * math.cos(lon),
                math.cos(lat) * math.sin(lon),
                math.sin(lat),
            ],
            dtype=np.float64,
        )

        def _arm(az: float, alt: float) -> NDArray[np.float64]:
            return (
                math.cos(alt) * (math.sin(az) * e_east + math.cos(az) * e_north)
                + math.sin(alt) * e_up
            )

        ux = _arm(self.x_arm_azimuth_east_of_north_rad, self.x_arm_altitude_rad)
        uy = _arm(self.y_arm_azimuth_east_of_north_rad, self.y_arm_altitude_rad)
        tensor = np.asarray(0.5 * (np.outer(ux, ux) - np.outer(uy, uy)), dtype=np.float64)
        tensor.setflags(write=False)
        return tensor


class GatingMode(str, Enum):
    """Strain time-series transient-glitch mitigation mode."""

    UNGATED = "Ungated"
    GATED = "Gated"


@dataclass(frozen=True, slots=True)
class OrbitalParameters:
    """
    Keplerian binary orbital parameters governing Rømer Doppler phase modulation.

    Physical Reference Epoch Convention
    -----------------------------------
    `t_asc_gps` stores the LALSuite `orbitTp` parameter — the GPS epoch of periapsis
    passage (`M(t_asc_gps) = 0`), which coincides with the ascending-node passage time
    for circular orbits with `eccentricity = 0` and `argp_rad = 0`. The field name
    `t_asc_gps` is retained for backward API compatibility with v1.0/v1.1.0.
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

    @property
    def t_peri_gps(self) -> float:
        """Explicit physical alias for periapsis passage epoch `orbitTp` [GPS s]."""
        return self.t_asc_gps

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
    physical strain `(h0, cosi)`, automatically enforcing `|a_cross| <= a_plus` and
    physical declination `delta_rad in [-pi/2, pi/2]`.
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
        if isinstance(self.pulsar_id, bool) or not isinstance(self.pulsar_id, int):
            raise ValueError(f"pulsar_id must be an integer, got {self.pulsar_id!r}")
        if self.pulsar_id < 0:
            raise ValueError(f"pulsar_id must be >= 0, got {self.pulsar_id}")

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
        if not (-0.5 * math.pi - 1e-12 <= self.delta_rad <= 0.5 * math.pi + 1e-12):
            raise ValueError(
                f"Declination delta_rad must lie in [-pi/2, pi/2], got {self.delta_rad}"
            )
        if self.a_plus <= 0.0:
            raise ValueError(f"Plus polarization amplitude a_plus must be > 0, got {self.a_plus}")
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
        has_binary_keys = any(
            k in params for k in ("orbitasini", "orbitPeriod", "orbitTp", "orbitTasc", "orbitEcc")
        )
        asini_val = float(params["orbitasini"]) if "orbitasini" in params else 0.0
        if asini_val < 0.0:
            raise ValueError(f"orbitasini must be >= 0, got {asini_val}")
        if asini_val > 0.0:
            if "orbitPeriod" not in params:
                raise KeyError(
                    f"Binary pulsar {pulsar_id} specifies orbitasini={asini_val} "
                    "but is missing required parameter 'orbitPeriod'."
                )
            if "orbitTp" in params:
                t_orb = float(params["orbitTp"])
            elif "orbitTasc" in params:
                t_orb = float(params["orbitTasc"])
            else:
                raise KeyError(
                    f"Binary pulsar {pulsar_id} specifies orbitasini={asini_val} "
                    "but is missing required orbital epoch ('orbitTp' or 'orbitTasc')."
                )
            orbital = OrbitalParameters(
                period_sec=float(params["orbitPeriod"]),
                asini_sec=asini_val,
                t_asc_gps=t_orb,
                eccentricity=float(params.get("orbitEcc", 0.0)),
                argp_rad=float(params.get("orbitArgp", 0.0)),
            )
        elif has_binary_keys and "orbitasini" not in params:
            raise KeyError(
                f"Pulsar {pulsar_id} defines orbital keys without required 'orbitasini'."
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

    def parameter_fingerprint(self) -> str:
        """Return a deterministic SHA-256 hex digest of physical pulsar parameters."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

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
        if orb_raw is not None and not isinstance(orb_raw, Mapping):
            raise ValueError(f"orbital field must be a mapping or null, got {type(orb_raw)}")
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


def _check_unique_pulsar_ids(pulsars: Sequence[PulsarInjection]) -> list[PulsarInjection]:
    seen: set[int] = set()
    for p in pulsars:
        if p.pulsar_id in seen:
            raise ValueError(f"Duplicate pulsar_id {p.pulsar_id} detected in catalog.")
        seen.add(p.pulsar_id)
    return sorted(pulsars, key=lambda x: x.pulsar_id)


def save_pulsar_catalog_json(pulsars: Sequence[PulsarInjection], path: str | Path) -> Path:
    """Write a pulsar injection catalog (rejecting duplicate IDs) to a portable JSON file."""
    ordered = _check_unique_pulsar_ids(pulsars)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pulsars": [p.to_dict() for p in ordered]}
    out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def load_pulsar_catalog(path: str | Path) -> list[PulsarInjection]:
    """
    Load a pulsar catalog from either a JSON file (`{"pulsars": [...]}` or `[...]`)
    or a directory of LALSuite-style key=value `.cfg` files, enforcing unique pulsar IDs.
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
        return _check_unique_pulsar_ids(pulsars)

    raw = json.loads(src.read_text(encoding="utf-8"))
    entries = raw["pulsars"] if isinstance(raw, Mapping) and "pulsars" in raw else raw
    if not isinstance(entries, list):
        raise ValueError(f"Expected JSON list or {{'pulsars': [...]}} in {src}")
    return _check_unique_pulsar_ids([PulsarInjection.from_dict(item) for item in entries])


@dataclass(frozen=True, slots=True)
class SFTBandSlice:
    """Immutable narrowband Short Fourier Transform (SFT) slice centered on a signal track."""

    gps_epoch: int
    tsft_sec: float
    bin_indices: NDArray[np.int64]
    frequencies_hz: NDArray[np.float64]
    fourier_data: NDArray[np.complex128]

    def __post_init__(self) -> None:
        if isinstance(self.gps_epoch, bool) or not isinstance(self.gps_epoch, int):
            raise ValueError(f"gps_epoch must be an integer, got {self.gps_epoch!r}")
        if not math.isfinite(self.tsft_sec) or self.tsft_sec <= 0.0:
            raise ValueError(f"tsft_sec must be finite and > 0, got {self.tsft_sec}")
        if (
            self.bin_indices.ndim != 1
            or self.frequencies_hz.ndim != 1
            or self.fourier_data.ndim != 1
        ):
            raise ValueError("SFTBandSlice arrays must all be 1D.")
        if not (self.bin_indices.size == self.frequencies_hz.size == self.fourier_data.size):
            raise ValueError(
                "SFTBandSlice array lengths must match: "
                f"bins={self.bin_indices.size}, freqs={self.frequencies_hz.size}, "
                f"data={self.fourier_data.size}"
            )
        if self.fourier_data.size == 0:
            raise ValueError("SFTBandSlice must contain at least one frequency bin.")

        # Enforce read-only immutability on internal NumPy buffers
        object.__setattr__(
            self, "bin_indices", _freeze_array(np.asarray(self.bin_indices, dtype=np.int64))
        )
        object.__setattr__(
            self, "frequencies_hz", _freeze_array(np.asarray(self.frequencies_hz, dtype=np.float64))
        )
        object.__setattr__(
            self, "fourier_data", _freeze_array(np.asarray(self.fourier_data, dtype=np.complex128))
        )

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
        arr_f = np.asarray(arr, dtype=np.float64)
        if arr_f.ndim != 2 or arr_f.shape[1] != 4:
            raise ValueError(f"Expected (N, 4) SFT array, got shape {arr_f.shape}")
        if arr_f.shape[0] == 0:
            raise ValueError("SFT four-column array must contain at least one row.")
        raw_bins = arr_f[:, 0]
        if not np.all(np.isfinite(raw_bins)):
            raise ValueError(f"Epoch {gps_epoch}: bin index column contains non-finite values.")
        rounded_bins = np.rint(raw_bins)
        if np.any(np.abs(raw_bins - rounded_bins) > 1e-9):
            raise ValueError(
                f"Epoch {gps_epoch}: bin index column contains non-integral values "
                "(refusing silent rounding)."
            )
        if np.any(rounded_bins < 0):
            raise ValueError(f"Epoch {gps_epoch}: bin index column contains negative DFT bins.")
        return cls(
            gps_epoch=int(gps_epoch),
            tsft_sec=float(tsft_sec),
            bin_indices=rounded_bins.astype(np.int64),
            frequencies_hz=arr_f[:, 1].astype(np.float64, copy=True),
            fourier_data=(arr_f[:, 2] + 1j * arr_f[:, 3]).astype(np.complex128),
        )


@dataclass(frozen=True, slots=True)
class PulsarRecoverySeries:
    """Immutable cumulative coherent matched-filter recovery time series for one pulsar."""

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
    n_real_epochs: int | None = None
    n_template_epochs: int | None = None
    n_common_epochs: int | None = None
    n_missing_real_epochs: int = 0
    n_missing_template_epochs: int = 0
    n_segment_excluded_epochs: int = 0

    def __post_init__(self) -> None:
        arr_fields = (
            "gps_epochs",
            "h0_cos_epoch",
            "sigma_h0_cos_epoch",
            "h0_sin_epoch",
            "sigma_h0_sin_epoch",
            "h0_cos_cum",
            "sigma_h0_cos_cum",
            "h0_sin_cum",
            "sigma_h0_sin_cum",
            "h0_epoch",
            "sigma_h0_epoch",
            "h0_cum",
            "sigma_h0_cum",
            "phase_rad_cum",
            "sigma_phase_rad_cum",
            "snr_cum",
            "expected_snr_cum",
        )
        n_expected = int(self.gps_epochs.size)
        if n_expected == 0:
            raise ValueError("PulsarRecoverySeries must contain at least one analyzed epoch.")
        for fname in arr_fields:
            arr = getattr(self, fname)
            if arr.ndim != 1 or arr.size != n_expected:
                raise ValueError(
                    f"Field '{fname}' shape {arr.shape} does not match gps_epochs ({n_expected},)."
                )
            object.__setattr__(self, fname, _freeze_array(arr))
        for opt_name in ("support_widths", "valid_sideband_counts", "captured_power_fractions"):
            opt_arr = getattr(self, opt_name)
            if opt_arr is not None:
                if opt_arr.ndim != 1 or opt_arr.size != n_expected:
                    raise ValueError(
                        f"Optional field '{opt_name}' shape {opt_arr.shape} "
                        f"does not match gps_epochs ({n_expected},)."
                    )
                object.__setattr__(self, opt_name, _freeze_array(opt_arr))

    @property
    def n_sfts(self) -> int:
        """Total number of valid science SFT epochs coherently integrated."""
        return int(self.gps_epochs.size)

    @property
    def is_complete_epoch_match(self) -> bool:
        """True if every real & template epoch overlapped with zero invalid skips."""
        return (
            self.n_missing_real_epochs == 0
            and self.n_missing_template_epochs == 0
            and len(self.skipped_epochs) == 0
        )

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
        """Full-run recovered phase residual `atan2(h0_sin, h0_cos)` [rad], or NaN if undefined."""
        return float(self.phase_rad_cum[-1])

    @property
    def final_sigma_phase_rad(self) -> float:
        """1-sigma uncertainty on `final_phase_rad` [rad], or NaN if phase is undefined."""
        return float(self.sigma_phase_rad_cum[-1])

    @property
    def phase_defined(self) -> bool:
        """True when final recovered phase and its uncertainty are finite and identifiable."""
        return (
            math.isfinite(self.final_phase_rad)
            and math.isfinite(self.final_sigma_phase_rad)
            and self.final_sigma_phase_rad > 0.0
        )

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
        True when SNR < 3.0 (or phase is undefined), indicating Ricean positive bias on
        `h0 = hypot(cos, sin)` and breakdown of linearized phase uncertainty propagation.
        """
        return (
            not self.phase_defined
            or not math.isfinite(self.final_snr)
            or not math.isfinite(self.final_expected_snr)
            or self.final_expected_snr < LOW_SNR_WARNING_THRESHOLD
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
        """Equivalent interferometer timing offset `dphi / (2 * pi * f0)` [us] (NaN if undef)."""
        if not self.phase_defined:
            return math.nan
        return (self.final_phase_rad / (2.0 * math.pi * self.pulsar.f0_hz)) * 1e6

    @property
    def sigma_time_offset_us(self) -> float:
        """1-sigma uncertainty on `time_offset_us` [us] (NaN if phase is undefined)."""
        if not self.phase_defined:
            return math.nan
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
    reduced_chi2_amplitude_about_mean: float = math.nan
    reduced_chi2_timing_about_mean: float = math.nan
    included_amplitude_pulsar_ids: tuple[int, ...] = ()
    included_timing_pulsar_ids: tuple[int, ...] = ()
    excluded_timing_pulsar_ids: tuple[int, ...] = ()
    low_snr_pulsar_ids: tuple[int, ...] = ()
    provenance: DataProvenance = DataProvenance.UNKNOWN

    @classmethod
    def from_results(
        cls,
        detector: Detector,
        gating_mode: GatingMode,
        results: Sequence[PulsarRecoverySeries],
        *,
        provenance: DataProvenance = DataProvenance.UNKNOWN,
    ) -> EnsembleCalibrationSummary:
        """
        Combine per-pulsar estimates via inverse-variance weighting.

        Enforces unique pulsar IDs, consistent `(detector, gating_mode)`, explicit
        exclusion of pulsars with undefined phase from timing/phase averages, and
        undefined (`NaN`) fitted-mean reduced chi-squared when degrees of freedom <= 0.
        """
        if not results:
            raise ValueError("Cannot compute EnsembleCalibrationSummary from empty results.")

        seen_ids: set[int] = set()
        for r in results:
            if r.detector is not detector or r.gating_mode is not gating_mode:
                raise ValueError(
                    f"Result for pulsar {r.pulsar.pulsar_id} has "
                    f"({r.detector.value}, {r.gating_mode.value}) != "
                    f"({detector.value}, {gating_mode.value})."
                )
            if r.pulsar.pulsar_id in seen_ids:
                raise ValueError(f"Duplicate pulsar_id {r.pulsar.pulsar_id} in ensemble results.")
            seen_ids.add(r.pulsar.pulsar_id)

        ordered = tuple(sorted(results, key=lambda r: r.pulsar.pulsar_id))

        # Amplitude calibration bias across all pulsars with finite positive sigma_h0
        amp_items = [
            r
            for r in ordered
            if math.isfinite(r.fractional_h0_diff)
            and math.isfinite(r.sigma_fractional_h0_diff)
            and r.sigma_fractional_h0_diff > 0.0
        ]
        if not amp_items:
            raise ValueError("No pulsars have finite positive amplitude uncertainties.")

        fd = np.array([r.fractional_h0_diff for r in amp_items], dtype=np.float64)
        fd_sig = np.array([r.sigma_fractional_h0_diff for r in amp_items], dtype=np.float64)
        fd_scale = float(np.median(fd_sig))
        fd_norm_w = np.square(fd_scale / fd_sig)
        w_fd = float(np.sum(fd * fd_norm_w) / np.sum(fd_norm_w))
        sig_w_fd = float(fd_scale / math.sqrt(float(np.sum(fd_norm_w))))

        n_amp = len(amp_items)
        chi2_amp = float(np.sum(np.square(fd / fd_sig)) / n_amp)
        chi2_amp_mean = (
            float(np.sum(np.square((fd - w_fd) / fd_sig)) / (n_amp - 1))
            if n_amp > 1
            else math.nan
        )

        # Timing & phase calibration bias across pulsars with identifiable phase only
        timing_items = [r for r in ordered if r.phase_defined]
        excluded_timing = tuple(r.pulsar.pulsar_id for r in ordered if not r.phase_defined)
        low_snr_ids = tuple(r.pulsar.pulsar_id for r in ordered if r.low_snr_regime)

        if timing_items:
            to = np.array([r.time_offset_us for r in timing_items], dtype=np.float64)
            to_sig = np.array([r.sigma_time_offset_us for r in timing_items], dtype=np.float64)
            to_scale = float(np.median(to_sig))
            to_norm_w = np.square(to_scale / to_sig)
            w_to = float(np.sum(to * to_norm_w) / np.sum(to_norm_w))
            sig_w_to = float(to_scale / math.sqrt(float(np.sum(to_norm_w))))

            phases = np.array([r.final_phase_rad for r in timing_items], dtype=np.float64)
            phase_sigs = np.array([r.final_sigma_phase_rad for r in timing_items], dtype=np.float64)
            n_timing = len(timing_items)
            chi2_phase = float(np.sum(np.square(phases / phase_sigs)) / n_timing)
            chi2_to_mean = (
                float(np.sum(np.square((to - w_to) / to_sig)) / (n_timing - 1))
                if n_timing > 1
                else math.nan
            )
        else:
            w_to = math.nan
            sig_w_to = math.nan
            chi2_phase = math.nan
            chi2_to_mean = math.nan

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
            included_amplitude_pulsar_ids=tuple(r.pulsar.pulsar_id for r in amp_items),
            included_timing_pulsar_ids=tuple(r.pulsar.pulsar_id for r in timing_items),
            excluded_timing_pulsar_ids=excluded_timing,
            low_snr_pulsar_ids=low_snr_ids,
            provenance=provenance,
        )
