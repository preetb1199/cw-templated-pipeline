"""
Immutable domain models for the Continuous-Wave Templated Verification Pipeline.

Defines strongly typed value objects (`@dataclass(frozen=True, slots=True)`) representing
interferometer geometry, isolated/binary pulsar injection parameters, narrowband SFT
spectral slices, cumulative matched-filter time series, and ensemble calibration metrics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray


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
    """Keplerian binary orbital parameters governing Rømer Doppler phase modulation."""

    period_sec: float
    asini_sec: float
    t_asc_gps: float
    eccentricity: float = 0.0
    argp_rad: float = 0.0

    def __post_init__(self) -> None:
        if self.period_sec <= 0.0:
            raise ValueError(f"Orbital period must be positive, got {self.period_sec}")
        if self.asini_sec < 0.0:
            raise ValueError(f"Projected semi-major axis must be >= 0, got {self.asini_sec}")
        if not (0.0 <= self.eccentricity < 1.0):
            raise ValueError(f"Eccentricity must be in [0, 1), got {self.eccentricity}")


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
        if self.f0_hz <= 0.0:
            raise ValueError(f"Spin-wave frequency f0_hz must be > 0, got {self.f0_hz}")
        if self.a_plus < 0.0:
            raise ValueError(f"Plus polarization amplitude a_plus must be >= 0, got {self.a_plus}")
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
        if "orbitasini" in params and params["orbitasini"] > 0.0:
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


@dataclass(frozen=True, slots=True)
class SFTBandSlice:
    """Narrowband Short Fourier Transform (SFT) slice centered on a pulsar's signal track."""

    gps_epoch: int
    tsft_sec: float
    bin_indices: NDArray[np.int64]
    frequencies_hz: NDArray[np.float64]
    fourier_data: NDArray[np.complex128]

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
            bin_indices=arr[:, 0].astype(np.int64),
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
        fd_weights = 1.0 / np.square(fd_sig)
        w_fd = float(np.sum(fd * fd_weights) / np.sum(fd_weights))
        sig_w_fd = float(np.sqrt(1.0 / np.sum(fd_weights)))

        # Ensemble timing calibration bias [microseconds]
        to = np.array([r.time_offset_us for r in ordered], dtype=np.float64)
        to_sig = np.array([r.sigma_time_offset_us for r in ordered], dtype=np.float64)
        to_weights = 1.0 / np.square(to_sig)
        w_to = float(np.sum(to * to_weights) / np.sum(to_weights))
        sig_w_to = float(np.sqrt(1.0 / np.sum(to_weights)))

        # Reduced chi-squared against zero-bias null hypothesis (expected ~1.0 in Gaussian noise)
        dof = max(1, len(ordered))
        chi2_amp = float(np.sum(np.square(fd / fd_sig)) / dof)
        phases = np.array([r.final_phase_rad for r in ordered], dtype=np.float64)
        phase_sigs = np.array([r.final_sigma_phase_rad for r in ordered], dtype=np.float64)
        chi2_phase = float(np.sum(np.square(phases / phase_sigs)) / dof)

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
        )
