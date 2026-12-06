"""
Pluggable Continuous-Wave Signal Template Synthesis Backends.

Provides two interchangeable implementations of `TemplateBackend`:

1. `AnalyticCWSimulatorBackend`: Pure-NumPy physics-based CW SFT synthesizer modeling
   exact 3D ECEF interferometer detector-tensor beam patterns `F+(t), Fx(t)` (validated
   to < 1e-6 against `lal.ComputeDetAMResponse`), IAU 1982 GMST, circular heliocentric
   Earth barycentric Rømer Doppler delay, pulsar spin-down, robust Newton-Raphson +
   bracketed-bisection Kepler-equation binary orbital Rømer delay, analytic O4-scale
   colored Gaussian noise ASD, and controlled oracle-location baseband time-domain
   transient glitch injection excised with smooth inverse-Tukey gating windows.

   Important physical scope note: `AnalyticCWSimulatorBackend` is a standalone,
   self-contained research simulator intended for reproducible verification, testing,
   and demonstration. It does **not** replace JPL DE405 solar-system ephemerides,
   Shapiro/Einstein relativistic timing delays, Earth's rotational detector-position
   delay, or measured detector calibration provided by LALSuite (`LALPulsarTemplateBackend`).
   Furthermore, independently simulated narrowband pulsar slices do not represent a
   physically correlated broadband detector strain realization.

2. `LALPulsarTemplateBackend`: Optional IGWN adapter wrapping `lalpulsar.simulateCW`
   for isolated pulsars and `lalpulsar_Makefakedata_v5` for binary pulsars.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from cw_templated.models import (
    Detector,
    GatingMode,
    OrbitalParameters,
    PulsarInjection,
    SFTBandSlice,
)

# Physical constants for solar-system barycentric Rømer & sidereal beam modulation
EARTH_OMEGA_SIDEREAL = 2.0 * math.pi / 86164.0905  # Earth sidereal angular rate [rad/s]
EARTH_OMEGA_ORBITAL = 2.0 * math.pi / 31557600.0  # Mean heliocentric orbital rate [rad/s]
EARTH_ORBITAL_V_OVER_C = 9.936e-5  # Dimensionless mean orbital speed v_earth / c
OBLIQUITY_RAD = math.radians(23.4392911)  # J2000 ecliptic obliquity [rad]
GPS_J2000_OFFSET = 630763213.0  # GPS timestamp corresponding to J2000.0 (2000-01-01 12:00 UTC)
EARTH_L0_J2000_RAD = math.radians(100.46435)  # Mean heliocentric ecliptic longitude at J2000.0

# Complete historical GPS-UTC leap-second table (GPS start -> leap seconds GPS - UTC)
_GPS_LEAP_TABLE: tuple[tuple[int, int], ...] = (
    (0, 0),
    (46828800, 1),
    (78364801, 2),
    (109900802, 3),
    (173059203, 4),
    (252028804, 5),
    (315187205, 6),
    (346723206, 7),
    (393984007, 8),
    (425520008, 9),
    (457056009, 10),
    (504489610, 11),
    (551750411, 12),
    (599184012, 13),
    (820108813, 14),
    (914803214, 15),
    (1025136015, 16),
    (1119744016, 17),
    (1167264018, 18),  # Valid from 2017-01-01 00:00:00 UTC through O4 (2023-2026)
)


def gps_leap_seconds(gps_time: float | NDArray[np.float64]) -> NDArray[np.float64]:
    """Return historical `GPS - UTC` leap seconds for GPS timestamps (18 s since 2017-01-01)."""
    t = np.asarray(gps_time, dtype=np.float64)
    thresholds = np.array([row[0] for row in _GPS_LEAP_TABLE], dtype=np.float64)
    values = np.array([row[1] for row in _GPS_LEAP_TABLE], dtype=np.float64)
    idx = np.clip(np.searchsorted(thresholds, t, side="right") - 1, 0, len(_GPS_LEAP_TABLE) - 1)
    return np.asarray(values[idx], dtype=np.float64)


def compute_gmst_rad(gps_time: float | NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Compute Greenwich Mean Sidereal Time (GMST) [radians, wrapped to `[0, 2*pi)`]
    using the IAU 1982 expression referenced to J2000.0 (agrees with
    `lal.GreenwichMeanSiderealTime` to `< 5e-7 rad` across O4 epochs).
    """
    t = np.asarray(gps_time, dtype=np.float64)
    leap = gps_leap_seconds(t)
    # J2000.0 UTC is 2000-01-01 12:00:00 UTC -> GPS 630763213 (where GPS - UTC = 13 s)
    d_ut = ((t - leap) - (GPS_J2000_OFFSET - 13.0)) / 86400.0
    t_cent = d_ut / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * d_ut
        + 0.000387933 * np.square(t_cent)
        - (t_cent**3) / 38710000.0
    ) % 360.0
    return np.asarray(np.deg2rad(gmst_deg), dtype=np.float64)


def _exact_cycles_mod1(freq_hz: float, dt_sec: float) -> float:
    """Compute `(freq_hz * dt_sec) mod 1.0` without float64 catastrophic cancellation."""
    prod = Decimal(repr(freq_hz)) * Decimal(repr(dt_sec))
    frac = prod - prod.to_integral_value()
    return float(frac)


@dataclass(frozen=True, slots=True)
class GlitchEvent:
    """Time-domain transient instrumental glitch specification within a single SFT."""

    center_sec: float
    sigma_sec: float
    freq_offset_hz: float
    amplitude_sigma: float
    phase_rad: float


@dataclass(frozen=True, slots=True)
class PairedSimulationResult:
    """
    Controlled paired Ungated vs. Gated synthetic datasets sharing identical
    underlying signal, colored Gaussian noise, and oracle-location time-domain glitches.
    """

    ungated: dict[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]]
    gated: dict[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]]
    glitched_epochs: tuple[int, ...]
    mean_gated_duty_factor: float
    mean_glitched_epoch_duty_factor: float
    seed: int


class TemplateBackend(Protocol):
    """Strategy interface for synthesizing narrowband frequency-domain CW templates."""

    def synthesize_sft(
        self,
        pulsar: PulsarInjection,
        detector: Detector,
        gps_epoch: int,
        *,
        tsft_sec: int = 1800,
        min_freq_hz: float | None = None,
        max_freq_hz: float | None = None,
        narrowband_hz: float = 2.0,
    ) -> SFTBandSlice:
        """Synthesize a single noiseless narrowband template SFT at `gps_epoch`."""
        ...


def find_closest_bin_index(frequencies: NDArray[np.float64], target_freq: float) -> int:
    """Binary-search nearest frequency bin index with deterministic lower-bin tie-breaking."""
    n = int(frequencies.size)
    if n == 0:
        raise ValueError("frequencies array must be non-empty.")
    idx = bisect_left(frequencies, target_freq)
    if idx <= 0:
        return 0
    if idx >= n:
        return n - 1
    smaller = float(frequencies[idx - 1])
    bigger = float(frequencies[idx])
    return idx if (bigger - target_freq) < (target_freq - smaller) else (idx - 1)


def solve_kepler_equation(
    mean_anomaly: float | NDArray[np.float64],
    eccentricity: float,
    *,
    tol: float = 1e-13,
    max_iter: int = 30,
) -> NDArray[np.float64]:
    """
    Solve Kepler's equation `M = E - e * sin(E)` numerically via Newton-Raphson with
    a guaranteed bracketed-bisection fallback for extreme eccentricities `e -> 1`.

    Verifies `|E - e * sin(E) - M_wrapped| <= tol` on every element and raises
    `RuntimeError` if convergence is not achieved.
    """
    if not math.isfinite(eccentricity) or not (0.0 <= eccentricity < 1.0):
        raise ValueError(f"eccentricity must be finite and in [0, 1), got {eccentricity}")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"tol must be finite and > 0, got {tol}")
    if isinstance(max_iter, bool) or max_iter < 1:
        raise ValueError(f"max_iter must be an integer >= 1, got {max_iter}")

    m_raw = np.asarray(mean_anomaly, dtype=np.float64)
    if m_raw.size == 0:
        return np.array(m_raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(m_raw)):
        raise ValueError("mean_anomaly contains non-finite (NaN/inf) values.")
    if eccentricity == 0.0:
        return np.array(m_raw, dtype=np.float64, copy=True)

    # Wrap M to [-pi, pi] for globally convergent root finding, then restore full cycles
    two_pi = 2.0 * math.pi
    cycles = np.floor((m_raw + math.pi) / two_pi)
    m_wrapped = m_raw - cycles * two_pi

    # Third-order series seed for moderate e; sign-matched seed for high eccentricity
    if eccentricity < 0.8:
        ecc_anom = (
            m_wrapped
            + eccentricity * np.sin(m_wrapped)
            + 0.5 * (eccentricity**2) * np.sin(2.0 * m_wrapped)
        )
    else:
        ecc_anom = np.where(m_wrapped >= 0.0, math.pi, -math.pi)

    residual = ecc_anom - eccentricity * np.sin(ecc_anom) - m_wrapped
    for _ in range(max_iter):
        deriv = 1.0 - eccentricity * np.cos(ecc_anom)
        step = np.where(deriv > 0.0, residual / deriv, 0.0)
        ecc_anom = np.clip(ecc_anom - step, -math.pi, math.pi)
        residual = ecc_anom - eccentricity * np.sin(ecc_anom) - m_wrapped
        if float(np.max(np.abs(residual))) <= tol:
            break

    # Guaranteed bracketed bisection fallback for any unconverged extreme-e elements
    unconverged = np.abs(residual) > tol
    if np.any(unconverged):
        m_sub = m_wrapped[unconverged]
        lo = np.full(m_sub.shape, -math.pi, dtype=np.float64)
        hi = np.full(m_sub.shape, math.pi, dtype=np.float64)
        mid = np.zeros_like(m_sub)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            f_mid = mid - eccentricity * np.sin(mid) - m_sub
            if float(np.max(np.abs(f_mid))) <= tol or float(np.max(hi - lo)) <= 1e-15:
                break
            lo = np.where(f_mid < 0.0, mid, lo)
            hi = np.where(f_mid >= 0.0, mid, hi)
        ecc_anom = np.array(ecc_anom, copy=True)
        ecc_anom[unconverged] = mid
        residual = ecc_anom - eccentricity * np.sin(ecc_anom) - m_wrapped

    max_err = float(np.max(np.abs(residual)))
    if not math.isfinite(max_err) or max_err > tol:
        raise RuntimeError(
            f"Kepler solver failed to converge within tol={tol:.3e} for "
            f"eccentricity={eccentricity} (max residual={max_err:.3e})."
        )

    return np.asarray(ecc_anom + cycles * two_pi, dtype=np.float64)


def compute_binary_roemer_delay(
    gps_times: NDArray[np.float64], orbital: OrbitalParameters
) -> NDArray[np.float64]:
    """
    Compute Keplerian binary orbital Rømer light-travel-time delay [seconds]:
    `dt_bin(t) = -a*sin(i) * [(cos E - e) * sin(omega) + sqrt(1 - e^2) * sin E * cos(omega)]`
    where `E` satisfies Kepler's equation `M = E - e * sin(E)` referenced to periapsis
    epoch `orbital.t_asc_gps` (LALSuite `orbitTp`).
    """
    omega_b = 2.0 * math.pi / orbital.period_sec
    mean_anom = omega_b * (gps_times - orbital.t_asc_gps)
    ecc_anom = solve_kepler_equation(mean_anom, orbital.eccentricity)
    sqrt_one_minus_e2 = math.sqrt(1.0 - orbital.eccentricity * orbital.eccentricity)
    sin_w = math.sin(orbital.argp_rad)
    cos_w = math.cos(orbital.argp_rad)
    line_of_sight = (
        (np.cos(ecc_anom) - orbital.eccentricity) * sin_w
        + sqrt_one_minus_e2 * np.sin(ecc_anom) * cos_w
    )
    return np.asarray(-orbital.asini_sec * line_of_sight, dtype=np.float64)


def build_inverse_tukey_gate(
    t_local: NDArray[np.float64],
    glitch_events: Sequence[GlitchEvent],
    *,
    core_half_width_factor: float = 4.0,
    min_core_half_width_sec: float = 1.0,
    taper_sec: float = 2.0,
) -> NDArray[np.float64]:
    """
    Construct a smooth time-domain inverse-Tukey gating window `w(t) in [0, 1]`.

    Around each known synthetic transient glitch centered at `t_g` (controlled
    oracle-location gating):
      - `|t - t_g| <= h_core`: `w(t) = 0` (excised core)
      - `h_core < |t - t_g| < h_core + taper`: smooth half-cosine taper from 0 to 1
      - `|t - t_g| >= h_core + taper`: `w(t) = 1` (untouched strain data)

    When `glitch_events` is empty, returns identically `1.0` everywhere (zero bias).
    """
    window = np.ones(t_local.shape, dtype=np.float64)
    if not glitch_events:
        return window

    taper = max(float(taper_sec), 1e-6)
    for event in glitch_events:
        half_core = max(core_half_width_factor * event.sigma_sec, min_core_half_width_sec)
        dist = np.abs(t_local - event.center_sec)
        w_event = np.ones(t_local.shape, dtype=np.float64)
        in_core = dist <= half_core
        in_taper = (dist > half_core) & (dist < (half_core + taper))
        w_event[in_core] = 0.0
        if np.any(in_taper):
            u = (dist[in_taper] - half_core) / taper
            w_event[in_taper] = 0.5 * (1.0 - np.cos(math.pi * u))
        window *= w_event
    return window


def compute_antenna_patterns(
    detector: Detector,
    gps_time: float | NDArray[np.float64],
    alpha_rad: float,
    delta_rad: float,
    psi_rad: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute interferometer beam-pattern functions `F+(t)` and `Fx(t)` by direct
    3D ECEF contraction of the detector response tensor `D = 0.5*(u_x u_x^T - u_y u_y^T)`
    with the gravitational-wave polarization basis `(X, Y)` following the LALSuite
    `XLALComputeDetAMResponse` / Anderson et al. (2001) convention.

    Validated to `< 1e-6` absolute error against `lal.ComputeDetAMResponse` for both
    `H1` and `L1` across O4 epochs, sky positions, and polarization angles.
    """
    t = np.asarray(gps_time, dtype=np.float64)
    gmst = compute_gmst_rad(t)
    gha = gmst - alpha_rad

    cos_gha = np.cos(gha)
    sin_gha = np.sin(gha)
    cos_dec = math.cos(delta_rad)
    sin_dec = math.sin(delta_rad)
    cos_psi = math.cos(psi_rad)
    sin_psi = math.sin(psi_rad)

    x0 = -cos_psi * sin_gha - sin_psi * cos_gha * sin_dec
    x1 = -cos_psi * cos_gha + sin_psi * sin_gha * sin_dec
    x2 = np.full_like(gha, sin_psi * cos_dec)

    y0 = sin_psi * sin_gha - cos_psi * cos_gha * sin_dec
    y1 = sin_psi * cos_gha + cos_psi * sin_gha * sin_dec
    y2 = np.full_like(gha, cos_psi * cos_dec)

    x_vec = np.stack((x0, x1, x2), axis=-1)
    y_vec = np.stack((y0, y1, y2), axis=-1)
    d_mat = detector.response_tensor

    dx = x_vec @ d_mat
    dy = y_vec @ d_mat
    f_plus = np.sum(x_vec * dx, axis=-1) - np.sum(y_vec * dy, axis=-1)
    f_cross = np.sum(x_vec * dy, axis=-1) + np.sum(y_vec * dx, axis=-1)
    return np.asarray(f_plus, dtype=np.float64), np.asarray(f_cross, dtype=np.float64)


def model_o4_asd(freq_hz: float | NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Analytic O4-scale single-sided strain amplitude spectral density `sqrt(S_h(f))`
    [Hz^-1/2] combining low-frequency seismic wall, mid-band thermal floor, and
    high-frequency quantum shot noise.
    """
    f = np.maximum(np.asarray(freq_hz, dtype=np.float64), 10.0)
    seismic = (22.0 / f) ** 9
    thermal = (120.0 / f) ** 1.2
    quantum = (f / 260.0) ** 1.15
    return np.asarray(3.2e-24 * np.sqrt(seismic + thermal + quantum + 1.0), dtype=np.float64)


class AnalyticCWSimulatorBackend:
    """
    Dependency-free coherent Continuous-Wave SFT synthesizer & synthetic dataset generator.

    Synthesizes SFTs via heterodyned complex baseband time-domain phase integration + FFT,
    modeling exact 3D detector-tensor beam patterns `F+(t), Fx(t)`, circular Earth
    orbital Rømer Doppler delay, pulsar spin-down, numerical Kepler-equation binary orbits,
    colored O4-scale Gaussian noise, and controlled oracle-location time-domain transient
    glitches excised with smooth inverse-Tukey gating windows.
    """

    def __init__(
        self, oversample_factor: int = 4, subsegments_per_sft: int | None = None
    ) -> None:
        factor = (
            oversample_factor
            if subsegments_per_sft is None
            else max(2, min(oversample_factor, 8))
        )
        if factor < 2:
            raise ValueError("oversample_factor must be >= 2")
        self.oversample_factor = factor

    def _barycentric_time_delay(
        self, gps_times: NDArray[np.float64], pulsar: PulsarInjection
    ) -> NDArray[np.float64]:
        """
        Compute circular-orbit solar-system Rømer delay (referenced to J2000.0 mean
        heliocentric longitude) plus Keplerian binary orbital Rømer delay [seconds].
        """
        orb_phase = EARTH_L0_J2000_RAD + EARTH_OMEGA_ORBITAL * (gps_times - GPS_J2000_OFFSET)
        nx = math.cos(pulsar.delta_rad) * math.cos(pulsar.alpha_rad)
        ny = math.cos(pulsar.delta_rad) * math.sin(pulsar.alpha_rad)
        nz = math.sin(pulsar.delta_rad)
        rx = np.cos(orb_phase)
        ry = np.sin(orb_phase) * math.cos(OBLIQUITY_RAD)
        rz = np.sin(orb_phase) * math.sin(OBLIQUITY_RAD)
        r_au_sec = EARTH_ORBITAL_V_OVER_C / EARTH_OMEGA_ORBITAL
        delay = r_au_sec * (nx * rx + ny * ry + nz * rz)

        if pulsar.orbital is not None:
            delay = delay + compute_binary_roemer_delay(gps_times, pulsar.orbital)
        return np.asarray(delay, dtype=np.float64)

    def _synthesize_baseband_signal(
        self,
        pulsar: PulsarInjection,
        detector: Detector,
        gps_epoch: int,
        *,
        tsft_sec: int = 1800,
        min_freq_hz: float | None = None,
        max_freq_hz: float | None = None,
        narrowband_hz: float = 2.0,
        amplitude_scale: float = 1.0,
        phase_offset_rad: float = 0.0,
    ) -> tuple[
        NDArray[np.int64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.complex128],
        float,
        int,
        int,
    ]:
        """Generate heterodyned complex baseband signal `z(t)` and frequency grid metadata."""
        if tsft_sec <= 0:
            raise ValueError(f"tsft_sec must be > 0, got {tsft_sec}")
        if not math.isfinite(narrowband_hz) or narrowband_hz <= 0.0:
            raise ValueError(f"narrowband_hz must be finite and > 0, got {narrowband_hz}")

        df = 1.0 / float(tsft_sec)
        f_inst_epoch = pulsar.instantaneous_frequency(float(gps_epoch))
        f_lo = (f_inst_epoch - 0.5 * narrowband_hz) if min_freq_hz is None else min_freq_hz
        f_hi = (f_inst_epoch + 0.5 * narrowband_hz) if max_freq_hz is None else max_freq_hz

        start_bin = max(0, int(round(f_lo / df)))
        end_bin = max(0, int(round(f_hi / df)))
        if end_bin < start_bin:
            start_bin, end_bin = end_bin, start_bin
        bin_indices = np.arange(start_bin, end_bin + 1, dtype=np.int64)
        freqs = bin_indices.astype(np.float64) * df

        # Heterodyne around the integer bin midpoint so baseband sampling only needs ~8 Hz
        band_span_hz = max(float(freqs[-1] - freqs[0]), 1.0)
        fs_het = max(4.0, float(self.oversample_factor) * band_span_hz)
        n_samples = int(round(fs_het * tsft_sec))
        if n_samples % 2 == 1:
            n_samples += 1
        dt = float(tsft_sec) / float(n_samples)

        center_bin = (start_bin + end_bin) // 2
        f_het = float(center_bin) * df

        t_local = np.arange(n_samples, dtype=np.float64) * dt
        t_gps = float(gps_epoch) + t_local

        f_plus, f_cross = compute_antenna_patterns(
            detector, t_gps, pulsar.alpha_rad, pulsar.delta_rad, pulsar.psi_rad
        )
        # Positive-frequency analytic strain envelope: (1/2) * (F+ * A+ - i * Fx * Ax)
        envelope = (
            0.5 * amplitude_scale * (f_plus * pulsar.a_plus - 1j * f_cross * pulsar.a_cross)
        )

        # Reduce large multi-year carrier cycles `f0 * dt_epoch_ref` mod 1 using Decimal so
        # multi-decade baselines (O(10^12) cycles) retain sub-nanoradian phase precision.
        dt_epoch_ref = float(gps_epoch) - pulsar.ref_time_gps
        roemer = self._barycentric_time_delay(t_gps, pulsar)
        epoch_cycles_mod1 = _exact_cycles_mod1(pulsar.f0_hz, dt_epoch_ref)
        spindown_epoch_mod1 = _exact_cycles_mod1(0.5 * pulsar.f1dot_hz_per_s, dt_epoch_ref**2)
        tau_local = t_local + roemer
        spindown_local = pulsar.f1dot_hz_per_s * (
            dt_epoch_ref * tau_local + 0.5 * np.square(tau_local)
        )

        phi_het = (
            pulsar.phi0_rad
            + phase_offset_rad
            + 2.0
            * math.pi
            * (
                epoch_cycles_mod1
                + spindown_epoch_mod1
                + pulsar.f0_hz * roemer
                + (pulsar.f0_hz - f_het) * t_local
                + spindown_local
            )
        )

        z_baseband = np.asarray(envelope * np.exp(1j * phi_het), dtype=np.complex128)
        fft_first_bin = center_bin - (n_samples // 2)
        slice_offset = int(start_bin - fft_first_bin)
        return bin_indices, freqs, t_local, z_baseband, dt, slice_offset, center_bin

    def synthesize_sft(
        self,
        pulsar: PulsarInjection,
        detector: Detector,
        gps_epoch: int,
        *,
        tsft_sec: int = 1800,
        min_freq_hz: float | None = None,
        max_freq_hz: float | None = None,
        narrowband_hz: float = 2.0,
        amplitude_scale: float = 1.0,
        phase_offset_rad: float = 0.0,
    ) -> SFTBandSlice:
        """Synthesize a phase-coherent narrowband CW SFT via heterodyned baseband FFT."""
        bin_indices, freqs, _, z_baseband, dt, slice_offset, _ = self._synthesize_baseband_signal(
            pulsar,
            detector,
            gps_epoch,
            tsft_sec=tsft_sec,
            min_freq_hz=min_freq_hz,
            max_freq_hz=max_freq_hz,
            narrowband_hz=narrowband_hz,
            amplitude_scale=amplitude_scale,
            phase_offset_rad=phase_offset_rad,
        )
        fft_shifted = np.fft.fftshift(np.fft.fft(z_baseband)) * dt
        fourier_data = fft_shifted[slice_offset : slice_offset + bin_indices.size]

        return SFTBandSlice(
            gps_epoch=int(gps_epoch),
            tsft_sec=float(tsft_sec),
            bin_indices=bin_indices,
            frequencies_hz=freqs,
            fourier_data=np.asarray(fourier_data, dtype=np.complex128),
        )

    def simulate_paired_observation_datasets(
        self,
        pulsars: Sequence[PulsarInjection],
        detector: Detector,
        gps_epochs: Sequence[int],
        *,
        tsft_sec: int = 1800,
        narrowband_hz: float = 2.0,
        calibration_amp_bias: float = 0.0,
        calibration_time_offset_us: float = 0.0,
        glitch_rate: float = 0.12,
        glitch_amplitude_sigma: float = 320.0,
        glitch_duration_sec: float = 0.30,
        gate_taper_sec: float = 2.0,
        seed: int = 42,
    ) -> PairedSimulationResult:
        """
        Synthesize strictly controlled, paired `UNGATED` and `GATED` datasets sharing
        identical underlying signals, colored O4-scale Gaussian noise realizations, and
        localized time-domain baseband transient glitches excised via **controlled
        oracle-location** smooth inverse-Tukey gating windows.

        On clean epochs, `w_gate(t) == 1` identically so Ungated and Gated SFTs are
        bit-for-bit identical. Note: this models known glitch locations for algorithmic
        gating verification, not an autonomous operational glitch detector.
        """
        if tsft_sec <= 0:
            raise ValueError(f"tsft_sec must be > 0, got {tsft_sec}")
        if not math.isfinite(narrowband_hz) or narrowband_hz <= 0.0:
            raise ValueError(f"narrowband_hz must be finite and > 0, got {narrowband_hz}")
        if not (0.0 <= glitch_rate <= 1.0):
            raise ValueError(f"glitch_rate must lie in [0, 1], got {glitch_rate}")
        if glitch_amplitude_sigma < 0.0:
            raise ValueError("glitch_amplitude_sigma must be >= 0")
        if glitch_duration_sec <= 0.0:
            raise ValueError("glitch_duration_sec must be > 0")
        if gate_taper_sec < 0.0:
            raise ValueError("gate_taper_sec must be >= 0")

        epoch_ints = [int(g) for g in gps_epochs]
        if len(set(epoch_ints)) != len(epoch_ints):
            raise ValueError("gps_epochs must not contain duplicate timestamps.")

        det_seed_offset = 0 if detector is Detector.H1 else 10_000
        sched_rng = np.random.default_rng(seed + det_seed_offset)
        epoch_has_glitch = sched_rng.random(len(epoch_ints)) < glitch_rate

        # Pre-generate shared detector-level transient glitch schedules per epoch
        raw_margin = max(12.0, 5.0 * glitch_duration_sec + gate_taper_sec + 2.0)
        margin = min(raw_margin, 0.25 * float(tsft_sec))
        glitches_by_epoch: dict[int, list[GlitchEvent]] = {}
        glitched_epoch_ids: list[int] = []
        for e_idx, g_int in enumerate(epoch_ints):
            if epoch_has_glitch[e_idx] and glitch_amplitude_sigma > 0.0:
                glitched_epoch_ids.append(g_int)
                n_bursts = int(sched_rng.integers(1, 3))
                events: list[GlitchEvent] = []
                for _ in range(n_bursts):
                    t_c = float(sched_rng.uniform(margin, float(tsft_sec) - margin))
                    sigma_t = float(glitch_duration_sec * sched_rng.uniform(0.75, 1.35))
                    amp_s = float(glitch_amplitude_sigma * sched_rng.uniform(0.7, 1.45))
                    f_off = float(sched_rng.uniform(-0.35 * narrowband_hz, 0.35 * narrowband_hz))
                    phi_g = float(sched_rng.uniform(0.0, 2.0 * math.pi))
                    events.append(
                        GlitchEvent(
                            center_sec=t_c,
                            sigma_sec=sigma_t,
                            freq_offset_hz=f_off,
                            amplitude_sigma=amp_s,
                            phase_rad=phi_g,
                        )
                    )
                glitches_by_epoch[g_int] = events
            else:
                glitches_by_epoch[g_int] = []

        ungated_ds: dict[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]] = {}
        gated_ds: dict[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]] = {}
        duty_factors_all: list[float] = []
        duty_factors_glitched: list[float] = []

        for pulsar in pulsars:
            u_real: dict[int, SFTBandSlice] = {}
            g_real: dict[int, SFTBandSlice] = {}
            tmpl_dict: dict[int, SFTBandSlice] = {}
            phase_bias = 2.0 * math.pi * pulsar.f0_hz * (calibration_time_offset_us * 1e-6)
            amp_scale = 1.0 + calibration_amp_bias

            p_rng = np.random.default_rng(
                seed * 1009 + pulsar.pulsar_id * 97 + (1 if detector is Detector.H1 else 2)
            )

            for g_int in epoch_ints:
                bin_indices, freqs, t_local, z_tmpl, dt, slice_offset, center_bin = (
                    self._synthesize_baseband_signal(
                        pulsar,
                        detector,
                        g_int,
                        tsft_sec=tsft_sec,
                        narrowband_hz=narrowband_hz,
                        amplitude_scale=1.0,
                        phase_offset_rad=0.0,
                    )
                )
                n_samples = t_local.size
                df = 1.0 / float(tsft_sec)
                full_fft_freqs = (
                    center_bin + np.arange(-(n_samples // 2), n_samples // 2, dtype=np.int64)
                ).astype(np.float64) * df

                tmpl_fft = np.fft.fftshift(np.fft.fft(z_tmpl)) * dt
                tmpl_slice = SFTBandSlice(
                    gps_epoch=g_int,
                    tsft_sec=float(tsft_sec),
                    bin_indices=bin_indices,
                    frequencies_hz=freqs,
                    fourier_data=np.asarray(
                        tmpl_fft[slice_offset : slice_offset + bin_indices.size],
                        dtype=np.complex128,
                    ),
                )

                if calibration_amp_bias == 0.0 and calibration_time_offset_us == 0.0:
                    z_true = z_tmpl
                else:
                    phase_fac = amp_scale * complex(math.cos(phase_bias), math.sin(phase_bias))
                    z_true = z_tmpl * phase_fac

                # Colored O4-scale complex Gaussian noise:
                # Re(N_k), Im(N_k) ~ Normal(0, 0.5 * sqrt(Tsft) * ASD(f_k))
                asd_full = model_o4_asd(full_fft_freqs)
                sigma_re_im_full = 0.5 * math.sqrt(float(tsft_sec)) * asd_full
                noise_fft = p_rng.normal(0.0, sigma_re_im_full) + 1j * p_rng.normal(
                    0.0, sigma_re_im_full
                )
                z_noise = np.fft.ifft(np.fft.ifftshift(noise_fft)) / dt

                events = glitches_by_epoch[g_int]
                if events:
                    sigma_t = float(np.sqrt(np.mean(np.abs(z_noise) ** 2)))
                    z_glitch = np.zeros(n_samples, dtype=np.complex128)
                    for ev in events:
                        tau = t_local - ev.center_sec
                        envelope = np.exp(-0.5 * np.square(tau / ev.sigma_sec))
                        carrier = np.exp(
                            1j * (2.0 * math.pi * ev.freq_offset_hz * tau + ev.phase_rad)
                        )
                        z_glitch += (ev.amplitude_sigma * sigma_t) * envelope * carrier

                    z_ungated = z_true + z_noise + z_glitch
                    w_gate = build_inverse_tukey_gate(t_local, events, taper_sec=gate_taper_sec)
                    z_gated = w_gate * z_ungated

                    duty = float(np.mean(w_gate))
                    duty_factors_all.append(duty)
                    duty_factors_glitched.append(duty)

                    u_fft = np.fft.fftshift(np.fft.fft(z_ungated)) * dt
                    g_fft = np.fft.fftshift(np.fft.fft(z_gated)) * dt
                    u_spec = np.asarray(
                        u_fft[slice_offset : slice_offset + bin_indices.size], dtype=np.complex128
                    )
                    g_spec = np.asarray(
                        g_fft[slice_offset : slice_offset + bin_indices.size], dtype=np.complex128
                    )
                else:
                    duty_factors_all.append(1.0)
                    z_clean = z_true + z_noise
                    c_fft = np.fft.fftshift(np.fft.fft(z_clean)) * dt
                    u_spec = np.asarray(
                        c_fft[slice_offset : slice_offset + bin_indices.size], dtype=np.complex128
                    )
                    g_spec = u_spec.copy()

                u_real[g_int] = SFTBandSlice(
                    gps_epoch=g_int,
                    tsft_sec=float(tsft_sec),
                    bin_indices=bin_indices,
                    frequencies_hz=freqs,
                    fourier_data=u_spec,
                )
                g_real[g_int] = SFTBandSlice(
                    gps_epoch=g_int,
                    tsft_sec=float(tsft_sec),
                    bin_indices=bin_indices,
                    frequencies_hz=freqs,
                    fourier_data=g_spec,
                )
                tmpl_dict[g_int] = tmpl_slice

            ungated_ds[pulsar.pulsar_id] = (u_real, tmpl_dict)
            gated_ds[pulsar.pulsar_id] = (g_real, tmpl_dict)

        mean_duty = float(np.mean(duty_factors_all)) if duty_factors_all else 1.0
        mean_glitched_duty = (
            float(np.mean(duty_factors_glitched)) if duty_factors_glitched else 1.0
        )
        return PairedSimulationResult(
            ungated=ungated_ds,
            gated=gated_ds,
            glitched_epochs=tuple(glitched_epoch_ids),
            mean_gated_duty_factor=mean_duty,
            mean_glitched_epoch_duty_factor=mean_glitched_duty,
            seed=seed,
        )

    def simulate_observation_dataset(
        self,
        pulsars: Sequence[PulsarInjection],
        detector: Detector,
        gps_epochs: Sequence[int],
        *,
        gating_mode: GatingMode = GatingMode.UNGATED,
        tsft_sec: int = 1800,
        narrowband_hz: float = 2.0,
        calibration_amp_bias: float = 0.0,
        calibration_time_offset_us: float = 0.0,
        glitch_rate: float = 0.12,
        glitch_amplitude_sigma: float = 320.0,
        glitch_duration_sec: float = 0.30,
        gate_taper_sec: float = 2.0,
        seed: int = 42,
    ) -> dict[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]]:
        """Synthesize paired `(real_sfts, template_sfts)` for a single `GatingMode`."""
        paired = self.simulate_paired_observation_datasets(
            pulsars,
            detector,
            gps_epochs,
            tsft_sec=tsft_sec,
            narrowband_hz=narrowband_hz,
            calibration_amp_bias=calibration_amp_bias,
            calibration_time_offset_us=calibration_time_offset_us,
            glitch_rate=glitch_rate,
            glitch_amplitude_sigma=glitch_amplitude_sigma,
            glitch_duration_sec=glitch_duration_sec,
            gate_taper_sec=gate_taper_sec,
            seed=seed,
        )
        return paired.gated if gating_mode is GatingMode.GATED else paired.ungated


class LALPulsarTemplateBackend:
    """
    Optional IGWN template synthesizer backed by `lalpulsar`.

    - Isolated pulsars: synthesized in memory via `lalpulsar.simulateCW.CWSimulator`,
      reading authoritative SFT metadata (`f0`, `deltaF`, `epoch`) from each generated SFT.
    - Binary pulsars: synthesized via `lalpulsar_Makefakedata_v5` with full Keplerian and
      relativistic barycentric timing and loaded via `lalpulsar.LoadSFTs`.
    """

    def __init__(
        self,
        earth_ephemeris: str | Path,
        sun_ephemeris: str | Path,
        dt_wf_sec: float = 1.0,
        subprocess_timeout_sec: float = 120.0,
    ) -> None:
        if not math.isfinite(dt_wf_sec) or dt_wf_sec <= 0.0:
            raise ValueError(f"dt_wf_sec must be finite and > 0, got {dt_wf_sec}")
        if not math.isfinite(subprocess_timeout_sec) or subprocess_timeout_sec <= 0.0:
            raise ValueError(f"subprocess_timeout_sec must be > 0, got {subprocess_timeout_sec}")
        self.earth_ephem = str(Path(earth_ephemeris).resolve())
        self.sun_ephem = str(Path(sun_ephemeris).resolve())
        self.dt_wf_sec = dt_wf_sec
        self.subprocess_timeout_sec = subprocess_timeout_sec

    def synthesize_sft(
        self,
        pulsar: PulsarInjection,
        detector: Detector,
        gps_epoch: int,
        *,
        tsft_sec: int = 1800,
        min_freq_hz: float | None = None,
        max_freq_hz: float | None = None,
        narrowband_hz: float = 2.0,
    ) -> SFTBandSlice:
        """Dispatch to isolated in-memory `CWSimulator` or binary `Makefakedata_v5`."""
        if tsft_sec <= 0:
            raise ValueError(f"tsft_sec must be > 0, got {tsft_sec}")
        f_inst = pulsar.instantaneous_frequency(float(gps_epoch))
        f_lo = (f_inst - 0.5 * narrowband_hz) if min_freq_hz is None else min_freq_hz
        f_hi = (f_inst + 0.5 * narrowband_hz) if max_freq_hz is None else max_freq_hz
        if f_hi < f_lo:
            f_lo, f_hi = f_hi, f_lo

        if pulsar.is_binary:
            return self._synthesize_binary_sft(
                pulsar, detector, gps_epoch, tsft_sec=tsft_sec, f_lo=f_lo, f_hi=f_hi
            )
        return self._synthesize_isolated_sft(
            pulsar, detector, gps_epoch, tsft_sec=tsft_sec, f_lo=f_lo, f_hi=f_hi
        )

    def _synthesize_isolated_sft(
        self,
        pulsar: PulsarInjection,
        detector: Detector,
        gps_epoch: int,
        *,
        tsft_sec: int,
        f_lo: float,
        f_hi: float,
    ) -> SFTBandSlice:
        from lalpulsar import simulateCW

        f0 = pulsar.f0_hz
        f1 = pulsar.f1dot_hz_per_s
        ap = pulsar.a_plus
        ax = pulsar.a_cross

        def _waveform(dt: NDArray[np.float64]) -> tuple[NDArray[np.float64], float, float]:
            dphi = 2.0 * np.pi * (f0 * dt + 0.5 * f1 * (dt**2))
            return dphi, ap, ax

        sim = simulateCW.CWSimulator(
            pulsar.ref_time_gps,
            int(gps_epoch),
            tsft_sec,
            _waveform,
            self.dt_wf_sec,
            pulsar.phi0_rad,
            pulsar.psi_rad,
            pulsar.alpha_rad,
            pulsar.delta_rad,
            detector.value,
            earth_ephem_file=self.earth_ephem,
            sun_ephem_file=self.sun_ephem,
        )

        full_freq = int(math.ceil(f_hi)) + 1
        for sft_obj, _, _ in sim.get_sfts(full_freq, tsft_sec, noise_sqrt_Sh=0.0):
            data_arr = np.asarray(sft_obj.data.data, dtype=np.complex128)
            sft_len = int(data_arr.size)
            if sft_len == 0:
                raise RuntimeError(f"CWSimulator returned an empty SFT at GPS epoch {gps_epoch}")
            # Read authoritative SFT metadata whenever provided by LALSuite
            sft_f0 = float(getattr(sft_obj, "f0", 0.0))
            sft_df = float(getattr(sft_obj, "deltaF", 1.0 / float(tsft_sec)))
            if not math.isfinite(sft_df) or sft_df <= 0.0:
                raise RuntimeError(f"Invalid SFT deltaF={sft_df} from CWSimulator.")
            sft_epoch_obj = getattr(sft_obj, "epoch", None)
            sft_gps = (
                int(sft_epoch_obj.gpsSeconds)
                if sft_epoch_obj is not None and hasattr(sft_epoch_obj, "gpsSeconds")
                else int(gps_epoch)
            )
            grid = sft_f0 + np.arange(sft_len, dtype=np.float64) * sft_df
            min_idx = find_closest_bin_index(grid, f_lo)
            max_idx = find_closest_bin_index(grid, f_hi)
            if max_idx < min_idx:
                min_idx, max_idx = max_idx, min_idx
            start_bin = int(round(float(grid[min_idx]) / sft_df))
            bins = np.arange(start_bin, start_bin + (max_idx - min_idx + 1), dtype=np.int64)
            return SFTBandSlice(
                gps_epoch=sft_gps,
                tsft_sec=float(round(1.0 / sft_df)),
                bin_indices=bins,
                frequencies_hz=grid[min_idx : max_idx + 1].copy(),
                fourier_data=data_arr[min_idx : max_idx + 1].copy(),
            )
        raise RuntimeError(f"CWSimulator yielded no SFTs at GPS epoch {gps_epoch}")

    def _synthesize_binary_sft(
        self,
        pulsar: PulsarInjection,
        detector: Detector,
        gps_epoch: int,
        *,
        tsft_sec: int,
        f_lo: float,
        f_hi: float,
    ) -> SFTBandSlice:
        import lalpulsar

        if pulsar.orbital is None:
            raise ValueError("Binary synthesis requires OrbitalParameters.")
        if not Path(self.earth_ephem).is_file():
            raise FileNotFoundError(f"Earth ephemeris file not found: {self.earth_ephem}")
        if not Path(self.sun_ephem).is_file():
            raise FileNotFoundError(f"Sun ephemeris file not found: {self.sun_ephem}")

        band = max(f_hi - f_lo, 1.0 / float(tsft_sec))
        env = os.environ.copy()
        py_bin = os.path.dirname(sys.executable)
        env["PATH"] = py_bin + os.pathsep + env.get("PATH", "")
        exe = shutil.which("lalpulsar_Makefakedata_v5", path=env["PATH"])
        if exe is None:
            raise FileNotFoundError(
                "Executable 'lalpulsar_Makefakedata_v5' was not found on PATH."
            )

        with tempfile.TemporaryDirectory(prefix="cw_bin_sft_") as tmp_dir:
            cfg_path = Path(tmp_dir) / "source.cfg"
            orb: OrbitalParameters = pulsar.orbital
            cfg_path.write_text(
                f"[Pulsar]\n"
                f"Alpha = {pulsar.alpha_rad:.15g}\n"
                f"Delta = {pulsar.delta_rad:.15g}\n"
                f"Freq = {pulsar.f0_hz:.15g}\n"
                f"f1dot = {pulsar.f1dot_hz_per_s:.15g}\n"
                f"refTime = {pulsar.ref_time_gps:.15g}\n"
                f"aPlus = {pulsar.a_plus:.15g}\n"
                f"aCross = {pulsar.a_cross:.15g}\n"
                f"psi = {pulsar.psi_rad:.15g}\n"
                f"phi0 = {pulsar.phi0_rad:.15g}\n"
                f"orbitasini = {orb.asini_sec:.15g}\n"
                f"orbitPeriod = {orb.period_sec:.15g}\n"
                f"orbitTp = {orb.t_asc_gps:.15g}\n"
                f"orbitEcc = {orb.eccentricity:.15g}\n"
                f"orbitArgp = {orb.argp_rad:.15g}\n",
                encoding="utf-8",
            )
            out_sft_dir = Path(tmp_dir) / "sfts"
            out_sft_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                exe,
                "--duration",
                str(tsft_sec),
                "--ephemEarth",
                self.earth_ephem,
                "--ephemSun",
                self.sun_ephem,
                "--Tsft",
                str(tsft_sec),
                "--IFO",
                detector.value,
                "-n",
                str(out_sft_dir) + "/",
                "--fmin",
                f"{f_lo:.15g}",
                "--Band",
                f"{band:.15g}",
                "--startTime",
                str(gps_epoch),
                "--injectionSources",
                str(cfg_path),
            ]
            try:
                res = subprocess.run(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.subprocess_timeout_sec,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"lalpulsar_Makefakedata_v5 timed out after {self.subprocess_timeout_sec}s "
                    f"at GPS {gps_epoch}"
                ) from exc
            if res.returncode != 0:
                raise RuntimeError(
                    f"lalpulsar_Makefakedata_v5 exited with code {res.returncode} "
                    f"at GPS {gps_epoch}: {res.stderr.strip()}"
                )
            sft_files = sorted(out_sft_dir.glob("*.sft"))
            if not sft_files:
                raise RuntimeError(
                    f"lalpulsar_Makefakedata_v5 produced no .sft files at GPS {gps_epoch}."
                )
            cat = lalpulsar.SFTdataFind(str(out_sft_dir / "*.sft"), None)
            loaded = lalpulsar.LoadSFTs(cat, -1, -1)
            if loaded is None or loaded.length != 1:
                n_got = 0 if loaded is None else int(loaded.length)
                raise RuntimeError(
                    f"Expected exactly 1 SFT from Makefakedata_v5 at GPS {gps_epoch}, got {n_got}."
                )
            sft = loaded.data[0]
            sft_df = float(sft.deltaF)
            expected_df = 1.0 / float(tsft_sec)
            if abs(sft_df - expected_df) > 1e-9 * expected_df:
                raise RuntimeError(
                    f"Makefakedata_v5 returned deltaF={sft_df} Hz != expected {expected_df} Hz."
                )
            sft_gps = int(sft.epoch.gpsSeconds)
            freqs = float(sft.f0) + np.arange(sft.data.length, dtype=np.float64) * sft_df
            start_bin = int(round(float(sft.f0) / sft_df))
            bins = np.arange(start_bin, start_bin + sft.data.length, dtype=np.int64)
            return SFTBandSlice(
                gps_epoch=sft_gps,
                tsft_sec=float(tsft_sec),
                bin_indices=bins,
                frequencies_hz=freqs,
                fourier_data=np.asarray(sft.data.data, dtype=np.complex128),
            )


def generate_synthetic_o4_catalog(seed: int = 2026) -> list[PulsarInjection]:
    """
    Create a diverse, 100% synthetic 12-pulsar Continuous-Wave catalog spanning
    `[18.5 Hz, 910.5 Hz]` (10 isolated spinning-down pulsars + 2 binary systems,
    including one eccentric binary) for testing, benchmarking, and visual demonstrations.
    """
    rng = np.random.default_rng(seed)
    ref_gps = 1_368_979_218.0  # Synthetic reference epoch (2023-05-24T16:00:00 UTC)
    synthetic_freqs = [
        18.5,
        31.25,
        57.8,
        92.4,
        138.0,
        215.6,
        310.0,
        445.2,
        620.8,
        910.5,
        275.4,
        780.2,
    ]
    catalog: list[PulsarInjection] = []
    for idx, f0 in enumerate(synthetic_freqs):
        asd_f = float(model_o4_asd(f0))
        h0 = float(asd_f * rng.uniform(0.32, 0.58))
        cosi = float(rng.uniform(-0.85, 0.85))
        f1dot = float(-10.0 ** rng.uniform(-13.0, -9.8))
        alpha = float(rng.uniform(0.0, 2.0 * math.pi))
        delta = float(rng.uniform(-1.1, 1.1))
        psi = float(rng.uniform(-0.75, 0.75))
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))

        orbital: OrbitalParameters | None = None
        if idx >= 10:
            orbital = OrbitalParameters(
                period_sec=81_200.0 if idx == 10 else 64_800.0,
                asini_sec=2.15 if idx == 10 else 1.45,
                t_asc_gps=ref_gps + (12_000.0 if idx == 10 else 28_500.0),
                eccentricity=0.0 if idx == 10 else 0.12,
                argp_rad=0.4 if idx == 10 else 1.15,
            )

        catalog.append(
            PulsarInjection.from_h0_cosi(
                pulsar_id=idx,
                f0_hz=f0,
                f1dot_hz_per_s=f1dot,
                ref_time_gps=ref_gps,
                alpha_rad=alpha,
                delta_rad=delta,
                psi_rad=psi,
                phi0_rad=phi0,
                h0=h0,
                cosi=cosi,
                orbital=orbital,
            )
        )
    return catalog
