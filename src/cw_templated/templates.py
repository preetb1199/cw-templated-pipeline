"""
Pluggable Continuous-Wave Signal Template Synthesis Backends.

Provides two interchangeable implementations of `TemplateBackend`:

1. `AnalyticCWSimulatorBackend`: Pure-NumPy physics-based CW SFT synthesizer modeling
   interferometer sidereal antenna-pattern modulation `F+(t), Fx(t)` (Jaranowski,
   Krolak & Schutz 1998), circular heliocentric Earth barycentric Rømer Doppler delay,
   pulsar spin-down, numerical Kepler-equation binary orbital Rømer delay, analytic
   O4-scale colored Gaussian noise ASD, and time-domain transient glitch injection
   with actual inverse-Tukey gating windows.

   Important physical scope note: `AnalyticCWSimulatorBackend` is a standalone,
   self-contained research simulator intended for reproducible verification, testing,
   and demonstration. It does **not** replace JPL DE405 solar-system ephemerides,
   Shapiro/Einstein relativistic timing delays, or measured detector calibration
   provided by LALSuite (`LALPulsarTemplateBackend`).

2. `LALPulsarTemplateBackend`: IGWN adapter wrapping `lalpulsar.simulateCW` for
   isolated pulsars and `lalpulsar_Makefakedata_v5` for binary pulsars.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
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
GPS_J2000_OFFSET = 630763213.0  # GPS timestamp corresponding to J2000.0 epoch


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
    underlying signal, colored Gaussian noise, and time-domain glitch realizations.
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
    Solve Kepler's equation `M = E - e * sin(E)` numerically via Newton-Raphson
    iteration to `< tol` residual accuracy for arbitrary eccentricity `0 <= e < 1`.
    """
    if not (0.0 <= eccentricity < 1.0):
        raise ValueError(f"eccentricity must lie in [0, 1), got {eccentricity}")

    m_raw = np.asarray(mean_anomaly, dtype=np.float64)
    if eccentricity == 0.0:
        return np.array(m_raw, dtype=np.float64, copy=True)

    # Wrap M to [-pi, pi] for globally convergent Newton-Raphson, then restore full cycles
    two_pi = 2.0 * math.pi
    cycles = np.floor((m_raw + math.pi) / two_pi)
    m_wrapped = m_raw - cycles * two_pi

    # Third-order series seed for moderate e; pi-side seed for very high eccentricity
    if eccentricity < 0.8:
        ecc_anom = (
            m_wrapped
            + eccentricity * np.sin(m_wrapped)
            + 0.5 * (eccentricity**2) * np.sin(2.0 * m_wrapped)
        )
    else:
        ecc_anom = np.where(m_wrapped >= 0.0, math.pi, -math.pi)

    for _ in range(max_iter):
        residual = ecc_anom - eccentricity * np.sin(ecc_anom) - m_wrapped
        deriv = 1.0 - eccentricity * np.cos(ecc_anom)
        step = residual / deriv
        ecc_anom = ecc_anom - step
        if float(np.max(np.abs(residual))) < tol:
            break

    return np.asarray(ecc_anom + cycles * two_pi, dtype=np.float64)


def compute_binary_roemer_delay(
    gps_times: NDArray[np.float64], orbital: OrbitalParameters
) -> NDArray[np.float64]:
    """
    Compute exact Keplerian binary orbital Rømer light-travel-time delay [seconds]:
    `dt_bin(t) = -a*sin(i) * [(cos E - e) * sin(omega) + sqrt(1 - e^2) * sin E * cos(omega)]`
    where `E` satisfies Kepler's equation `M = E - e * sin(E)`.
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

    Around each transient glitch centered at `t_g`:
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
    Compute interferometer beam-pattern functions `F+(t)` and `Fx(t)` following
    Jaranowski, Krolak & Schutz (1998), Phys. Rev. D 58, 063001.
    """
    t = np.asarray(gps_time, dtype=np.float64)
    lst_rad = EARTH_OMEGA_SIDEREAL * (t - GPS_J2000_OFFSET) + detector.longitude_rad
    ha = alpha_rad - lst_rad

    lat = detector.latitude_rad
    gam = detector.x_arm_azimuth_rad + math.pi / 4.0  # Arm-bisector orientation angle

    sin_2gam = math.sin(2.0 * gam)
    cos_2gam = math.cos(2.0 * gam)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_dec = math.sin(delta_rad)
    cos_dec = math.cos(delta_rad)

    sin_ha = np.sin(ha)
    cos_ha = np.cos(ha)
    sin_2ha = np.sin(2.0 * ha)
    cos_2ha = np.cos(2.0 * ha)

    # JKS (1998) Eqs. (12)-(13) sidereal quadrature basis functions a(t) and b(t)
    cos_2lat = math.cos(2.0 * lat)
    cos_2dec = math.cos(2.0 * delta_rad)
    sin_2lat = math.sin(2.0 * lat)
    sin_2dec = math.sin(2.0 * delta_rad)

    a_func = (
        (1.0 / 16.0) * sin_2gam * (3.0 - cos_2lat) * (3.0 - cos_2dec) * cos_2ha
        - 0.25 * cos_2gam * sin_lat * (3.0 - cos_2dec) * sin_2ha
        + 0.25 * sin_2gam * sin_2lat * sin_2dec * cos_ha
        - 0.5 * cos_2gam * cos_lat * sin_2dec * sin_ha
        + 0.75 * sin_2gam * (cos_lat**2) * (cos_dec**2)
    )
    b_func = (
        cos_2gam * sin_lat * sin_dec * cos_2ha
        + 0.25 * sin_2gam * (3.0 - cos_2lat) * sin_dec * sin_2ha
        + cos_2gam * cos_lat * cos_dec * cos_ha
        + 0.5 * sin_2gam * sin_2lat * cos_dec * sin_ha
    )

    # Rotate by wave polarization angle 2*psi
    cos_2psi = math.cos(2.0 * psi_rad)
    sin_2psi = math.sin(2.0 * psi_rad)
    f_plus = a_func * cos_2psi + b_func * sin_2psi
    f_cross = b_func * cos_2psi - a_func * sin_2psi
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
    modeling JKS98 interferometer sidereal beam patterns `F+(t), Fx(t)`, circular Earth
    orbital Rømer Doppler delay, pulsar spin-down, numerical Kepler-equation binary orbits,
    colored O4-scale Gaussian noise, and actual time-domain transient glitches excised with
    inverse-Tukey gating windows.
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
        Compute circular-orbit solar-system Rømer delay plus exact numerical Keplerian
        binary orbital Rømer light-travel-time delay [seconds].
        """
        orb_phase = EARTH_OMEGA_ORBITAL * (gps_times - GPS_J2000_OFFSET)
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
        df = 1.0 / float(tsft_sec)
        f_inst_epoch = pulsar.instantaneous_frequency(float(gps_epoch))
        f_lo = (f_inst_epoch - 0.5 * narrowband_hz) if min_freq_hz is None else min_freq_hz
        f_hi = (f_inst_epoch + 0.5 * narrowband_hz) if max_freq_hz is None else max_freq_hz

        start_bin = int(round(f_lo / df))
        end_bin = int(round(f_hi / df))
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
        envelope = 0.5 * amplitude_scale * (
            f_plus * pulsar.a_plus - 1j * f_cross * pulsar.a_cross
        )

        # Evaluate (f0 - f_het) * t_local separately from large epoch offsets to preserve
        # sub-microradian floating-point phase precision across multi-year baselines
        dt_epoch_ref = float(gps_epoch) - pulsar.ref_time_gps
        roemer = self._barycentric_time_delay(t_gps, pulsar)
        tau_total = dt_epoch_ref + t_local + roemer

        phi_het = (
            pulsar.phi0_rad
            + phase_offset_rad
            + 2.0
            * math.pi
            * (
                pulsar.f0_hz * (dt_epoch_ref + roemer)
                + (pulsar.f0_hz - f_het) * t_local
                + 0.5 * pulsar.f1dot_hz_per_s * (tau_total**2)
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
        bin_indices, freqs, _, z_baseband, dt, slice_offset, _ = (
            self._synthesize_baseband_signal(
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
        localized time-domain baseband transient glitches.

        In `UNGATED` mode, broadband transient glitches remain in `z_ungated(t)` before FFT,
        creating physical spectral leakage across narrowband SFT bins. In `GATED` mode, an
        actual smooth inverse-Tukey time-domain window `w_gate(t)` excises each glitch
        interval prior to FFT (`z_gated(t) = w_gate(t) * z_ungated(t)`). On clean epochs,
        `w_gate(t) == 1` identically so Ungated and Gated SFTs are bit-for-bit identical.
        """
        if not (0.0 <= glitch_rate <= 1.0):
            raise ValueError(f"glitch_rate must lie in [0, 1], got {glitch_rate}")
        if glitch_amplitude_sigma < 0.0:
            raise ValueError("glitch_amplitude_sigma must be >= 0")
        if glitch_duration_sec <= 0.0:
            raise ValueError("glitch_duration_sec must be > 0")

        det_seed_offset = 0 if detector is Detector.H1 else 10_000
        sched_rng = np.random.default_rng(seed + det_seed_offset)
        epoch_has_glitch = sched_rng.random(len(gps_epochs)) < glitch_rate

        # Pre-generate shared detector-level transient glitch schedules per epoch
        margin = max(12.0, 5.0 * glitch_duration_sec + gate_taper_sec + 2.0)
        glitches_by_epoch: dict[int, list[GlitchEvent]] = {}
        glitched_epoch_ids: list[int] = []
        for e_idx, gps in enumerate(gps_epochs):
            if epoch_has_glitch[e_idx] and glitch_amplitude_sigma > 0.0:
                glitched_epoch_ids.append(int(gps))
                n_bursts = int(sched_rng.integers(1, 3))
                events: list[GlitchEvent] = []
                for _ in range(n_bursts):
                    t_c = float(sched_rng.uniform(margin, float(tsft_sec) - margin))
                    sigma_t = float(
                        glitch_duration_sec * sched_rng.uniform(0.75, 1.35)
                    )
                    amp_s = float(
                        glitch_amplitude_sigma * sched_rng.uniform(0.7, 1.45)
                    )
                    f_off = float(
                        sched_rng.uniform(-0.35 * narrowband_hz, 0.35 * narrowband_hz)
                    )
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
                glitches_by_epoch[int(gps)] = events
            else:
                glitches_by_epoch[int(gps)] = []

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

            for gps in gps_epochs:
                g_int = int(gps)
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

                # Template SFT (exact noiseless matched-filter template)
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

                # True signal in baseband time domain (applying any injected calibration bias)
                if calibration_amp_bias == 0.0 and calibration_time_offset_us == 0.0:
                    z_true = z_tmpl
                else:
                    phase_fac = amp_scale * complex(math.cos(phase_bias), math.sin(phase_bias))
                    z_true = z_tmpl * phase_fac

                # Generate colored O4-scale complex Gaussian noise with exact SFT variance:
                # Re(N_k), Im(N_k) ~ Normal(0, 0.5 * sqrt(Tsft) * ASD(f_k))
                asd_full = model_o4_asd(full_fft_freqs)
                sigma_re_im_full = 0.5 * math.sqrt(float(tsft_sec)) * asd_full
                noise_fft = p_rng.normal(0.0, sigma_re_im_full) + 1j * p_rng.normal(
                    0.0, sigma_re_im_full
                )
                z_noise = np.fft.ifft(np.fft.ifftshift(noise_fft)) / dt

                events = glitches_by_epoch[g_int]
                if events:
                    # Time-domain baseband RMS scale for realistic transient burst injection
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
                    w_gate = build_inverse_tukey_gate(
                        t_local,
                        events,
                        taper_sec=gate_taper_sec,
                    )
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
                    # Clean epoch: w_gate(t) == 1 identically -> Ungated and Gated are identical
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
        """
        Synthesize paired `(real_sfts, template_sfts)` for a single `GatingMode` using the
        shared time-domain transient glitch & inverse-Tukey gating simulator.
        """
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
    Production IGWN template synthesizer backed by `lalpulsar`.

    - Isolated pulsars: synthesized directly in Python memory via `simulateCW.CWSimulator`.
    - Binary pulsars: synthesized via `lalpulsar_Makefakedata_v5` with full Keplerian/
      relativistic orbital modulation and loaded via `lalpulsar.LoadSFTs`.
    """

    def __init__(
        self,
        earth_ephemeris: str | Path,
        sun_ephemeris: str | Path,
        dt_wf_sec: float = 1.0,
    ) -> None:
        if dt_wf_sec <= 0.0:
            raise ValueError(f"dt_wf_sec must be > 0, got {dt_wf_sec}")
        self.earth_ephem = str(Path(earth_ephemeris).resolve())
        self.sun_ephem = str(Path(sun_ephemeris).resolve())
        self.dt_wf_sec = dt_wf_sec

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

        full_freq = int(f_hi + 1)
        df = 1.0 / float(tsft_sec)
        freq_grid = np.arange(0.0, float(full_freq), df, dtype=np.float64)

        for sft_obj, _, _ in sim.get_sfts(full_freq, tsft_sec, noise_sqrt_Sh=0.0):
            sft_len = len(sft_obj.data.data)
            if freq_grid.size > sft_len:
                freq_grid = freq_grid[:sft_len]
            min_idx = find_closest_bin_index(freq_grid, f_lo)
            max_idx = find_closest_bin_index(freq_grid, f_hi)
            raw = np.asarray(sft_obj.data.data[min_idx : max_idx + 1], dtype=np.complex128)
            bins = np.arange(min_idx, max_idx + 1, dtype=np.int64)
            return SFTBandSlice(
                gps_epoch=int(gps_epoch),
                tsft_sec=float(tsft_sec),
                bin_indices=bins,
                frequencies_hz=freq_grid[min_idx : max_idx + 1].copy(),
                fourier_data=raw,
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

        assert pulsar.orbital is not None
        band = max(f_hi - f_lo, 1.0 / tsft_sec)
        env = os.environ.copy()
        py_bin = os.path.dirname(sys.executable)
        env["PATH"] = py_bin + os.pathsep + env.get("PATH", "")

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
                "lalpulsar_Makefakedata_v5",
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
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(
                    f"lalpulsar_Makefakedata_v5 failed at GPS {gps_epoch}: {res.stderr.strip()}"
                )
            cat = lalpulsar.SFTdataFind(str(out_sft_dir / "*.sft"), None)
            loaded = lalpulsar.LoadSFTs(cat, -1, -1)
            sft = loaded.data[0]
            freqs = sft.f0 + np.arange(sft.data.length, dtype=np.float64) * sft.deltaF
            start_bin = int(round(sft.f0 / sft.deltaF))
            bins = np.arange(start_bin, start_bin + sft.data.length, dtype=np.int64)
            return SFTBandSlice(
                gps_epoch=int(gps_epoch),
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
    for pid, freq in enumerate(synthetic_freqs):
        asd_at_f = float(model_o4_asd(freq))
        h0 = float(asd_at_f * rng.uniform(0.32, 0.65))
        cosi = float(rng.uniform(-0.92, 0.92))
        f1dot = float(-(10.0 ** rng.uniform(-12.5, -9.8)))
        alpha = float(rng.uniform(0.0, 2.0 * math.pi))
        delta = float(math.asin(rng.uniform(-0.9, 0.9)))
        psi = float(rng.uniform(-math.pi / 4.0, math.pi / 4.0))
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))

        orbital: OrbitalParameters | None = None
        if pid in (10, 11):
            orbital = OrbitalParameters(
                period_sec=float(rng.uniform(4.5, 19.0) * 3600.0),
                asini_sec=float(rng.uniform(0.8, 4.2)),
                t_asc_gps=ref_gps + float(rng.uniform(1000.0, 50000.0)),
                eccentricity=0.0 if pid == 10 else 0.12,
                argp_rad=0.35 if pid == 11 else 0.0,
            )

        catalog.append(
            PulsarInjection.from_h0_cosi(
                pulsar_id=pid,
                f0_hz=freq,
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
    return sorted(catalog, key=lambda p: p.pulsar_id)
