"""
Pluggable Continuous-Wave Signal Template Synthesis Backends.

Provides two interchangeable implementations of `TemplateBackend`:
1. `AnalyticCWSimulatorBackend`: Pure-NumPy physics-based CW SFT synthesizer modeling
   interferometer sidereal antenna-pattern modulation `F+(t), Fx(t)`, Earth orbital
   Doppler shifts, pulsar spin-down, binary Keplerian Rømer modulation, O4-scale
   noise ASD, and transient glitch gating — runnable anywhere without LALSuite.
2. `LALPulsarTemplateBackend`: Production IGWN adapter wrapping `lalpulsar.simulateCW`
   for isolated pulsars and `lalpulsar_Makefakedata_v5` for binary pulsars.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from bisect import bisect_left
from collections.abc import Sequence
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
EARTH_ORBITAL_V_OVER_C = 9.936e-5  # Dimensionless orbital speed v_earth / c
OBLIQUITY_RAD = math.radians(23.4392911)  # J2000 ecliptic obliquity [rad]
GPS_J2000_OFFSET = 630763213.0  # GPS timestamp corresponding to J2000.0 epoch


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
    idx = bisect_left(frequencies, target_freq)
    if idx <= 0:
        return 0
    if idx >= n:
        return n - 1
    smaller = float(frequencies[idx - 1])
    bigger = float(frequencies[idx])
    return idx if (bigger - target_freq) < (target_freq - smaller) else (idx - 1)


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
    return 3.2e-24 * np.sqrt(seismic + thermal + quantum + 1.0)


class AnalyticCWSimulatorBackend:
    """
    Dependency-free coherent Continuous-Wave SFT synthesizer & synthetic dataset generator.

    Synthesizes SFTs via exact heterodyned time-domain phase integration + FFT at 8 Hz
    complex baseband sampling (modeling interferometer sidereal beam patterns `F+(t), Fx(t)`,
    Earth barycentric Rømer Doppler delay, pulsar spin-down, and binary Keplerian orbits).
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
        """Compute solar-system + binary orbital Rømer light-travel-time delay [seconds]."""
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
            orb = pulsar.orbital
            omega_b = 2.0 * math.pi / orb.period_sec
            mean_anom = omega_b * (gps_times - orb.t_asc_gps)
            ecc_anom = mean_anom + orb.eccentricity * np.sin(mean_anom)
            delay = delay - orb.asini_sec * (
                np.sin(ecc_anom + orb.argp_rad)
                - orb.eccentricity * math.sin(orb.argp_rad)
            )
        return delay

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
        """Synthesize a phase-coherent narrowband CW SFT via exact heterodyned baseband FFT."""
        df = 1.0 / float(tsft_sec)
        f_inst_epoch = pulsar.instantaneous_frequency(float(gps_epoch))
        f_lo = (f_inst_epoch - 0.5 * narrowband_hz) if min_freq_hz is None else min_freq_hz
        f_hi = (f_inst_epoch + 0.5 * narrowband_hz) if max_freq_hz is None else max_freq_hz

        start_bin = int(round(f_lo / df))
        end_bin = int(round(f_hi / df))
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

        z_baseband = envelope * np.exp(1j * phi_het)
        fft_shifted = np.fft.fftshift(np.fft.fft(z_baseband)) * dt
        fft_bins = center_bin + np.arange(-(n_samples // 2), n_samples // 2, dtype=np.int64)

        offset = int(start_bin - fft_bins[0])
        fourier_data = fft_shifted[offset : offset + bin_indices.size]

        return SFTBandSlice(
            gps_epoch=int(gps_epoch),
            tsft_sec=float(tsft_sec),
            bin_indices=bin_indices,
            frequencies_hz=freqs,
            fourier_data=fourier_data.astype(np.complex128),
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
        glitch_rate: float = 0.08,
        glitch_snr_boost: float = 6.5,
        gated_duty_loss: float = 0.025,
        seed: int = 42,
    ) -> dict[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]]:
        """
        Synthesize realistic paired `(real_sfts, template_sfts)` across a pulsar catalog.

        Models colored O4-scale Gaussian SFT noise plus transient broadband glitches in
        `UNGATED` mode vs. inverse-Tukey glitch-excised `GATED` mode.
        """
        rng = np.random.default_rng(seed + (0 if detector is Detector.H1 else 10_000))
        epoch_has_glitch = rng.random(len(gps_epochs)) < glitch_rate

        dataset: dict[int, tuple[dict[int, SFTBandSlice], dict[int, SFTBandSlice]]] = {}
        for pulsar in pulsars:
            real_dict: dict[int, SFTBandSlice] = {}
            tmpl_dict: dict[int, SFTBandSlice] = {}
            phase_bias = 2.0 * math.pi * pulsar.f0_hz * (calibration_time_offset_us * 1e-6)
            amp_scale = 1.0 + calibration_amp_bias
            # Inverse-Tukey time-domain gating zeroes tiny windows around transient glitches
            gating_loss = (1.0 - gated_duty_loss) if gating_mode is GatingMode.GATED else 1.0

            p_rng = np.random.default_rng(
                seed * 1009 + pulsar.pulsar_id * 97 + (1 if detector is Detector.H1 else 2)
            )

            for e_idx, gps in enumerate(gps_epochs):
                tmpl = self.synthesize_sft(
                    pulsar,
                    detector,
                    gps,
                    tsft_sec=tsft_sec,
                    narrowband_hz=narrowband_hz,
                )
                true_signal = self.synthesize_sft(
                    pulsar,
                    detector,
                    gps,
                    tsft_sec=tsft_sec,
                    min_freq_hz=float(tmpl.frequencies_hz[0]),
                    max_freq_hz=float(tmpl.frequencies_hz[-1]),
                    amplitude_scale=amp_scale * gating_loss,
                    phase_offset_rad=phase_bias,
                )

                # Map one-sided ASD sqrt(S_h) -> Re/Im DFT std: 0.5 * sqrt(Tsft) * ASD
                asd = model_o4_asd(tmpl.frequencies_hz)
                sigma_re_im = 0.5 * math.sqrt(float(tsft_sec)) * asd
                if gating_mode is GatingMode.UNGATED and epoch_has_glitch[e_idx]:
                    sigma_re_im = sigma_re_im * glitch_snr_boost

                noise = p_rng.normal(0.0, sigma_re_im) + 1j * p_rng.normal(0.0, sigma_re_im)
                real_slice = SFTBandSlice(
                    gps_epoch=int(gps),
                    tsft_sec=float(tsft_sec),
                    bin_indices=tmpl.bin_indices,
                    frequencies_hz=tmpl.frequencies_hz,
                    fourier_data=(true_signal.fourier_data + noise).astype(np.complex128),
                )
                real_dict[int(gps)] = real_slice
                tmpl_dict[int(gps)] = tmpl

            dataset[pulsar.pulsar_id] = (real_dict, tmpl_dict)
        return dataset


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
        freq_grid = np.arange(0.0, float(full_freq), df)

        for sft_obj, _, _ in sim.get_sfts(full_freq, tsft_sec, noise_sqrt_Sh=0.0):
            min_idx = int(np.abs(freq_grid - f_lo).argmin())
            max_idx = int(np.abs(freq_grid - f_hi).argmin())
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
    `[18.5 Hz, 910.5 Hz]` (10 isolated spinning-down pulsars + 2 binary systems)
    for testing, benchmarking, and visual demonstrations.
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
                eccentricity=0.0 if pid == 10 else 0.04,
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
