# Scientific Background & Provenance

## Continuous-Wave Hardware Injections in LIGO O4

Continuous gravitational waves (CWs) from rapidly spinning, non-axisymmetric galactic neutron stars are expected to be quasi-monochromatic signals with strain amplitudes orders of magnitude below instantaneous interferometer noise. Detecting them requires coherent or semi-coherent integration over months to years, maintaining accurate phase tracking across up to $\sim 10^{11}$ signal cycles while accounting for intrinsic spin-down, Earth's sidereal rotation, solar-system barycentric orbital Doppler shifts, and binary orbital motion.

To validate detector calibration, absolute timing fidelity, data-cleaning procedures (such as glitch gating), and end-to-end CW search pipelines during Advanced LIGO's **O4 observing run**, simulated continuous-wave waveforms (**hardware injections**) are physically actuated into the LIGO Hanford (`H1`) and LIGO Livingston (`L1`) interferometers by modulating the positions of the test-mass mirrors. During O4, an ensemble of **18 simulated CW pulsars** spanning roughly $12\text{--}2991\,\text{Hz}$ (both isolated spinning-down neutron stars and binary systems) was continuously monitored.

## Associated Publication

This software implements the **Templated Matched-Filter Method** developed and analyzed in:

> Preet Baxi, Jessica Leviton, Eilam Morag, Matthew Pitkin, and Keith Riles,  
> *"Monitoring of continuous-wave hardware injections in LIGO interferometers during the O4 observing run"*,  
> *Classical and Quantum Gravity* **43** (13), 135019 (2026).  
> DOI: [10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb) | Preprint: [arXiv:2601.09918](https://arxiv.org/abs/2601.09918)

## Clear Separation of Four Software & Research Layers

To preserve scientific integrity and release boundaries, this repository explicitly distinguishes four separate layers:

1. **Original Operational O4 Analysis Pipeline (Caltech/IGWN Clusters):**
   - Daily automated cron workflows and full-run backfill scripts operating on proprietary LIGO `H1`/`L1` `Ungated` and `Gated` 1800-second SFT archives, official O4 hardware-injection configuration files, daily `CWINJ` active segment lists, and JPL DE405 ephemerides (`lalpulsar.simulateCW` and `lalpulsar_Makefakedata_v5`).
   - Operational cluster paths, internal web directories, and LIGO strain/injection datasets are **not** included in this public repository.

2. **Publicly Released Implementation of the Templated Method (`cw_templated`):**
   - The core scientific algorithms authored by Preet Baxi—adaptive 99%-power spectral support, complex frequency-domain matched filtering, off-source sliding-sideband noise estimation, inverse-variance weighted coherent quadrature combination, amplitude/phase/timing uncertainty propagation, coalesced active-segment indexing, resumable shard auditing/backfill, and publication visualization/reporting—consolidated into a clean, typed, portable Python package.

3. **Standalone Synthetic Demonstration Backend (`AnalyticCWSimulatorBackend`):**
   - A self-contained, NumPy-only physics-based simulator enabling anyone without cluster access, LALSuite, or proprietary data to reproduce the methodology end-to-end on a laptop.
   - Models JKS98 sidereal antenna patterns, circular Earth barycentric Rømer delay, pulsar spin-down, numerical Kepler-equation binary Rømer delay, analytic O4-scale colored Gaussian noise, and time-domain transient burst glitches excised via smooth inverse-Tukey gating windows.
   - All results produced by this backend are **100% synthetic** and explicitly labeled as such.

4. **External Scientific Software & Comparison Methods:**
   - The published O4 monitoring paper compares three distinct monitoring methods:
     1. **Templated Matched-Filter Method** (implemented in this repository; led by Preet Baxi),
     2. **Frequentist $\mathcal{F}$-statistic Evaluation** (marginalizing over amplitude, phase, and orientation — an external comparison method, *not* implemented here), and
     3. **Bayesian Parameter Reconstruction** (joint source parameter estimation and noise characterization, e.g., via `CWInPy` — an external comparison method led by collaborators, *not* implemented here).
   - Operational IGWN execution relies on the external **LALSuite** (`lalpulsar`) library when `LALPulsarTemplateBackend` is selected.
