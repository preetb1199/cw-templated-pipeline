"""
cw_templated: Coherent Frequency-Domain Templated Matched-Filter Pipeline
for Continuous-Wave Gravitational-Wave Signal Verification.
"""

from cw_templated.benchmarks import format_benchmark_markdown, run_benchmark_suite
from cw_templated.config import PathConfig, PipelineConfig, SFTConfig
from cw_templated.matched_filter import TemplatedMatchedFilter, find_spectral_support
from cw_templated.models import (
    Detector,
    EnsembleCalibrationSummary,
    GatingMode,
    OrbitalParameters,
    PulsarInjection,
    PulsarRecoverySeries,
    SFTBandSlice,
    load_pulsar_catalog,
    save_pulsar_catalog_json,
    wrap_phase_rad,
)
from cw_templated.pipeline import (
    DayAuditRecord,
    DayAuditStatus,
    atomic_save_epoch_shard,
    audit_archive_day,
    audit_archive_directory,
    backfill_day_templates,
    backfill_missing_templates_from_real_shards,
    load_and_analyze_archive,
    run_ensemble_analysis,
    safe_load_epoch_shard,
    slice_narrowband_spectrum,
)
from cw_templated.segments import SegmentIndex
from cw_templated.templates import (
    AnalyticCWSimulatorBackend,
    GlitchEvent,
    LALPulsarTemplateBackend,
    PairedSimulationResult,
    TemplateBackend,
    build_inverse_tukey_gate,
    compute_antenna_patterns,
    compute_binary_roemer_delay,
    generate_synthetic_o4_catalog,
    model_o4_asd,
    solve_kepler_equation,
)

__version__ = "1.1.0"

__all__ = [
    "AnalyticCWSimulatorBackend",
    "DayAuditRecord",
    "DayAuditStatus",
    "Detector",
    "EnsembleCalibrationSummary",
    "GatingMode",
    "GlitchEvent",
    "LALPulsarTemplateBackend",
    "OrbitalParameters",
    "PairedSimulationResult",
    "PathConfig",
    "PipelineConfig",
    "PulsarInjection",
    "PulsarRecoverySeries",
    "SFTBandSlice",
    "SFTConfig",
    "SegmentIndex",
    "TemplateBackend",
    "TemplatedMatchedFilter",
    "__version__",
    "atomic_save_epoch_shard",
    "audit_archive_day",
    "audit_archive_directory",
    "backfill_day_templates",
    "backfill_missing_templates_from_real_shards",
    "build_inverse_tukey_gate",
    "compute_antenna_patterns",
    "compute_binary_roemer_delay",
    "find_spectral_support",
    "format_benchmark_markdown",
    "generate_synthetic_o4_catalog",
    "load_and_analyze_archive",
    "load_pulsar_catalog",
    "model_o4_asd",
    "run_benchmark_suite",
    "run_ensemble_analysis",
    "safe_load_epoch_shard",
    "save_pulsar_catalog_json",
    "slice_narrowband_spectrum",
    "solve_kepler_equation",
    "wrap_phase_rad",
]
