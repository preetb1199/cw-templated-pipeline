"""
cw_templated: Coherent Frequency-Domain Templated Matched-Filter Pipeline
for Continuous-Wave Gravitational-Wave Signal Verification.
"""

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
)
from cw_templated.pipeline import (
    DayAuditRecord,
    DayAuditStatus,
    atomic_save_epoch_shard,
    audit_archive_day,
    backfill_day_templates,
    run_ensemble_analysis,
    safe_load_epoch_shard,
    slice_narrowband_spectrum,
)
from cw_templated.segments import SegmentIndex
from cw_templated.templates import (
    AnalyticCWSimulatorBackend,
    LALPulsarTemplateBackend,
    TemplateBackend,
    compute_antenna_patterns,
    generate_synthetic_o4_catalog,
    model_o4_asd,
)

__version__ = "1.0.0"

__all__ = [
    "AnalyticCWSimulatorBackend",
    "DayAuditRecord",
    "DayAuditStatus",
    "Detector",
    "EnsembleCalibrationSummary",
    "GatingMode",
    "LALPulsarTemplateBackend",
    "OrbitalParameters",
    "PathConfig",
    "PipelineConfig",
    "PulsarInjection",
    "PulsarRecoverySeries",
    "SFTBandSlice",
    "SFTConfig",
    "SegmentIndex",
    "TemplateBackend",
    "TemplatedMatchedFilter",
    "atomic_save_epoch_shard",
    "audit_archive_day",
    "backfill_day_templates",
    "compute_antenna_patterns",
    "find_spectral_support",
    "generate_synthetic_o4_catalog",
    "model_o4_asd",
    "run_ensemble_analysis",
    "safe_load_epoch_shard",
    "slice_narrowband_spectrum",
]
