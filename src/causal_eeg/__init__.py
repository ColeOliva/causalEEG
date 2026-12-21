"""Real-time, strictly causal P300 EEG decoding engine."""

from .causal_filter import CausalPreprocessor, FilterConfig, FilterChunkResult
from .constants import (
    ALL_CHANNELS,
    EEG_CHANNELS,
    EOG_CHANNELS,
    EVENT_CODE_TO_LABEL,
    FORBIDDEN_FEATURE_COLUMNS,
    FREQUENT_NONTARGET_CODES,
    RARE_TARGET_CODES,
    ROI_CHANNELS,
)

__all__ = [
    "ALL_CHANNELS",
    "CausalPreprocessor",
    "EEG_CHANNELS",
    "EOG_CHANNELS",
    "EVENT_CODE_TO_LABEL",
    "FORBIDDEN_FEATURE_COLUMNS",
    "FREQUENT_NONTARGET_CODES",
    "FilterChunkResult",
    "FilterConfig",
    "RARE_TARGET_CODES",
    "ROI_CHANNELS",
]
