"""Real-time, strictly causal P300 EEG decoding engine."""

from .causal_filter import CausalPreprocessor, FilterChunkResult, FilterConfig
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
from .epoch_buffer import Epoch, EpochRingBuffer, StreamEvent
from .replay import BidsStreamReader, StreamChunk

__all__ = [
    "ALL_CHANNELS",
    "EEG_CHANNELS",
    "EOG_CHANNELS",
    "EVENT_CODE_TO_LABEL",
    "FORBIDDEN_FEATURE_COLUMNS",
    "FREQUENT_NONTARGET_CODES",
    "RARE_TARGET_CODES",
    "ROI_CHANNELS",
    "BidsStreamReader",
    "CausalPreprocessor",
    "Epoch",
    "EpochRingBuffer",
    "FilterChunkResult",
    "FilterConfig",
    "StreamChunk",
    "StreamEvent",
]
