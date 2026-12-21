"""Frozen dataset contract constants for OpenNeuro ds007056 v1.1.1 (VisualOddball)."""

from __future__ import annotations

SAMPLE_RATE_HZ: float = 500.0
POWERLINE_HZ: float = 60.0

# Exact 29 EEG channel order from ds007056 *_channels.tsv.
EEG_CHANNELS: tuple[str, ...] = (
    "FP1",
    "Fz",
    "F3",
    "F7",
    "FC3",
    "C3",
    "C5",
    "TP9",
    "CPz",
    "Pz",
    "P3",
    "P7",
    "PO3",
    "PO7",
    "O1",
    "Oz",
    "FP2",
    "F4",
    "F8",
    "FC4",
    "Cz",
    "C4",
    "C6",
    "TP10",
    "P4",
    "P8",
    "PO4",
    "PO8",
    "O2",
)

# Exact 3 EOG channels from ds007056 *_channels.tsv (excluded from CAR and EEG-only models).
EOG_CHANNELS: tuple[str, ...] = (
    "HEOG R",
    "HEOG L",
    "VEOG L",
)

ALL_CHANNELS: tuple[str, ...] = EEG_CHANNELS + EOG_CHANNELS
EEG_INDICES: tuple[int, ...] = tuple(range(len(EEG_CHANNELS)))
EOG_INDICES: tuple[int, ...] = tuple(range(len(EEG_CHANNELS), len(ALL_CHANNELS)))

# Midline / parietal-occipital ROIs preserving P300 spatial topography.
ROI_CHANNELS: tuple[str, ...] = ("Pz", "CPz", "Cz", "Fz", "Oz")

# Stimulus event codes from task-VisualOddball_events.json.
RARE_TARGET_CODES: frozenset[str] = frozenset({"11", "22", "33", "44", "55"})
FREQUENT_NONTARGET_CODES: frozenset[str] = frozenset(
    {
        "12", "13", "14", "15",
        "21", "23", "24", "25",
        "31", "32", "34", "35",
        "41", "42", "43", "45",
        "51", "52", "53", "54",
    }
)
IGNORED_EVENT_CODES: frozenset[str] = frozenset({"boundary", "201", "202", "1", "221"})

EVENT_CODE_TO_LABEL: dict[str, int] = {
    **{code: 1 for code in RARE_TARGET_CODES},
    **{code: 0 for code in FREQUENT_NONTARGET_CODES},
}

# Anti-leakage contract: none of these columns may ever enter a decoder feature matrix.
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "subject",
        "task",
        "run",
        "trial_index",
        "onset_sec",
        "duration_sec",
        "sample",
        "isi_sec",
        "event_code",
        "label",
        "label_binary",
    }
)
