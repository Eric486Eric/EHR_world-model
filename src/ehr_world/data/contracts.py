"""Stable data constants shared by frame construction and validation."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


FRAME_COLUMNS = (
    "subject_id", "t_minute", "token_id", "dt_bucket",
    "cens", "cluster_first", "fg_mask", "ord_key",
)
C_SID, C_T, C_TOK, C_DT, C_CENS, C_FIRST, C_FG, C_ORD = range(8)

SPLIT_TO_ID = {"train": 0, "val": 1, "test": 2}
ID_TO_SPLIT = {value: key for key, value in SPLIT_TO_ID.items()}

ORD_CURRENT_PRIMARY = 14
ORD_EOS = 15

# The validated clinical-prior bucket edges (minutes). There are 43 edges and
# therefore 44 real-time buckets; Stage 2 appends STOP as a separate class.
DT_EDGES_MIN = np.asarray([
    1, 2, 3, 5, 8, 12, 15, 20, 30, 45,
    60, 90, 120, 180, 240, 360, 480, 720, 1080,
    1440, 2160, 2880, 4320, 5760, 7200, 10080, 14400,
    20160, 30240, 43200, 64800, 86400, 129600, 172800,
    259200, 388800, 525600, 788400, 1051200, 1576800,
    2628000, 3679200, 5256000,
], dtype=np.float64)


def split_id(subject_id: int) -> int:
    """Deterministic 90/5/5 split; all stays of a patient stay together."""
    value = (int(subject_id) * 2654435761) % 100
    if value < 5:
        return SPLIT_TO_ID["test"]
    if value < 10:
        return SPLIT_TO_ID["val"]
    return SPLIT_TO_ID["train"]


def bucket_gaps(gaps: Sequence[int] | np.ndarray,
                edges: Iterable[float] = DT_EDGES_MIN) -> np.ndarray:
    values = np.asarray(gaps, dtype=np.int64)
    if bool((values < 0).any()):
        raise ValueError("time gaps must be non-negative")
    return np.searchsorted(np.asarray(tuple(edges), dtype=np.float64),
                           values, side="right").astype(np.int32)
