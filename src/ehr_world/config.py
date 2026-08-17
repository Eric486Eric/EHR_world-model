"""Portable defaults used by the validated implementation.

All paths may be overridden with environment variables. No project-specific
absolute path is embedded in the public package.
"""

from __future__ import annotations

import os
from pathlib import Path


def _path_env(name: str, default: Path) -> str:
    return str(Path(os.environ.get(name, default)).expanduser().resolve())


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = _path_env("EHR_WORLD_DATA", REPO_ROOT / "data")
MODELS_DIR = _path_env("EHR_WORLD_MODELS", REPO_ROOT / "models")
RUNS_DIR = _path_env("EHR_WORLD_RUNS", REPO_ROOT / "runs")
STAY_DIR = _path_env("EHR_WORLD_STAY", Path(DATA_DIR) / "frame_v9_stay2")
EMB_DIR = _path_env("EHR_WORLD_EMB", Path(STAY_DIR))

FRAME = os.environ.get("EHR_WORLD_FRAME", str(Path(STAY_DIR) / "frame_stay.npy"))
FRAME_META = os.environ.get("EHR_WORLD_FRAME_META", str(Path(STAY_DIR) / "frame_meta.json"))
LABELS = os.environ.get("EHR_WORLD_VOCAB", str(Path(STAY_DIR) / "labels_v9_stay.csv"))

# The stay loader derives actual sizes from the data artifacts. These values
# only serve utilities imported before a frame has been opened.
N_VOCAB = int(os.environ.get("EHR_WORLD_N_VOCAB", "3434"))
N_DT_BUCKETS = int(os.environ.get("EHR_WORLD_N_DT_BUCKETS", "44"))
N_DX = int(os.environ.get("EHR_WORLD_N_DX", "1660"))
USE_DX = False
MODEL_SIZE = os.environ.get("EHR_WORLD_MODEL_SIZE", "4B")

TAU_MINUTES = 60.0
DT_UNIT = 1.0
DT_FORM = "native"
ALOG_INIT = "none"
ROPE_ON_T = True
ROPE_THETA_T = 1e8
BLOCK = 4096
LAMBDA_DT = 0.25
LAMBDA_DX = 0.5
