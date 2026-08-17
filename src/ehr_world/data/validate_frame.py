"""Validate frame/index/vocabulary invariants before expensive training."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .contracts import (C_DT, C_FG, C_FIRST, C_ORD, C_SID, C_T, C_TOK,
                        FRAME_COLUMNS, ORD_CURRENT_PRIMARY, ORD_EOS,
                        split_id)


def validate_frame(frame_dir, *, require_available_time: bool = True) -> dict:
    root = Path(frame_dir)
    paths = {name: root / name for name in
             ("frame_stay.npy", "stay_index.npz", "labels_v9_stay.csv",
              "frame_meta.json")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("missing frame artifacts: %s" % missing)
    frame = np.load(paths["frame_stay.npy"], mmap_mode="r")
    if frame.ndim != 2 or frame.shape[1] != len(FRAME_COLUMNS) or frame.dtype != np.int32:
        raise ValueError("frame must be int32 (N,8), got %s %s" %
                         (frame.shape, frame.dtype))
    with paths["labels_v9_stay.csv"].open(newline="") as handle:
        vocab = list(csv.DictReader(handle))
    ids = sorted(int(row["token_id"]) for row in vocab)
    if ids != list(range(len(ids))):
        raise ValueError("vocabulary token ids must be contiguous")
    namespaces = {int(row["token_id"]): row["event_name"].split(":", 1)[0]
                  for row in vocab}
    if int(frame[:, C_TOK].max()) >= len(ids) or int(frame[:, C_TOK].min()) < 0:
        raise ValueError("frame contains token ids outside the vocabulary")

    z = np.load(paths["stay_index.npz"], allow_pickle=False)
    index = {str(key): z[str(key)] for key in z["cols"]}
    needed = {"stay_uid", "subject_id", "row_start", "row_end", "seq_len",
              "primary_token", "n_header", "n_stays_of_pat", "split"}
    if not needed.issubset(index):
        raise ValueError("index missing columns: %s" % sorted(needed - set(index)))
    n = len(index["stay_uid"])
    if any(len(value) != n for value in index.values()):
        raise ValueError("index columns have inconsistent lengths")
    if index["row_start"][0] != 0 or index["row_end"][-1] != len(frame):
        raise ValueError("index does not cover the frame exactly")
    if not np.array_equal(index["row_start"][1:], index["row_end"][:-1]):
        raise ValueError("index row spans are not contiguous")
    if not np.array_equal(index["row_end"] - index["row_start"], index["seq_len"]):
        raise ValueError("index seq_len disagrees with row spans")

    action_namespaces = {"VASO", "PROC", "DIURETIC", "ACTION"}
    is_action = np.asarray([namespaces[token_id] in action_namespaces
                            for token_id in range(len(ids))], dtype=bool)
    action_count = 0
    for i in range(n):
        start, end = int(index["row_start"][i]), int(index["row_end"][i])
        segment = np.asarray(frame[start:end])
        sid = int(index["subject_id"][i])
        if bool((segment[:, C_SID] != sid).any()):
            raise ValueError("stay %d mixes subject ids" % i)
        if bool((np.diff(segment[:, C_T]) < 0).any()):
            raise ValueError("stay %d has decreasing clinical time" % i)
        expected_first = np.r_[1, (segment[1:, C_T] != segment[:-1, C_T]).astype(int)]
        if not np.array_equal(segment[:, C_FIRST], expected_first):
            raise ValueError("stay %d cluster_first is inconsistent" % i)
        if int(index["split"][i]) != split_id(sid):
            raise ValueError("stay %d violates patient-level split" % i)
        primary = int(index["primary_token"][i])
        primary_hits = ((segment[:, C_TOK] == primary) &
                        (segment[:, C_ORD] == ORD_CURRENT_PRIMARY)).sum()
        if primary_hits != 1:
            raise ValueError("stay %d does not have one current primary target" % i)
        if (segment[:, C_ORD] == ORD_EOS).sum() != 1 or segment[-1, C_ORD] != ORD_EOS:
            raise ValueError("stay %d EOS contract failed" % i)
        action_count += int(is_action[segment[:, C_TOK]].sum())
        if bool((segment[:, C_DT] < 0).any()):
            raise ValueError("stay %d has negative dt bucket" % i)
        if not set(np.unique(segment[:, C_FG])).issubset({0, 1}):
            raise ValueError("stay %d fg_mask is not binary" % i)
    if action_count:
        raise ValueError("measurement-only frame contains %d action tokens" % action_count)

    meta = json.loads(paths["frame_meta.json"].read_text())
    if require_available_time and meta.get("clinical_time_policy") != "available_time":
        raise ValueError("recommended runs require clinical_time_policy=available_time")
    if int(meta["n_dt_buckets"]) != int(frame[:, C_DT].max()) + 1:
        # Empty high buckets are valid. Only reject values beyond declared support.
        if int(frame[:, C_DT].max()) >= int(meta["n_dt_buckets"]):
            raise ValueError("frame dt buckets exceed metadata support")
    return {
        "status": "ok",
        "frame_dir": str(root.resolve()),
        "n_rows": int(len(frame)),
        "n_stays": int(n),
        "n_patients": int(len(np.unique(index["subject_id"]))),
        "n_vocab": int(len(ids)),
        "n_dt_buckets": int(meta["n_dt_buckets"]),
        "clinical_time_policy": meta.get("clinical_time_policy"),
        "action_tokens": int(action_count),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame_dir")
    parser.add_argument("--allow-legacy-event-time", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(validate_frame(
        args.frame_dir, require_available_time=not args.allow_legacy_event_time),
        ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
