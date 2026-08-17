"""Pack canonical stay/event CSV files into the validated eight-column frame.

This command deliberately starts *after* site-specific extraction. It never
downloads MIMIC-IV and never writes raw text into the model frame. See
``docs/DATA_PIPELINE.md`` for the canonical input schema and table mappings.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np

from .contracts import (C_CENS, C_DT, C_FG, C_FIRST, C_ORD, C_SID, C_T,
                        C_TOK, DT_EDGES_MIN, FRAME_COLUMNS,
                        ORD_CURRENT_PRIMARY, ORD_EOS, SPLIT_TO_ID,
                        bucket_gaps, split_id)


def _open_text(path: os.PathLike):
    path = str(path)
    return gzip.open(path, "rt", newline="") if path.endswith(".gz") \
        else open(path, "r", newline="", encoding="utf-8")


def _int(row: Mapping[str, str], key: str, default=None) -> int:
    value = row.get(key, "")
    if value in (None, ""):
        if default is None:
            raise ValueError("missing integer field %s in %r" % (key, row))
        return int(default)
    return int(value)


def _read_stays(path: os.PathLike) -> List[dict]:
    with _open_text(path) as handle:
        rows = list(csv.DictReader(handle))
    required = {"stay_uid", "subject_id", "primary_token", "n_header"}
    if not rows:
        raise ValueError("stays table is empty")
    missing = required - set(rows[0])
    if missing:
        raise ValueError("stays table missing columns: %s" % sorted(missing))
    seen = set()
    for row in rows:
        uid = _int(row, "stay_uid")
        if uid in seen:
            raise ValueError("duplicate stay_uid %d" % uid)
        seen.add(uid)
    return rows


def _event_groups(path: os.PathLike) -> Iterator[Tuple[int, List[dict]]]:
    """Yield contiguous stay groups and reject non-contiguous duplicate groups."""
    with _open_text(path) as handle:
        reader = csv.DictReader(handle)
        required = {"stay_uid", "subject_id", "event_time_min", "token_id",
                    "fg_mask", "ord_key"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("events table missing columns: %s" %
                             sorted(required - set(reader.fieldnames or ())))
        current, group, completed = None, [], set()
        for row in reader:
            uid = _int(row, "stay_uid")
            if current is None:
                current = uid
            if uid != current:
                if uid in completed:
                    raise ValueError("events for stay_uid %d are not contiguous" % uid)
                completed.add(current)
                yield current, group
                current, group = uid, []
            group.append(row)
        if current is not None:
            yield current, group


def _clinical_time(row: Mapping[str, str], policy: str) -> int:
    event_time = _int(row, "event_time_min")
    if policy == "legacy_event_time":
        return event_time
    available = row.get("available_time_min", "")
    if available in (None, ""):
        raise ValueError(
            "available_time_min is required by the default clinical-time policy")
    # A result cannot be clinically consumed before the biological event.
    return max(event_time, int(available))


def _pack_one(stay: Mapping[str, str], events: Sequence[Mapping[str, str]],
              policy: str, dt_edges: np.ndarray) -> np.ndarray:
    uid, sid = _int(stay, "stay_uid"), _int(stay, "subject_id")
    if not events:
        raise ValueError("stay_uid %d has no events" % uid)
    rows = []
    for source in events:
        if _int(source, "subject_id") != sid:
            raise ValueError("stay_uid %d mixes subject_ids" % uid)
        rows.append((_clinical_time(source, policy), _int(source, "token_id"),
                     _int(source, "fg_mask"), _int(source, "ord_key")))
    rows.sort(key=lambda value: (value[0], value[3], value[1]))
    out = np.zeros((len(rows), len(FRAME_COLUMNS)), dtype=np.int32)
    out[:, C_SID] = sid
    out[:, C_T] = [value[0] for value in rows]
    out[:, C_TOK] = [value[1] for value in rows]
    out[:, C_FG] = [value[2] for value in rows]
    out[:, C_ORD] = [value[3] for value in rows]

    times = out[:, C_T].astype(np.int64)
    first = np.r_[True, times[1:] != times[:-1]]
    out[:, C_FIRST] = first.astype(np.int32)
    starts = np.flatnonzero(first)
    cluster_times = times[starts]
    next_times = np.r_[cluster_times[1:], cluster_times[-1]]
    cluster_gaps = next_times - cluster_times
    cluster_bucket = bucket_gaps(cluster_gaps, dt_edges)
    cluster_id = np.cumsum(first) - 1
    out[:, C_DT] = cluster_bucket[cluster_id]

    # All observed internal gaps are exact. The final cluster uses the stay's
    # registered censoring state and optional lower-bound/interval gap.
    out[:, C_CENS] = 0
    tail = times == times[-1]
    tail_cens = _int(stay, "tail_cens", 2)
    tail_gap = _int(stay, "tail_gap_min", 0)
    if tail_cens not in (0, 1, 2) or tail_gap < 0:
        raise ValueError("invalid tail censoring for stay_uid %d" % uid)
    out[tail, C_CENS] = tail_cens
    out[tail, C_DT] = bucket_gaps([tail_gap], dt_edges)[0]

    primary = _int(stay, "primary_token")
    p = np.flatnonzero((out[:, C_TOK] == primary) &
                       (out[:, C_ORD] == ORD_CURRENT_PRIMARY))
    if len(p) != 1:
        raise ValueError("stay_uid %d must contain one current primary token" % uid)
    eos = np.flatnonzero(out[:, C_ORD] == ORD_EOS)
    if len(eos) != 1 or eos[0] != len(out) - 1:
        raise ValueError("stay_uid %d must end in exactly one ord_key=15 EOS" % uid)
    fg = out[:, C_FG]
    if (not set(np.unique(fg)).issubset({0, 1}) or
            (len(fg) > 1 and bool((np.diff(fg) < 0).any()))):
        raise ValueError("stay_uid %d fg_mask must be a single 0->1 transition" % uid)
    return out


def build_frame(stays_path: os.PathLike, events_path: os.PathLike,
                output_dir: os.PathLike, *,
                time_policy: str = "available_time",
                dt_edges: np.ndarray = DT_EDGES_MIN,
                vocab_path: os.PathLike | None = None) -> dict:
    stays = _read_stays(stays_path)
    stay_by_uid = {_int(row, "stay_uid"): row for row in stays}
    source_vocab, n_vocab = None, None
    if vocab_path is not None:
        source_vocab = Path(vocab_path).expanduser().resolve()
        if not source_vocab.is_file():
            raise FileNotFoundError("vocabulary is missing: %s" % source_vocab)
        with source_vocab.open(newline="", encoding="utf-8") as handle:
            vocab_ids = sorted(int(row["token_id"]) for row in csv.DictReader(handle))
        if not vocab_ids or vocab_ids != list(range(max(vocab_ids) + 1)):
            raise ValueError("vocabulary ids must be contiguous")
        n_vocab = len(vocab_ids)
        bad_primary = [_int(row, "primary_token") for row in stays
                       if not 0 <= _int(row, "primary_token") < n_vocab]
        if bad_primary:
            raise ValueError("primary token outside vocabulary: %s" % bad_primary[:8])
    # Pass 1 retains only one integer per stay. Loading all event dictionaries
    # would require hundreds of GB on the full cohort.
    group_ids, group_lengths = [], []
    for uid, rows in _event_groups(events_path):
        if n_vocab is not None:
            bad = [_int(row, "token_id") for row in rows
                   if not 0 <= _int(row, "token_id") < n_vocab]
            if bad:
                raise ValueError("event token outside vocabulary: %s" % bad[:8])
        group_ids.append(uid)
        group_lengths.append(len(rows))
    if set(group_ids) != set(stay_by_uid):
        raise ValueError("stay/event uid mismatch: missing_events=%s extra_events=%s" %
                         (sorted(set(stay_by_uid) - set(group_ids))[:8],
                          sorted(set(group_ids) - set(stay_by_uid))[:8]))
    total = sum(group_lengths)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_path = output_dir / "frame_stay.npy"
    frame = np.lib.format.open_memmap(frame_path, mode="w+", dtype=np.int32,
                                      shape=(total, len(FRAME_COLUMNS)))

    counters = Counter(_int(row, "subject_id") for row in stays)
    index: Dict[str, list] = {key: [] for key in (
        "stay_uid", "subject_id", "row_start", "row_end", "seq_len",
        "cur_start", "primary_pos", "primary_token", "n_header",
        "n_stays_of_pat", "split",
    )}
    cursor = 0
    # Pass 2 packs one stay at a time directly into the memory-mapped frame.
    seen_groups = 0
    for uid, rows in _event_groups(events_path):
        values = _pack_one(stay_by_uid[uid], rows, time_policy, dt_edges)
        stay = stay_by_uid[uid]
        end = cursor + len(values)
        frame[cursor:end] = values
        sid = _int(stay, "subject_id")
        raw_split = stay.get("split", "")
        if raw_split in SPLIT_TO_ID:
            split = SPLIT_TO_ID[raw_split]
        elif raw_split not in (None, ""):
            split = int(raw_split)
        else:
            split = split_id(sid)
        if split != split_id(sid):
            raise ValueError("stay_uid %d split disagrees with subject hash" % uid)
        fg = values[:, C_FG]
        primary = _int(stay, "primary_token")
        p = np.flatnonzero((values[:, C_TOK] == primary) &
                           (values[:, C_ORD] == ORD_CURRENT_PRIMARY))[0]
        first_fg = np.flatnonzero(fg == 1)
        for key, value in {
            "stay_uid": uid, "subject_id": sid, "row_start": cursor,
            "row_end": end, "seq_len": len(values),
            "cur_start": int(first_fg[0]) if len(first_fg) else -1,
            "primary_pos": int(p), "primary_token": primary,
            "n_header": _int(stay, "n_header"),
            "n_stays_of_pat": counters[sid], "split": split,
        }.items():
            index[key].append(value)
        cursor = end
        seen_groups += 1
    if seen_groups != len(group_ids) or cursor != total:
        raise RuntimeError("events changed between the two packing passes")
    frame.flush()
    arrays = {key: np.asarray(value, dtype=np.int64) for key, value in index.items()}
    np.savez_compressed(output_dir / "stay_index.npz",
                        cols=np.asarray(sorted(arrays)), **arrays)
    meta = {
        "schema": "ehr_world_stay_frame_v1",
        "frame_columns": list(FRAME_COLUMNS),
        "n_rows": total,
        "n_stays": len(group_ids),
        "n_patients": len(counters),
        "n_dt_buckets": len(dt_edges) + 1,
        "dt_edges_min": [float(value) for value in dt_edges],
        "clinical_time_policy": time_policy,
        "legacy_reproduction": time_policy == "legacy_event_time",
    }
    (output_dir / "frame_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if source_vocab is not None:
        shutil.copyfile(source_vocab, output_dir / "labels_v9_stay.csv")
    return meta


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stays", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--vocab", default="",
                        help="optional vocabulary copied beside the packed frame")
    parser.add_argument("--time-policy", default="available_time",
                        choices=("available_time", "legacy_event_time"))
    args = parser.parse_args(argv)
    print(json.dumps(build_frame(args.stays, args.events, args.output_dir,
                                 time_policy=args.time_policy,
                                 vocab_path=(args.vocab or None)),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
