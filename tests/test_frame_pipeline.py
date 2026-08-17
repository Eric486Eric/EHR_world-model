import csv

import numpy as np

from ehr_world.data.contracts import C_FIRST, C_ORD, C_T, C_TOK, ORD_EOS
from ehr_world.data.pack_frame import build_frame
from ehr_world.data.validate_frame import validate_frame


def _write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_vocab(path):
    rows = [
        (0, "PADDING", "SPECIAL"),
        (1, "EOS_STAY", "SPECIAL"),
        (2, "SEX:F", "DEMOGRAPHIC"),
        (3, "SEC_PREV_DX", "SPECIAL"),
        (4, "LAB:TEST:normal", "MEASUREMENT"),
        (5, "PHECODE:001", "DIAG"),
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "token_id", "event_name", "event_type", "code_system",
            "raw_code", "display_name", "ignore_loss"))
        writer.writeheader()
        for token_id, name, kind in rows:
            writer.writerow({"token_id": token_id, "event_name": name,
                             "event_type": kind, "code_system": "",
                             "raw_code": "", "display_name": name,
                             "ignore_loss": 0})


def test_pack_and_validate_available_time_frame(tmp_path):
    stays = tmp_path / "stays.csv"
    events = tmp_path / "events.csv"
    out = tmp_path / "frame"
    _write_csv(stays, [{"stay_uid": 101, "subject_id": 17,
                        "primary_token": 5, "n_header": 2,
                        "tail_cens": 2, "tail_gap_min": 0}])
    _write_csv(events, [
        {"stay_uid": 101, "subject_id": 17, "event_time_min": 0,
         "available_time_min": 0, "token_id": 2, "fg_mask": 0, "ord_key": 0},
        {"stay_uid": 101, "subject_id": 17, "event_time_min": 0,
         "available_time_min": 0, "token_id": 3, "fg_mask": 0, "ord_key": 7},
        # Availability, not collection, determines the clinical sequence time.
        {"stay_uid": 101, "subject_id": 17, "event_time_min": 10,
         "available_time_min": 15, "token_id": 4, "fg_mask": 1, "ord_key": 13},
        {"stay_uid": 101, "subject_id": 17, "event_time_min": 20,
         "available_time_min": 20, "token_id": 5, "fg_mask": 1, "ord_key": 14},
        {"stay_uid": 101, "subject_id": 17, "event_time_min": 20,
         "available_time_min": 20, "token_id": 1, "fg_mask": 1, "ord_key": 15},
    ])
    meta = build_frame(stays, events, out)
    _write_vocab(out / "labels_v9_stay.csv")
    report = validate_frame(out)

    frame = np.load(out / "frame_stay.npy")
    assert meta["clinical_time_policy"] == "available_time"
    assert frame[frame[:, C_TOK] == 4, C_T].item() == 15
    assert frame[-1, C_ORD] == ORD_EOS
    assert frame[:, C_FIRST].tolist() == [1, 0, 1, 1, 0]
    assert report["status"] == "ok"
    assert report["n_stays"] == 1


def test_default_validator_rejects_legacy_time_policy(tmp_path):
    stays = tmp_path / "stays.csv"
    events = tmp_path / "events.csv"
    out = tmp_path / "frame"
    _write_csv(stays, [{"stay_uid": 1, "subject_id": 1,
                        "primary_token": 5, "n_header": 1}])
    _write_csv(events, [
        {"stay_uid": 1, "subject_id": 1, "event_time_min": 0,
         "available_time_min": 0, "token_id": 2, "fg_mask": 0, "ord_key": 0},
        {"stay_uid": 1, "subject_id": 1, "event_time_min": 1,
         "available_time_min": 1, "token_id": 5, "fg_mask": 1, "ord_key": 14},
        {"stay_uid": 1, "subject_id": 1, "event_time_min": 1,
         "available_time_min": 1, "token_id": 1, "fg_mask": 1, "ord_key": 15},
    ])
    build_frame(stays, events, out, time_policy="legacy_event_time")
    _write_vocab(out / "labels_v9_stay.csv")
    try:
        validate_frame(out)
    except ValueError as error:
        assert "clinical_time_policy=available_time" in str(error)
    else:
        raise AssertionError("legacy time policy was accepted without an opt-in")
    assert validate_frame(out, require_available_time=False)["status"] == "ok"
