# Data use and processing

## Access and redistribution

This project was developed with credentialed MIMIC-IV data. Obtain access from
PhysioNet, complete the required training/data-use agreement, and comply with
the current MIMIC license. This repository contains no patient rows, raw notes,
derived patient trajectories, model checkpoints, or trained weights.

The checked-in vocabulary and bin specifications are non-patient-level model
metadata. Do not commit anything generated under `data/`, `models/`, or `runs/`.

## Source releases and tables

The reference extraction used MIMIC-IV v3.1 and MIMIC-IV-ED v2.2. Relevant
sources include:

| Domain | Tables | Use |
|---|---|---|
| Demographics/stays | `patients`, `admissions`, `transfers`, `icustays`, `edstays` | patient/stay boundaries, headers, censoring |
| Bedside measurements | `chartevents`, ED `triage`/`vitalsign` | vital signs and ICU measurements |
| Laboratory | `labevents` | binned structured laboratory values |
| Microbiology | `microbiologyevents` | test state, final result, organism |
| Output | `outputevents` | urine/output measurements |
| Diagnosis | `diagnoses_icd` | prior-history context and one primary target |

Free-text notes are not used. The validated measurement-only frame excludes the
`STATUS`, `EDDX`, `VASO`, `PROC`, and `DIURETIC` namespaces. MICRO is retained as
a measurement/result family. Only one current primary diagnosis is kept as a
supervised endpoint; prior admissions contribute diagnosis history as context.

## Two time policies

There are two deliberately separate modes:

1. `legacy_event_time` reproduces the historical `frame_v9_stay2` benchmark.
   It inherits a known limitation: some result events, especially MICRO, can be
   positioned by specimen/chart time rather than the time the result became
   clinically available.
2. `available_time` is the default for new scientific experiments. A result is
   placed at `max(event_time, available_time)`; for labs this normally means a
   store/validation time, while specimen collection and pending states remain
   separate earlier events.

Do not compare a newly built available-time frame to the published v9 numbers
as if only the model changed. The time policy changes the data definition.

## Canonical extraction contract

Raw MIMIC parsing is site/release specific. Normalize it into two sorted CSV or
CSV.GZ files before packing. The public boundary is explicit so no protected
raw paths or SQL engine assumptions are hidden in the model code.

`stays.csv.gz` requires:

| Column | Meaning |
|---|---|
| `stay_uid` | integer trajectory id, normally `hadm_id` |
| `subject_id` | patient id; all stays share one split |
| `primary_token` | token id of the selected current primary diagnosis |
| `n_header` | number of fixed header/background rows preserved on truncation |
| `tail_cens` | optional: 0 exact, 1 interval, 2 right-censored (default 2) |
| `tail_gap_min` | optional non-negative terminal lower-bound/interval gap |
| `split` | optional; if supplied it must match the deterministic subject hash |

`events.csv.gz` must be grouped contiguously by `stay_uid` and requires:

| Column | Meaning |
|---|---|
| `stay_uid`, `subject_id` | identifiers |
| `event_time_min` | biological/collection time in an internally consistent minute coordinate |
| `available_time_min` | earliest time the result was available to the clinician |
| `token_id` | id from `labels_v9_stay.csv` |
| `fg_mask` | 0 for fixed header/history, 1 for the current stay |
| `ord_key` | deterministic within-timestamp semantic order |

The canonical table already contains header, history-section markers, current
primary target, and `EOS_STAY`. Within a stay, the packer sorts by
`(clinical_time, ord_key, token_id)`; the loader may shuffle ties sharing both
time and `ord_key` during training.

The validated ordering is:

```text
0..6  fixed demographics/admission header
7     SEC_PREV_DX
8..10 prior-stay anchor/free/primary
11    SEC_ED
12    current-stay anchors
13    current-stay measurements
14    current primary diagnosis target
15    EOS_STAY
```

## Packing and validation

For recommended new experiments:

```bash
python -m ehr_world.data.pack_frame \
  --stays normalized/stays.csv.gz \
  --events normalized/events.csv.gz \
  --output-dir data/frame_available_stay \
  --vocab resources/vocab/labels_v9_stay.csv \
  --time-policy available_time
python -m ehr_world.data.validate_frame data/frame_available_stay
```

For an exact historical time-policy reconstruction, replace the final option
with `--time-policy legacy_event_time` and validate with
`--allow-legacy-event-time`.

The output frame is `(N, 8)` int32:

```text
subject_id, t_minute, token_id, dt_bucket,
cens, cluster_first, fg_mask, ord_key
```

The companion `stay_index.npz` stores contiguous row spans, patient-level
split, primary target, fixed-header length, and stays per patient. The validator
checks token range, split leakage, row spans, time monotonicity, cluster flags,
primary/EOS placement, and absence of action namespaces.

## Split and statistical unit

The split is the deterministic subject hash implemented in
`ehr_world.data.contracts.split_id`: 90% train, 5% validation, 5% test. All
admissions of a patient are in one split. A trajectory and training sampling
unit is one hospital stay. For uncertainty intervals, aggregate effects at the
stay level but bootstrap clusters by patient so repeat admissions do not create
artificially narrow intervals.

## Vocabulary and bins

`resources/vocab/labels_v9_stay.csv` fixes token ids; ids are append-only for
future revisions. `bin_map_v9.json` records measurement routing and clinical
bins. Never reorder existing ids after training. If a vocabulary changes,
rebuild the frame and regenerate a semantic initialization for every backbone
hidden size.
