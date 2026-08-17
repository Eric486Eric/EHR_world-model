# EHR-World

EHR-World is a structured hospital-trajectory model for longitudinal electronic
health records. It represents a hospital admission as a sequence of discrete
clinical events on real clinical time and jointly models event content, temporal
progression, stopping, and the admission's primary diagnosis.

The project uses structured data from MIMIC-IV and MIMIC-IV-ED. It does not use
note-module documents, radiology report text, or ED chief complaints. Small
result fields such as laboratory and microbiology comments are converted only
through frozen parsers into discrete result states.

## Architecture

```text
hospital-stay trajectory
  ├── fixed admission header
  │     sex, age, race, marital status, pre-admission BMI,
  │     calendar era, and admission hour
  ├── primary diagnoses from previous admissions
  └── current LAB / CHART / VITAL / TRIAGE / OUTPUT / MICRO events
                         │
                         ▼
             Qwen3.5 GatedDeltaNet backbone
               ├── event language-model head
               ├── 44-bin elapsed-time head
               ├── SAME / ADVANCE / STOP transition gate
               └── tied mean-pooled diagnosis representation
                         │
                         ▼
                frozen-backbone readouts
               ├── Head-Observed for real trajectories
               └── Head-Rollout for generated trajectories
```

Events recorded at the same timestamp form a clinical cluster. The transition
gate decides whether generation remains in the same cluster, advances to a later
time, or stops. Conditional on an advance decision, the time head predicts one
of 44 fixed real-time gap buckets.

The current admission's primary diagnosis is stored as an endpoint target but is
not generated as an autoregressive event. This prevents a generated diagnosis
from becoming evidence for itself and avoids a diagnosis-to-EOS shortcut.

Training has two stages:

1. **Stage 1 — clean teacher forcing:** learn observed event and time dynamics.
2. **Stage 2 — tail-50 two-view training:** combine a clean view with a view in
   which the final 50% of event and clock inputs are replaced by detached model
   predictions. This trains robustness to generated states without running a
   recursive rollout inside every optimization step.

After trajectory training, the backbone is frozen. Separate linear diagnosis
readouts are fitted for observed trajectories and generated trajectories because
their hidden-state distributions are different. See
[Architecture](docs/ARCHITECTURE.md) for implementation details.

## Dataset download

The extraction definition uses **MIMIC-IV v3.1** for the `hosp` and `icu`
modules and **MIMIC-IV-ED v2.2** for emergency-department data.

| Dataset | Official project page | Authenticated file directory | Documentation |
|---|---|---|---|
| MIMIC-IV v3.1 | [PhysioNet project page](https://physionet.org/content/mimiciv/3.1/) | [MIMIC-IV v3.1 files](https://physionet.org/files/mimiciv/3.1/) | [MIMIC-IV documentation](https://mimic.mit.edu/docs/IV/) |
| MIMIC-IV-ED v2.2 | [PhysioNet project page](https://physionet.org/content/mimic-iv-ed/2.2/) | [MIMIC-IV-ED v2.2 files](https://physionet.org/files/mimic-iv-ed/2.2/) | [ED module documentation](https://mimic.mit.edu/docs/IV/modules/ed/) |

The full releases require credentialed PhysioNet access, completion of the
required CITI Data or Specimens Only Research training, and acceptance of the
data-use agreement.
Public schema examples are available through the
[MIMIC-IV demo](https://physionet.org/content/mimic-iv-demo/2.2/) and
[MIMIC-IV-ED demo](https://physionet.org/content/mimic-iv-ed-demo/2.2/).

An authenticated download can be started with:

```bash
export PHYSIONET_USER=your_physionet_username

wget -r -N -c -np \
  --user "$PHYSIONET_USER" --ask-password \
  https://physionet.org/files/mimiciv/3.1/

wget -r -N -c -np \
  --user "$PHYSIONET_USER" --ask-password \
  https://physionet.org/files/mimic-iv-ed/2.2/
```

The source mapping assumes the following release layout:

```text
MIMIC_RAW/
├── mimiciv/3.1/
│   ├── hosp/
│   └── icu/
└── mimic-iv-ed/2.2/
    └── ed/
```

## MIMIC tables used

The tables below are the exact raw sources used to construct the admission
headers, trajectory events, time boundaries, diagnosis history, and endpoint
targets.

### MIMIC-IV `hosp` module

| Table | Fields used | Transformation and model role |
|---|---|---|
| `patients` | `subject_id`, `gender`, `anchor_age`, `anchor_year`, `anchor_year_group`, `dod` | Defines the patient identifier and fixed header fields. `anchor_age` and `anchor_year` establish the deidentified minute coordinate; `anchor_year_group` supplies the calendar-era bin. `dod` contributes terminal censoring information. |
| `admissions` | `subject_id`, `hadm_id`, `admittime`, `dischtime`, `deathtime`, `edregtime`, `discharge_location`, `hospital_expire_flag`, `race`, `marital_status` | Defines hospital-stay windows and hospital admission/end anchors. Race and marital status enter the fixed header. In-hospital death and the last known discharge determine terminal censoring. ED registration is retained for linkage audits, but an ED trajectory is attached only through a valid MIMIC-IV-ED `hadm_id` link. |
| `omr` | `subject_id`, `chartdate`, `result_name`, `result_value` | Supplies BMI for the fixed header. Only `BMI (kg/m2)` or `BMI` rows passing the registered plausibility range are considered. For each admission, the most recent value on or before the admission date is used; post-admission BMI is not moved backward into the header. |
| `diagnoses_icd` | `subject_id`, `hadm_id`, `seq_num`, `icd_code`, `icd_version` | Routes ICD-9/ICD-10 codes to the frozen PheCode vocabulary. The first routable diagnosis by `seq_num`, after excluding status and history-only codes, is the current admission's endpoint target. Selected primary diagnoses from earlier admissions become background context. Secondary diagnoses are not placed in the current measurement stream. |
| `labevents` | `subject_id`, `hadm_id`, `itemid`, `charttime`, `storetime`, `valuenum`, `value`, `comments`, `ref_range_lower`, `ref_range_upper` | Produces `LAB:*` tokens. Numeric results use registered clinical cut points or row-specific reference ranges. Urinalysis dipstick values are parsed from categorical text. Values reported as `<x` or `>x` are retained as censored numeric results instead of being discarded. `charttime` is the biological/result time; `storetime` is retained as the availability time when the available-time policy is used. |
| `microbiologyevents` | `subject_id`, `hadm_id`, `micro_specimen_id`, `chartdate`, `charttime`, `storedate`, `storetime`, `test_name`, `org_itemid`, `org_name`, `ab_name`, `interpretation`, `comments` | Produces typed `MICRO:*` result tokens, `MICRO_ORG:*` organism tokens, and registered resistance phenotypes such as MRSA, VRE, and ESBL. Rows are grouped by specimen and test. Canceled/redacted rows are removed by explicit rules. Result availability uses `storetime`/`storedate` in the available-time frame; the historical frame uses `charttime`, or `chartdate` at noon when time is absent. |

### MIMIC-IV `icu` module

| Table | Fields used | Transformation and model role |
|---|---|---|
| `icustays` | `subject_id`, `hadm_id`, `stay_id`, `intime`, `outtime` | Adds ICU admission and discharge anchors inside the enclosing hospital admission. ICU stays remain parts of one hospital-stay trajectory rather than separate training examples. |
| `chartevents` | `subject_id`, `hadm_id`, `stay_id`, `itemid`, `charttime`, `storetime`, `valuenum`, `value` | Produces selected `CHART:*` measurements, including vital signs, finger-stick glucose, temperature, pain, heart rhythm, and derived Glasgow Coma Scale. Weight item IDs are also collected to normalize urine output. Item IDs, valid ranges, and bins are frozen in `resources/vocab/bin_map_v9.json`. |
| `outputevents` | `subject_id`, `hadm_id`, `stay_id`, `itemid`, `charttime`, `storetime`, `value` | Produces `OUTPUT:*` tokens. Registered output item IDs are binned by value. Urine rows are combined at each timestamp, adjusted for irrigation when applicable, and converted to a weight- and elapsed-time-normalized urine-output state. |

### MIMIC-IV-ED `ed` module

| Table | Fields used | Transformation and model role |
|---|---|---|
| `edstays` | `subject_id`, `hadm_id`, `stay_id`, `intime`, `outtime`, `disposition` | Links an ED encounter to a hospital admission using `hadm_id` and adds ED arrival/departure boundaries. The ED `intime` becomes the admission trajectory start only when the explicit link is valid and does not overlap the patient's previous admission. |
| `triage` | `subject_id`, `stay_id`, `temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain`, `acuity` | Produces `TRIAGE:*` tokens. The table has no event timestamp, so measurements are anchored to the linked `edstays.intime`. Numeric vital signs and ESI acuity are binned; pain is parsed separately. `chiefcomplaint` is not used. |
| `vitalsign` | `subject_id`, `stay_id`, `charttime`, `temperature`, `heartrate`, `resprate`, `o2sat`, `sbp`, `dbp`, `pain`, `rhythm` | Produces timestamped `VITAL:*` tokens. Temperature is unit-normalized before binning; pain and rhythm use registered categorical parsers. |

### Tables parsed by the legacy source extractor but filtered from the default frame

These tables are documented separately because reading a raw table is not the
same as exposing its events to the model.

| Table | Fields used by the legacy extractor | Intermediate namespace | Default-frame treatment |
|---|---|---|---|
| ICU `inputevents` | `subject_id`, `stay_id`, `itemid`, `starttime`, `endtime`, `rate`, `rateuom` | Vasopressor identities and derived norepinephrine-equivalent states under `VASO:*` | Removed before measurement-only training. |
| ICU `procedureevents` | `subject_id`, `itemid`, `starttime` | Procedure-presence events under `PROC:*` | Removed before measurement-only training. |
| HOSP `prescriptions` | `subject_id`, `drug`, `starttime` | Loop-diuretic order starts under `DIURETIC:*` | Removed before measurement-only training. These are prescription records, not proof of administration. |
| ED `diagnosis` | `subject_id`, `stay_id`, `icd_code`, `icd_version` | ED diagnosis tokens under `EDDX:*`, timestamped at ED departure | Removed before measurement-only training; the endpoint target comes from HOSP `diagnoses_icd`. |

The resulting default trajectory retains structured `LAB`, `CHART`, `VITAL`,
`TRIAGE`, `OUTPUT`, `MICRO`, `MICRO_ORG`, `MICRO_RESIST`, and stay-boundary
events. The `STATUS`, `EDDX`, `VASO`, `PROC`, and `DIURETIC` namespaces are
filtered. Microbiology is retained because it is a structured result family,
not a diagnostic procedure order.

## Data processing

### 1. Define non-overlapping hospital stays

One `hadm_id` is one trajectory. Admissions with missing or reversed time
boundaries are rejected. Nested or overlapping admissions for the same patient
are resolved deterministically, and records after a documented in-hospital
death are excluded from later-stay construction. ED data are joined through
`hadm_id`; time proximity is never used as a substitute for the relational key.

### 2. Construct leakage-safe admission context

Each trajectory begins with fixed header tokens for sex, age, race, marital
status, pre-admission BMI, calendar era, and admission hour. Earlier admissions
contribute only their selected primary diagnosis. Information established at
the end of the current admission is not moved to the beginning of that same
admission.

### 3. Normalize and discretize structured events

Raw item IDs are mapped through the frozen vocabulary and bin specification in
`resources/vocab/`. Processing includes:

- explicit physiological validity ranges;
- clinical cut points or row-specific low/normal/high reference-range bins;
- categorical parsing for urinalysis, pain, rhythm, and microbiology;
- unit normalization where registered by the extraction definition;
- deduplication of identical patient/time/token events;
- deterministic serialization of simultaneous events.

Missing measurements are absence of an event unless a registered parser emits
an explicit missing or unassessable state. They are never silently converted to
a normal value.

### 4. Preserve biological time and clinical availability time

The canonical event contract stores two timestamps:

| Field | Meaning |
|---|---|
| `event_time_min` | biological measurement, collection, or event time |
| `available_time_min` | earliest time at which the structured result was available for use |

Two data configurations are intentionally separate:

- `configs/data/mimiciv_stay_v9.yaml` reproduces the historical
  `legacy_event_time` definition. Some result-bearing events, especially
  microbiology, can appear at collection/chart time.
- `configs/data/mimiciv_stay_available.yaml` uses
  `max(event_time_min, available_time_min)` and is the recommended definition
  for new experiments involving result prediction or diagnostic evidence.

Changing this policy changes the dataset, not only the model configuration.

### 5. Build the canonical stay and event files

After raw-table extraction, normalize the data into two sorted CSV or CSV.GZ
files.

`stays.csv.gz`:

| Column | Meaning |
|---|---|
| `stay_uid` | integer trajectory identifier, normally derived from `hadm_id` |
| `subject_id` | patient identifier used for split isolation |
| `primary_token` | selected current primary-diagnosis token ID |
| `n_header` | number of fixed background rows protected during truncation |
| `tail_cens` | terminal time state: 0 exact, 1 interval-censored, 2 right-censored |
| `tail_gap_min` | registered terminal interval or lower-bound gap |
| `split` | optional explicit split; it must match the deterministic patient hash |

`events.csv.gz`:

| Column | Meaning |
|---|---|
| `stay_uid`, `subject_id` | trajectory and patient identifiers |
| `event_time_min` | biological/event time in a consistent minute coordinate |
| `available_time_min` | earliest clinically available time |
| `token_id` | ID from `labels_v9_stay.csv` |
| `fg_mask` | 0 for header/history, 1 for the current admission |
| `ord_key` | deterministic semantic order within a timestamp |

The canonical event file already contains header rows, history-section markers,
the current primary target, and `EOS_STAY`. The packer sorts rows by
`(clinical_time, ord_key, token_id)`.

### 6. Pack and validate the eight-column frame

```bash
python -m ehr_world.data.pack_frame \
  --stays normalized/stays.csv.gz \
  --events normalized/events.csv.gz \
  --output-dir "$EHR_WORLD_DATA/frame_available_stay" \
  --vocab resources/vocab/labels_v9_stay.csv \
  --time-policy available_time

python -m ehr_world.data.validate_frame \
  "$EHR_WORLD_DATA/frame_available_stay"
```

The packed `frame_stay.npy` has eight `int32` columns:

```text
subject_id, t_minute, token_id, dt_bucket,
cens, cluster_first, fg_mask, ord_key
```

`stay_index.npz` stores each stay's contiguous row range, primary target,
foreground boundary, patient split, and fixed-header length. Validation checks
time monotonicity, token range, row spans, cluster flags, primary/EOS placement,
and patient-level split isolation.

Train, validation, and test are split 90/5/5 by a deterministic hash of
`subject_id`. All admissions belonging to one patient therefore remain in the
same split. The model samples hospital stays during training; uncertainty
intervals should aggregate by stay and bootstrap by patient.

See [Data pipeline](docs/DATA_PIPELINE.md) for the canonical file contract and
validation invariants.

## Installation

Python 3.12, PyTorch 2.7 or later, and `transformers` 5.13.x are recommended.

```bash
git clone <repository-url>
cd EHR_world
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Configure local storage without modifying source files:

```bash
export EHR_WORLD_DATA=/secure/derived/ehr-world
export EHR_WORLD_MODELS=/secure/models
export EHR_WORLD_RUNS=/scratch/ehr-world-runs
export EHR_WORLD_EMB=/secure/derived/ehr-world/embeddings
```

## Model-size configuration

Model dimensions are read from the selected Qwen3.5 configuration; hidden size,
layer count, and projection dimensions are not hard-coded. Included model
configurations are:

| Size | Configuration |
|---:|---|
| 0.8B | `configs/models/qwen3_5_0_8b.yaml` |
| 2B | `configs/models/qwen3_5_2b.yaml` |
| 4B | `configs/models/qwen3_5_4b.yaml` |
| 7B | `configs/models/qwen3_5_7b.yaml` |
| 9B | `configs/models/qwen3_5_9b.yaml` |

Select the model size per run by changing `--model-config`:

```bash
python -m ehr_world.cli.train \
  --model-config configs/models/qwen3_5_7b.yaml \
  --data-config configs/data/mimiciv_stay_available.yaml \
  --recipe configs/training/stage1_clean.yaml \
  --dry-run
```

A compatible custom local model path can be supplied without creating another
configuration file:

```bash
python -m ehr_world.cli.train \
  --model-config configs/models/qwen3_5_7b.yaml \
  --data-config configs/data/mimiciv_stay_available.yaml \
  --recipe configs/training/stage1_clean.yaml \
  --set model.name_or_path=/secure/models/custom-qwen3.5-7b \
  --set model.semantic_embedding=/secure/derived/ehr-world/embeddings/embed_init_stay_7B.pt \
  --dry-run
```

Changing the backbone size requires a matching semantic initialization and a
new training/evaluation run; metrics are not transferable between sizes.

## Semantic initialization

Generate semantic token embeddings separately for every backbone hidden size.
Vocabulary IDs are append-only and must never be reordered after training.

```bash
python -m ehr_world.data.semantic_init \
  --model "$EHR_WORLD_MODELS/Qwen3.5-4B-Base" \
  --vocab "$EHR_WORLD_DATA/frame_available_stay/labels_v9_stay.csv" \
  --output "$EHR_WORLD_EMB/embed_init_stay_4B.pt"

python -m ehr_world.data.semantic_init \
  --model "$EHR_WORLD_MODELS/Qwen3.5-7B-Base" \
  --vocab "$EHR_WORLD_DATA/frame_available_stay/labels_v9_stay.csv" \
  --output "$EHR_WORLD_EMB/embed_init_stay_7B.pt"
```

## Training

Inspect the fully resolved configuration before allocating GPUs:

```bash
python -m ehr_world.cli.train \
  --model-config configs/models/qwen3_5_4b.yaml \
  --data-config configs/data/mimiciv_stay_available.yaml \
  --recipe configs/training/stage1_clean.yaml \
  --dry-run
```

Run Stage 1 with `torchrun` through the supplied launcher:

```bash
bash scripts/train_stage1.sh \
  configs/models/qwen3_5_4b.yaml \
  configs/data/mimiciv_stay_available.yaml
```

Stage 2 loads selected Stage-1 model weights but initializes a fresh optimizer
and scheduler:

```bash
bash scripts/train_stage2.sh \
  "$EHR_WORLD_RUNS/stage1_selected.pt" \
  configs/models/qwen3_5_4b.yaml \
  configs/data/mimiciv_stay_available.yaml
```

The configured Stage-1 schedule is 16,000 steps with 800 warm-up steps. Stage 2
uses 7,000 local steps, a 350-step warm restart, and a tail-50 two-view objective.
Step selection must be repeated when the model size, frame, or vocabulary
changes. See [Reproducibility](docs/REPRODUCIBILITY.md).

## Diagnosis readouts and evaluation

After world-model training, freeze the generator and fit domain-matched
diagnosis readouts:

```bash
python -m ehr_world.evaluation.fit_readouts --help
python -m ehr_world.evaluation.free_generation --help
python -m ehr_world.evaluation.diagnosis --help
```

Evaluation should report diagnosis probability/rank, event quality, temporal
reach, SAME/ADVANCE/STOP behavior, and physical trajectory duration. Disease
eligibility rules must be fixed before model scores are inspected. See
[Evaluation](docs/EVALUATION.md) and [Results](docs/RESULTS.md).

## Repository layout

```text
EHR_world/
├── configs/
│   ├── data/                 # historical and available-time definitions
│   ├── models/               # 0.8B, 2B, 4B, 7B, and 9B configurations
│   └── training/             # Stage 1 and Stage 2 recipes
├── docs/                     # architecture, data, evaluation, and reproducibility
├── resources/                # vocabulary, clinical bins, and time buckets
├── scripts/                  # torchrun launchers
├── src/ehr_world/
│   ├── data/                 # canonical frame packer, validator, and loader
│   ├── model/                # Qwen/GDN model, time/gate heads, diagnosis readout
│   ├── training/             # distributed trainer
│   ├── evaluation/           # generation and diagnosis evaluation
│   └── cli/                  # configuration-driven entry points
└── tests/                    # unit and smoke tests using synthetic rows
```

## Scope

EHR-World models observational clinical trajectories. Its action or event
predictions must not be interpreted as optimal treatment recommendations or
causal treatment effects. Any change to the vocabulary, time policy, cohort,
model scale, or disease-eligibility definition requires a new validation.

## License

The source code is released under Apache-2.0. MIMIC-IV, MIMIC-IV-ED, and Qwen
are governed by their respective licenses and data-use terms.
