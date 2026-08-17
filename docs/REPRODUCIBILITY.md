# Reproducibility protocol

## Scope

The reference claim covers one-stay trajectories, the historical
`frame_v9_stay2` definition, and a Qwen3.5-4B backbone. Other model YAML files
are convenience configurations and require a complete new evaluation.

No checkpoint is included. Reproduction starts from a separately obtained
compatible base backbone and produces local artifacts under `runs/`.

## Immutable training details

- Stage 1: 16,000 configured steps, 800-step warm-up, validation every 500,
  patience 6, token budget 6,144, block 4,096.
- Select the Stage-1 model by validation total. In the reference run this was
  step 11,000; do not simply configure 11,000 steps with automatic warm-up,
  because that changes the schedule.
- Stage 2: load model weights only; do not restore optimizer or scheduler.
- Stage 2 creates a fresh AdamW, uses 350 warm-up steps, 7,000 local updates,
  token budget 4,096, and tail-50 two-view training.
- The 44 duration rows migrate unchanged into the Stage-2 45-row head. The STOP
  row is freshly initialized and is not copied from EOS or a duration bucket.
- Clean/corrupted view losses are averaged, not summed.
- Tail replacement uses detached greedy predictions, corrupts both events and
  time, excludes STOP from time decoding, and retains original gold targets.

The exact public arguments are in `configs/training/` and the frozen conceptual
specification is `ehr_world.spec.BEST_SPEC`.

## Model-size changes

Choose another YAML without editing source:

```bash
python -m ehr_world.cli.train \
  --model-config configs/models/qwen3_5_7b.yaml \
  --data-config configs/data/mimiciv_stay_v9.yaml \
  --recipe configs/training/stage1_clean.yaml \
  --dry-run
```

For a custom local directory, override it directly:

```bash
... --set model.name_or_path=/secure/models/my-qwen3.5-7b
```

Every size needs a vocabulary-aligned semantic tensor whose second dimension
equals that backbone's hidden size. Generate it with:

```bash
python -m ehr_world.data.semantic_init \
  --model /secure/models/Qwen3.5-7B-Base \
  --vocab data/frame_v9_stay2/labels_v9_stay.csv \
  --output data/frame_v9_stay2/embed_init_stay_7B.pt
```

Changing size changes memory, batch feasibility, initialization geometry, and
possibly optimization. Repeat validation selection, n=3,000 free rollout, and
patient-cluster bootstrap; do not label it equivalent to the validated 4B run.

## Evaluation boundaries

Use the same test stays, read fraction, cut rule, generation RNG, time RNG,
candidate diagnosis set, and checkpoint step for paired comparisons. Report at
least:

- diagnosis Top-1/5/10, NLL, rank and calibration;
- BLEU-1, ROUGE-1/L and event-modality distance;
- STOP rate and max-length truncation;
- generated/reference token-length ratio;
- generated/reference physical-time-span ratio;
- patient-cluster paired bootstrap confidence intervals.

Diagnosis gains do not replace trajectory guardrails. Models that achieve a
higher diagnosis score by stopping early or generating a much shorter stay are
not accepted as better world models.
