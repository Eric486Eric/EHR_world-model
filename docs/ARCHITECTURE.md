# Architecture

## Validated foundation

The reference system treats one hospital admission as one trajectory:

```text
structured event tokens + real elapsed minutes
                    │
                    ▼
       Qwen3.5 GatedDeltaNet text body
          ├─ event LM head
          ├─ 44-bin time head
          ├─ SAME / ADVANCE / STOP transition gate
          └─ tied mean-pooled diagnosis head (1,660 candidates)
                    │
                    ▼
  frozen backbone + domain-matched linear readout
       ├─ Head-Observed for real EHR trajectories
       └─ Head-Rollout for generated trajectories
```

The completed benchmark uses the 4B backbone. The implementation derives hidden
dimensions and layer counts from the supplied Qwen3.5 config, so 0.8B, 2B, 7B,
9B, or a compatible custom scale can be selected with a model YAML. This is an
engineering compatibility statement: only the 4B configuration has the full
held-out evaluation reported in this repository.

## Time

Read-side time and write-side time are distinct:

- Attention RoPE uses real wall-clock minutes at the current token.
- The GatedDeltaNet decay remains native; adding a second explicit clock to the
  recurrent gate did not improve the matched experiment.
- The time head predicts one of 44 clinically fixed gap buckets.
- Stage 2 adds a separate STOP logit. STOP is not a 45th duration bucket.

`cluster_first` identifies the first event at a timestamp. The baseline frame
stores each row's gap to the next distinct timestamp; Stage 2 reconstructs the
next-token SAME/ADVANCE target and the terminal STOP target.

## Why diagnosis is outside the AR stream

Putting the primary diagnosis immediately before an EOS token creates the
shortcut `diagnosis -> EOS`, and a generated diagnosis can then become evidence
for itself. The foundation therefore removes the current primary diagnosis and
EOS from autonomous event generation. Diagnosis is supervised through a tied,
mean-pooled readout; stopping is handled by the transition gate.

Mean pooling was retained because it matched more complex attention variants
while remaining simpler and stable. It is not claimed to be invariant to
repeated measurements.

## Stage 1 and Stage 2

Stage 1 uses clean teacher forcing. Its configured run is 16,000 steps with an
800-step warm-up; the validation-selected model in the completed experiment was
step 11,000.

Stage 2 starts from the selected Stage-1 **weights only**, creates a fresh
AdamW/scheduler, warms up for 350 local steps, and trains 7,000 steps. It uses a
two-view objective:

1. a clean teacher-forced pass;
2. a second pass in which the continuous tail 50% of event and clock inputs is
   replaced by detached predictions from the clean pass;
3. the two complete losses are averaged.

This is parallel mixed-prefix corruption, not recursive free rollout. The cut
is in retained token coordinates and may split a timestamp cluster; that detail
is kept for benchmark reproduction.

## Endpoint diagnosis

After world-model training, freeze the generator, backbone, and pooling. Fit
two linear readouts on the same candidate order:

- Head-Observed on hidden states from observed trajectories;
- Head-Rollout on hidden states from generated trajectories.

Routing is explicit from data provenance. The heads do not vote and no learned
router guesses whether a trajectory is observed or generated.

## Excluded research branches

Action-v10, Action-Slot/Edge JEPA, occurrence-only critical-evidence weighting,
and other negative or unfinished experiments are intentionally absent from the
foundation recipe. They remain research findings, not defaults. In particular,
adding action/evidence tokens to the same event softmax must not be described as
part of the validated architecture.
