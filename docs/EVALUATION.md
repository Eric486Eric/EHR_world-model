# Diagnosis and trajectory evaluation

## Disease eligibility is frozen before looking at model accuracy

The main disease set is defined by what the current structured representation
can support, not by whether the current model predicts a disease well. Apply
the following rules before opening free/real model results:

1. Restrict the admission population to a predeclared service scope. The
   internal-medicine analysis uses the earliest service among
   `MED/CMED/OMED/NMED`; later transfers are not used for selection.
2. Exclude symptoms, injuries, external causes, screening/encounter factors,
   procedures, history/status labels, and undefined catch-all codes.
3. Require at least 1,000 **training admissions** with the target as primary
   diagnosis. This eligibility count uses admissions, not unique patients and
   never uses validation/test prevalence.
4. Require a valid closed-set primary target that was seen as a primary target
   in training.
5. Exclude an exact disease if its necessary evidence is absent from the
   representation. A `CT performed` token without a radiology result is not
   diagnostic evidence. The same applies to MRI, ultrasound/echo, endoscopy,
   pathology, and other missing reports.
6. If observations support only a syndrome/family but not an exact etiology or
   location, evaluate the non-overlapping family or mark the exact label as
   representation-blocked.
7. Do not use the current admission's EDDX, secondary/discharge ICD labels, or
   generated diagnosis token as evidence for its own endpoint.

Once a disease passes these gates, include all eligible admissions for that
disease; do not retain only cases that happen to contain a positive test.
Admissions whose diagnosis was already visible in history (`dx_seen=1`) remain
in the overall eligible result and are additionally stratified as
seen/repeated versus new. They must not be silently removed to manufacture a
harder or easier denominator.

For stable per-disease tables, use the full test split and mark diseases with
fewer than 25 test admissions as underpowered. A 3,000-admission micro sample
is not used to redefine disease eligibility.

## Evidence rule examples

- C. difficile infection remains eligible when PCR/organism result tokens are
  present in the representation. Low free-rollout diagnosis is then a model
  failure, not a reason to delete the disease.
- UTI remains eligible when urinalysis, urine-culture result and organism state
  are represented.
- Atrial fibrillation can be supported by explicit rhythm observations.
- Acute pulmonary embolism is excluded from the exact-label benchmark when the
  representation contains no CTA report/result capable of establishing it.
- Exact GI hemorrhage is representation-blocked when the model only sees
  anemia, BUN and blood pressure but lacks bleeding-source observations or
  endoscopy results. Those measurements support a bleeding/hypovolemia
  syndrome, not a GI source.

If raw MIMIC contains the missing evidence but preprocessing deleted it, label
the disease `pipeline_blocked`, repair the pipeline, rebuild/retrain, and audit
it again. Do not claim that the underlying EHR was uninformative.

## Real-versus-free decomposition

At the same 30% read point:

- `real`: real prefix plus the real structured continuation, with diagnosis
  target and EOS removed from the evidence path;
- `free`: the same real prefix plus an autonomous generated continuation.

Interpretation:

| Real | Free | Primary diagnosis of failure |
|---|---|---|
| high | high | representation and generation are usable |
| high | low | evidence acquisition/generation, STOP, length, or rollout-readout shift |
| low | low | representation ceiling, label ambiguity, or diagnosis interface |

Real continuation is not a theoretical medical ceiling: it is still limited
by the current tokenizer, truncation, pooling, and readout.

## Required outputs

Report both the unfiltered 3,000-stay result and the predeclared eligible-set
result, plus every excluded disease/reason and number of affected stays. For
diagnosis report Top-1/5/10, true-label NLL/rank, and calibration. For the world
model report BLEU/ROUGE, event-family distance, STOP/truncation, token-length
ratio, and physical-time-span ratio.

Compute point estimates over admissions. Bootstrap patients and carry all of a
sampled patient's admissions together; this preserves the requested
admission-level endpoint while accounting for repeated-admission correlation.
