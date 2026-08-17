# Validated reference results

The completed reference evaluation used 3,000 held-out hospital stays and the
4B historical v9 configuration. Values below document the architecture choice;
the repository does not ship the corresponding weights or patient-level output.

## Final domain-matched diagnosis readouts

| Input/readout | Top-1 | Top-5 | Top-10 |
|---|---:|---:|---:|
| Observed trajectory / Head-Observed | 29.97% | — | 62.80% |
| Free rollout / Head-Rollout | 21.17% | 40.63% | 50.27% |

## Free-trajectory guardrails

| Metric | Reference |
|---|---:|
| STOP rate | 97.23% |
| BLEU-1 | 0.2697 |
| median physical-time-span ratio | 0.990 |

The foundation checkpoint was retained over newer arms with higher native
diagnosis Top-1 because those arms significantly shortened trajectories and
degraded BLEU/ROUGE. This project treats content, stopping, physical time, and
diagnosis as joint acceptance criteria.

These numbers are not expected to reproduce exactly after changing the model
size, MIMIC release, vocabulary, clinical-time policy, readout training set, or
sampling seed.
