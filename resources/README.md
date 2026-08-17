# Non-patient model metadata

This directory contains the frozen vocabulary/bin definitions and validated
time-bucket specification. It contains no patient rows, trajectories, raw
notes, checkpoints, embeddings, or trained model weights.

`labels_v9_stay.csv` is copied into each locally built frame directory so the
loader, evaluator, and frame always use the same token ordering.
