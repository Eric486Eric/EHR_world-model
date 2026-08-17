"""High-level construction of the validated EHR-World foundation system.

No checkpoint is bundled or assumed. Callers may construct a fresh model for
training or explicitly load their own trusted training artifact.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List, Mapping, Sequence

import torch
import torch.nn as nn

from ehr_world.spec import BEST_SPEC
from .endpoint_readout import EndpointReadout


def read_vocab(path) -> List[dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    ids = [int(row["token_id"]) for row in rows]
    if not ids or sorted(ids) != list(range(max(ids) + 1)):
        raise ValueError("token ids must form contiguous [0,n_vocab)")
    return rows


def diagnosis_token_ids(rows: Sequence[Mapping[str, str]]) -> List[int]:
    """Ordered primary-diagnosis candidate ids (PheCode plus approved EXT)."""
    return [int(row["token_id"]) for row in rows
            if ((row["event_name"].startswith("PHECODE:") and
                 not row["event_name"].endswith("H")) or
                row["event_name"].startswith("EXT:"))]


def generation_ban_ids(rows: Sequence[Mapping[str, str]]) -> List[int]:
    """Inputs/labels that are excluded from autonomous event generation."""
    banned = {int(row["token_id"]) for row in rows
              if (row["event_name"].startswith("PHECODE:") or
                  row["event_name"].startswith("EXT:") or
                  row["event_name"] == "EOS_STAY" or
                  row.get("event_type") == "ACTION_CONTROL")}
    return sorted(banned)


def frame_contract(frame_dir, *, strict_validated_shape: bool = False) -> tuple:
    root = Path(frame_dir)
    rows = read_vocab(root / "labels_v9_stay.csv")
    meta = json.loads((root / "frame_meta.json").read_text())
    n_vocab = len(rows)
    n_dt = int(meta["n_dt_buckets"])
    dx_ids = diagnosis_token_ids(rows)
    if strict_validated_shape:
        expected = (BEST_SPEC.expected_vocab_size,
                    BEST_SPEC.expected_dt_buckets,
                    BEST_SPEC.expected_diagnosis_candidates)
        actual = (n_vocab, n_dt, len(dx_ids))
        if actual != expected:
            raise ValueError("validated frame shape %s required, got %s" %
                             (expected, actual))
    return rows, n_vocab, n_dt, dx_ids, generation_ban_ids(rows)


def build_foundation_world(device, *, frame_dir, model_size="4B",
                           model_name_or_path=None,
                           semantic_embedding_path=None,
                           semantic_init: bool = True):
    """Construct the deployed Stage-2 structure without loading a checkpoint.

    Set ``semantic_init=False`` only when a complete checkpoint will be loaded
    immediately afterward; its embedding weights replace the initialization.
    """
    from . import architecture as architecture_module

    rows, n_vocab, n_dt, dx_ids, ban_ids = frame_contract(frame_dir)
    model = architecture_module.build_ehr_qwen(
        device, n_vocab=n_vocab, n_dt_buckets=n_dt,
        model_size=model_size, model_name_or_path=model_name_or_path,
        semantic_embedding_path=semantic_embedding_path,
        dt_form=BEST_SPEC.dt_form, alog_init="none",
        rope_on_t=BEST_SPEC.rope_on_time,
        rope_theta_t=BEST_SPEC.rope_theta,
        semantic_emb=semantic_init, dt_unit=1.0, use_dx=False,
        emb_tag="_stay", dx_pool="tied", dx_ids=dx_ids,
        dx_agg=BEST_SPEC.diagnosis_pooling,
        dx_residual=False, dx_mask_hist=False, dx_pproj=False,
        gate=True, two_view_rho=-1.0,
        two_view_dt=BEST_SPEC.stage2_corrupt_clock,
        two_view_clamp_bucket=BEST_SPEC.stage2_time_bucket_clamp,
        two_view_mode=BEST_SPEC.stage2_two_view_mode,
        ban_ids=ban_ids,
    )
    return model, dx_ids


def clean_state_dict(state: Mapping[str, torch.Tensor]) -> dict:
    return {key.replace("_fsdp_wrapped_module.", "")
               .replace("_checkpoint_wrapped_module.", "")
               .replace("module.", ""): value
            for key, value in state.items()}


def load_world_weights(model: nn.Module, path, *, strict: bool = True) -> dict:
    """Load an explicitly supplied, trusted training artifact."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = clean_state_dict(payload.get("model", payload))
    result = model.load_state_dict(state, strict=strict)
    return {"missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys),
            "metadata": {key: value for key, value in payload.items()
                         if key != "model"}}


class DiagnosisRouter(nn.Module):
    """Explicitly route observed and generated trajectories to separate heads."""

    def __init__(self, observed: EndpointReadout, rollout: EndpointReadout):
        super().__init__()
        if observed.hidden_size != rollout.hidden_size or \
                observed.n_classes != rollout.n_classes:
            raise ValueError("observed and rollout readouts have incompatible shapes")
        self.observed = observed
        self.rollout = rollout

    def forward(self, hidden: torch.Tensor, lengths: torch.Tensor,
                *, domain: str) -> torch.Tensor:
        if domain == "observed":
            return self.observed.forward_hidden(hidden, lengths)[0]
        if domain == "rollout":
            return self.rollout.forward_hidden(hidden, lengths)[0]
        raise ValueError("domain must be explicitly 'observed' or 'rollout'")


def mean_pool(hidden: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Validated endpoint representation, exposed for cache/readout workflows."""
    if hidden.ndim != 3 or lengths.shape != (hidden.shape[0],):
        raise ValueError("hidden must be (B,T,H), lengths must be (B,)")
    if bool((lengths < 1).any()) or bool((lengths > hidden.shape[1]).any()):
        raise ValueError("lengths must lie in [1,T]")
    position = torch.arange(hidden.shape[1], device=hidden.device)[None]
    weight = (position < lengths[:, None]).to(hidden.dtype)
    return torch.einsum("bt,bth->bh", weight, hidden) / \
        lengths[:, None].to(device=hidden.device, dtype=hidden.dtype)


__all__ = [
    "DiagnosisRouter", "build_foundation_world", "clean_state_dict",
    "diagnosis_token_ids", "frame_contract", "generation_ban_ids",
    "load_world_weights", "mean_pool", "read_vocab",
]
