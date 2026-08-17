"""Frozen public specification of the validated foundation architecture."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class BestArchitectureSpec:
    """Choices supported by the completed 4B, n=3,000 evaluation.

    A different backbone size is a supported configuration change, not a
    claim that its quality has already been established.
    """

    trajectory_unit: str = "hospital_stay"
    validated_model_size: str = "4B"
    frame_name: str = "frame_v9_stay2"
    expected_vocab_size: int = 3434
    expected_dt_buckets: int = 44
    expected_diagnosis_candidates: int = 1660

    dt_form: str = "native"
    rope_on_time: bool = True
    rope_theta: float = 1e8
    diagnosis_in_ar_stream: bool = False
    diagnosis_projection: str = "tied"
    diagnosis_pooling: str = "mean"
    diagnosis_loss_weight: float = 0.033
    transition_states: Tuple[str, ...] = ("SAME", "ADVANCE", "STOP")

    stage1_steps_configured: int = 16000
    stage1_selected_step: int = 11000
    stage1_token_budget: int = 6144
    stage1_warmup_steps: int = 800

    stage2_steps: int = 7000
    stage2_token_budget: int = 4096
    stage2_two_view_ratio: float = 0.5
    stage2_two_view_mode: str = "tail"
    stage2_corrupt_clock: bool = True
    stage2_time_bucket_clamp: int = 32
    stage2_optimizer_state: str = "fresh"
    stage2_warmup_steps: int = 350

    observed_readout: str = "linear_mean_pool"
    rollout_readout: str = "linear_mean_pool"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


BEST_SPEC = BestArchitectureSpec()
