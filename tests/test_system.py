import torch

from ehr_world.model.system import (diagnosis_token_ids, generation_ban_ids,
                                    mean_pool)


def test_vocab_routing_and_mean_pool_are_explicit():
    rows = [
        {"token_id": "0", "event_name": "PADDING", "event_type": "SPECIAL"},
        {"token_id": "1", "event_name": "EOS_STAY", "event_type": "SPECIAL"},
        {"token_id": "2", "event_name": "PHECODE:A", "event_type": "DIAG"},
        {"token_id": "3", "event_name": "PHECODE:BH", "event_type": "DIAG"},
        {"token_id": "4", "event_name": "EXT:C", "event_type": "DIAG"},
        {"token_id": "5", "event_name": "LAB:X", "event_type": "MEASUREMENT"},
    ]
    assert diagnosis_token_ids(rows) == [2, 4]
    assert generation_ban_ids(rows) == [1, 2, 3, 4]
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]]])
    pooled = mean_pool(hidden, torch.tensor([2]))
    assert torch.allclose(pooled, torch.tensor([[2.0, 3.0]]))
