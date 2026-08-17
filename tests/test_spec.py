from ehr_world.spec import BEST_SPEC


def test_best_spec_freezes_the_validated_recipe():
    assert BEST_SPEC.validated_model_size == "4B"
    assert BEST_SPEC.transition_states == ("SAME", "ADVANCE", "STOP")
    assert not BEST_SPEC.diagnosis_in_ar_stream
    assert BEST_SPEC.diagnosis_pooling == "mean"
    assert BEST_SPEC.stage1_selected_step == 11000
    assert BEST_SPEC.stage2_steps == 7000
    assert BEST_SPEC.stage2_optimizer_state == "fresh"
    assert BEST_SPEC.stage2_warmup_steps == 350
