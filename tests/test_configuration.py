import pytest

from ehr_world.configuration import compose_training_argv


MODEL = {"model": {"size": "4B", "name_or_path": "/models/qwen",
                   "semantic_embedding": "/data/embed.pt"}}
DATA = {"data": {"frame_dir": "/data/frame", "frame": "frame_stay.npy",
                 "index": "stay_index.npz", "vocab": "vocab.csv"}}


def test_configuration_composes_model_data_and_recipe_paths():
    recipe = {"recipe": {"stage": "stage1", "flags": ["dx_not_in_stream"],
                         "arguments": {"steps": 12, "lr": 0.001}}}
    argv = compose_training_argv(MODEL, DATA, recipe, tag="smoke")
    assert argv[argv.index("--model_size") + 1] == "4B"
    assert argv[argv.index("--model_name_or_path") + 1] == "/models/qwen"
    assert argv[argv.index("--stay_frame") + 1] == "/data/frame/frame_stay.npy"
    assert "--dx_not_in_stream" in argv
    assert argv[argv.index("--steps") + 1] == "12"
    assert argv[argv.index("--tag") + 1] == "smoke"


def test_stage2_requires_an_explicit_stage1_artifact():
    recipe = {"recipe": {"stage": "stage2", "flags": [], "arguments": {}}}
    with pytest.raises(ValueError, match="requires --init-from"):
        compose_training_argv(MODEL, DATA, recipe)
    argv = compose_training_argv(MODEL, DATA, recipe,
                                 init_from="/runs/stage1.pt")
    assert argv[argv.index("--init_from") + 1] == "/runs/stage1.pt"


def test_overrides_switch_model_without_source_edits():
    recipe = {"recipe": {"stage": "stage1", "flags": [],
                         "arguments": {"steps": 12}}}
    argv = compose_training_argv(
        MODEL, DATA, recipe,
        overrides=["model.size=7B", "model.name_or_path=/models/custom-7b",
                   "recipe.arguments.steps=3"],
    )
    assert argv[argv.index("--model_size") + 1] == "7B"
    assert argv[argv.index("--model_name_or_path") + 1] == "/models/custom-7b"
    assert argv[argv.index("--steps") + 1] == "3"
