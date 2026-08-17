"""Small YAML configuration layer for the public command-line interface."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping

from ehr_world import config as defaults


def load_yaml(path: os.PathLike) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - dependency message
        raise RuntimeError("PyYAML is required for configuration files") from error
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError("configuration root must be a mapping: %s" % path)
    return value


def apply_overrides(document: MutableMapping[str, Any], overrides: Iterable[str]) -> None:
    """Apply ``a.b=value`` overrides, parsing values with YAML scalar rules."""
    try:
        import yaml
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("PyYAML is required for --set") from error
    for expression in overrides:
        if "=" not in expression:
            raise ValueError("override must be KEY=VALUE, got %r" % expression)
        dotted, raw = expression.split("=", 1)
        keys = [part for part in dotted.split(".") if part]
        if not keys:
            raise ValueError("override has an empty key: %r" % expression)
        cursor: MutableMapping[str, Any] = document
        for key in keys[:-1]:
            child = cursor.setdefault(key, {})
            if not isinstance(child, dict):
                raise ValueError("cannot descend through non-mapping key %s" % key)
            cursor = child
        cursor[keys[-1]] = yaml.safe_load(raw)


def _resolve(path: str, root: str) -> str:
    expanded = Path(os.path.expandvars(os.path.expanduser(str(path))))
    if not expanded.is_absolute():
        expanded = Path(root) / expanded
    return str(expanded.resolve())


def _append_argument(argv: List[str], key: str, value: Any) -> None:
    flag = "--" + key.replace("_", "-")
    # The underlying validated trainer uses underscore-style flags. Keep that
    # spelling until its CLI is migrated, while accepting natural YAML keys.
    flag = "--" + key
    if isinstance(value, bool):
        if value:
            argv.append(flag)
        return
    if value is None:
        return
    argv.extend([flag, str(value)])


def compose_training_argv(
    model_document: Mapping[str, Any],
    data_document: Mapping[str, Any],
    recipe_document: Mapping[str, Any],
    *,
    init_from: str = "",
    output_dir: str = "",
    tag: str = "",
    overrides: Iterable[str] = (),
) -> List[str]:
    """Translate public YAML files into the validated trainer's argv."""
    merged = {
        "model": copy.deepcopy(dict(model_document.get("model", {}))),
        "data": copy.deepcopy(dict(data_document.get("data", {}))),
        "recipe": copy.deepcopy(dict(recipe_document.get("recipe", {}))),
    }
    apply_overrides(merged, overrides)
    model, data, recipe = merged["model"], merged["data"], merged["recipe"]

    for section, keys in (("model", ("size", "name_or_path")),
                          ("data", ("frame_dir",)),
                          ("recipe", ("arguments", "flags"))):
        value = merged[section]
        missing = [key for key in keys if key not in value]
        if missing:
            raise ValueError("%s config missing: %s" % (section, ", ".join(missing)))

    frame_dir = _resolve(data["frame_dir"], defaults.DATA_DIR)
    model_path = _resolve(model["name_or_path"], defaults.MODELS_DIR)
    argv: List[str] = [
        "--stay",
        "--stay_frame", str(Path(frame_dir) / data.get("frame", "frame_stay.npy")),
        "--stay_index", str(Path(frame_dir) / data.get("index", "stay_index.npz")),
        "--stay_vocab", str(Path(frame_dir) / data.get("vocab", "labels_v9_stay.csv")),
        "--model_size", str(model["size"]),
        "--model_name_or_path", model_path,
    ]
    semantic = model.get("semantic_embedding")
    if semantic:
        argv.extend(["--semantic_embedding_path", _resolve(semantic, defaults.EMB_DIR)])
    elif not model.get("semantic_init", True):
        argv.append("--no_semantic_emb")

    flags = list(recipe.get("flags", []))
    if len(flags) != len(set(flags)):
        raise ValueError("recipe.flags contains duplicates")
    argv.extend("--" + str(flag) for flag in flags)
    for key, value in dict(recipe.get("arguments", {})).items():
        _append_argument(argv, str(key), value)

    stage = str(recipe.get("stage", "")).lower()
    if stage == "stage2":
        if not init_from:
            raise ValueError("Stage 2 requires --init-from pointing to the selected Stage-1 weights")
        argv.extend(["--init_from", _resolve(init_from, defaults.RUNS_DIR)])
    elif init_from:
        argv.extend(["--init_from", _resolve(init_from, defaults.RUNS_DIR)])
    if output_dir:
        argv.extend(["--out", _resolve(output_dir, str(Path.cwd()))])
    if tag:
        argv.extend(["--tag", tag])
    return argv


def redact_paths(argv: Iterable[str]) -> List[str]:
    """Return a readable argv without changing it; retained for future secrets."""
    return list(argv)
