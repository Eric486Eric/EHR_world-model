"""Compose a validated recipe and launch the distributed trainer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ehr_world.configuration import compose_training_argv, load_yaml, redact_paths


def _argument_value(argv, flag):
    return argv[argv.index(flag) + 1]


def _preflight(trainer_argv, data_document) -> None:
    required_files = ["--stay_frame", "--stay_index", "--stay_vocab",
                      "--semantic_embedding_path"]
    for flag in required_files:
        if flag in trainer_argv and not Path(_argument_value(trainer_argv, flag)).is_file():
            raise FileNotFoundError("required artifact for %s is missing: %s" %
                                    (flag, _argument_value(trainer_argv, flag)))
    model_dir = Path(_argument_value(trainer_argv, "--model_name_or_path"))
    if not model_dir.is_dir():
        raise FileNotFoundError("base model directory is missing: %s" % model_dir)

    frame_dir = Path(_argument_value(trainer_argv, "--stay_frame")).parent
    meta_path = frame_dir / data_document.get("data", {}).get("metadata", "frame_meta.json")
    if not meta_path.is_file():
        raise FileNotFoundError("frame metadata is missing: %s" % meta_path)
    metadata = json.loads(meta_path.read_text())
    declared = data_document.get("data", {}).get("clinical_time_policy")
    actual = metadata.get("clinical_time_policy")
    # Historical v9 metadata predates the explicit field. New available-time
    # runs are never allowed to inherit that ambiguity.
    if declared == "available_time" and actual != declared:
        raise ValueError("data config declares available_time but frame metadata says %r" % actual)
    if declared == "legacy_event_time" and actual not in (None, declared):
        raise ValueError("legacy data config does not match frame time policy %r" % actual)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--data-config", required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--init-from", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--tag", default="")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate and print the resolved trainer arguments")
    args = parser.parse_args(argv)
    model_document = load_yaml(args.model_config)
    data_document = load_yaml(args.data_config)
    validation_status = model_document.get("model", {}).get("validation_status", "unspecified")
    if validation_status != "validated_reference":
        print("[ehr-world] model configuration is not the formally validated 4B reference: %s" %
              validation_status, file=sys.stderr)
    data_status = data_document.get("data", {}).get("validation_status", "unspecified")
    if data_status != "validated_reference":
        print("[ehr-world] data definition status: %s" % data_status, file=sys.stderr)
    trainer_argv = compose_training_argv(
        model_document, data_document, load_yaml(args.recipe),
        init_from=args.init_from, output_dir=args.output_dir, tag=args.tag,
        overrides=args.set,
    )
    if args.dry_run:
        print(json.dumps(redact_paths(trainer_argv), ensure_ascii=False, indent=2))
        return
    _preflight(trainer_argv, data_document)
    from ehr_world.training.trainer import main as train_main
    train_main(trainer_argv)


if __name__ == "__main__":
    main()
