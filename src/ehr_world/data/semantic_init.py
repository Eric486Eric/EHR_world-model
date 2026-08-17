"""Build a size-specific semantic initialization for the EHR vocabulary."""

from __future__ import annotations

import argparse
import csv
import glob
import os
from pathlib import Path

import torch


def build_semantic_init(model_dir, vocab_path, output_path) -> tuple:
    from safetensors import safe_open
    from transformers import AutoTokenizer

    with open(vocab_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    names = {int(row["token_id"]):
             (row.get("display_name", "").strip() or row["event_name"])
             for row in rows}
    ids = sorted(names)
    if ids != list(range(len(ids))):
        raise ValueError("vocabulary ids must be contiguous")

    model_dir = str(Path(model_dir).expanduser().resolve())
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    source = None
    for filename in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(filename, framework="pt", device="cpu") as archive:
            keys = [key for key in archive.keys()
                    if key.endswith("embed_tokens.weight") and
                    ("language_model" in key or "model" in key)]
            if keys:
                source = archive.get_tensor(keys[0])
                break
    if source is None:
        raise FileNotFoundError("could not find text embed_tokens.weight in %s" % model_dir)
    result = torch.empty((len(ids), source.shape[1]), dtype=source.dtype)
    fallback = source.float().mean(0).to(source.dtype)
    for token_id, name in names.items():
        pieces = tokenizer(name, add_special_tokens=False)["input_ids"]
        result[token_id] = (source[pieces].float().mean(0).to(source.dtype)
                            if pieces else fallback)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output_path)
    return tuple(result.shape)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    shape = build_semantic_init(args.model, args.vocab, args.output)
    print("wrote %s shape=%s" % (args.output, shape))


if __name__ == "__main__":
    main()
