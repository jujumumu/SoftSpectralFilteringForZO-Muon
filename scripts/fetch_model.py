#!/usr/bin/env python3
"""Prefetch the exact pretrained OPT-125M snapshot; no model calls."""

from cs182_project.core import ROOT, load_config, setup_cache
from cs182_project.training_state import file_sha256

EXPECTED_WEIGHTS = "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"


def main():
    setup_cache()
    from huggingface_hub import hf_hub_download

    model = load_config()["model"]
    files = ("config.json", "generation_config.json", "tokenizer_config.json",
             "special_tokens_map.json", "vocab.json", "merges.txt", "pytorch_model.bin")
    for name in files:
        path = ROOT / ".cache/huggingface/hub/models--facebook--opt-125m/snapshots"
        path = path / model["revision"] / name
        hf_hub_download(model["repo"], name, revision=model["revision"],
                        cache_dir=ROOT / ".cache/huggingface/hub")
        if not path.is_file():
            raise RuntimeError(f"Pinned snapshot file is missing: {name}")
        if name == "pytorch_model.bin" and file_sha256(path) != EXPECTED_WEIGHTS:
            raise ValueError("Pretrained weights do not match the recorded checksum")
    print(f"Cached and verified {model['repo']} at {model['revision']}")


if __name__ == "__main__":
    main()
