#!/usr/bin/env python3
"""Verify and evaluate the selected OPT-125M/SST-2 checkpoint release."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import torch
from cs182_project.core import ROOT, digest, load_config, setup_cache
from cs182_project.data import load_examples
from cs182_project.evaluate import aggregate_records, score_examples
from cs182_project.runtime import select_device
from cs182_project.tokenization import load_tokenizer
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from safetensors import SafetensorError, safe_open

MANIFEST = Path(__file__).resolve().parents[1] / "checkpoints/manifest.json"
VERIFY_ERRORS = (OSError, RuntimeError, ValueError, KeyError, BadZipFile, SafetensorError)
MEMBERS = {"model.safetensors", "OPT-LICENSE.md", "NOTICE.txt", "checkpoint.json"}
ATTRIBUTION = (
    "OPT-175B is licensed under the OPT-175B license, "
    "Copyright (c) Meta Platforms, Inc. All Rights Reserved."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest() -> dict:
    manifest = json.loads(MANIFEST.read_text())
    require(manifest["schema"] == "sst2-checkpoint-release-v1", "Unknown manifest format")
    items = manifest["checkpoints"]
    require(items and len({x["id"] for x in items}) == len(items), "Missing or duplicate IDs")
    examples = manifest["data"]["examples"]
    for item in items:
        require(re.fullmatch(r"opt125m-sst2-[a-z0-9.-]+-seed[0-9]+", item["id"]), "Invalid ID")
        require(item["asset"] == f"{item['id']}.zip", "Invalid archive name")
        require(0 < item["weight_bytes"] < item["archive_bytes"] < 2**31, "Invalid archive size")
        require(0 <= item["expected_correct"] <= examples, "Invalid expected correct count")
        require(math.isfinite(item["expected_ce"]) and item["expected_ce"] >= 0, "Invalid loss")
    return manifest


def unpack_weights(archive: Path, destination: Path, item: dict, manifest: dict) -> None:
    """Check the exact release bytes and copy only the fixed-name tensor member."""
    require(archive.stat().st_size == item["archive_bytes"], "Archive size mismatch")
    require(sha256(archive) == item["archive_sha256"], "Archive SHA-256 mismatch")
    with ZipFile(archive) as package:
        names = package.namelist()
        require(len(names) == len(MEMBERS) and set(names) == MEMBERS, "Unexpected ZIP contents")
        info = package.getinfo("model.safetensors")
        require(
            info.file_size == item["weight_bytes"] and info.compress_type == ZIP_STORED,
            "Unexpected tensor member size or storage format",
        )
        require(
            hashlib.sha256(package.read("OPT-LICENSE.md")).hexdigest()
            == manifest["opt_license_sha256"],
            "OPT license checksum mismatch",
        )
        require(package.read("NOTICE.txt").decode().strip() == ATTRIBUTION, "OPT notice mismatch")
        metadata = json.loads(package.read("checkpoint.json"))
        require(metadata["model"] == manifest["model"], "Archive model revision mismatch")
        require(
            metadata["tied_weights"] == manifest["tied_weights"], "Archive tied weights mismatch"
        )
        for key in (
            "id",
            "group",
            "method",
            "seed",
            "selected_training_forwards",
            "selected_update",
            "original_trainer_sha256",
            "expected_correct",
            "expected_ce",
            "weight_sha256",
        ):
            require(metadata[key] == item[key], f"Archive metadata mismatch: {key}")
        h = hashlib.sha256()
        with package.open(info) as source, destination.open("wb") as out:
            while chunk := source.read(1 << 20):
                h.update(chunk)
                out.write(chunk)
        require(h.hexdigest() == item["weight_sha256"], "Extracted weight SHA-256 mismatch")


def restore_weights(model, path: Path, manifest: dict) -> None:
    aliases = manifest["tied_weights"]
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        require(
            metadata.get("base_model") == manifest["model"]["repo"]
            and metadata.get("base_revision") == manifest["model"]["revision"],
            "Tensor file base model mismatch",
        )
        require(
            all(metadata.get(alias) == name for alias, name in aliases.items()),
            "Tensor file tied weights mismatch",
        )
        weights = {key: file.get_tensor(key) for key in file.keys()}
        for alias, name in aliases.items():
            require(alias not in weights and name in weights, f"Invalid tensor alias: {alias}")
            weights[alias] = weights[name]
        expected = model.state_dict()
        require(weights.keys() == expected.keys(), "Missing or extra tensor names")
        for key, tensor in weights.items():
            require(
                tensor.shape == expected[key].shape
                and tensor.dtype == torch.float32
                and tensor.dtype == expected[key].dtype,
                f"Incompatible tensor: {key}",
            )
        model.load_state_dict(weights, strict=True)
    require(
        model.get_input_embeddings().weight is model.get_output_embeddings().weight,
        "OPT input and output weights must be tied",
    )


def prepare_evaluator(manifest: dict, device_name: str):
    """Load the official configuration/tokenizer and check the frozen example order."""
    setup_cache()
    from transformers import AutoConfig, AutoModelForCausalLM

    config = load_config()
    spec, data = manifest["model"], manifest["data"]
    require(
        all(config["model"][k] == spec[k] for k in ("repo", "revision")),
        "Release model differs from the evaluation configuration",
    )
    require(
        data["partition"] == "held_out"
        and all(config["datasets"]["sst2"][k] == data[k] for k in ("repo", "revision")),
        "Release SST-2 revision or partition mismatch",
    )
    require(
        config["evaluation"]["batch_examples"] == manifest["evaluation"]["batch_examples"],
        "Wrong evaluation batch size",
    )
    device = select_device(device_name)
    try:
        examples = load_examples("sst2", "held_out", config)
    except FileNotFoundError as error:
        raise ValueError(
            "Run scripts/prepare_data.py first to rebuild the frozen SST-2 split"
        ) from error
    data_manifest = json.loads((ROOT / "data/manifests/sst2/manifest.json").read_text())
    require(
        data_manifest["manifest_sha256"] == data["manifest_sha256"]
        and len(examples) == data["examples"]
        and digest([asdict(e) for e in examples]) == data["membership_sha256"],
        "Loaded SST-2 examples do not match the published split",
    )
    tokenizer = load_tokenizer(spec["repo"], spec["revision"])
    architecture = AutoConfig.from_pretrained(
        spec["repo"],
        revision=spec["revision"],
        trust_remote_code=False,
        cache_dir=ROOT / ".cache/huggingface/hub",
    )
    require(architecture._commit_hash == spec["revision"], "Resolved OPT config revision mismatch")
    require(architecture.model_type == "opt", "Expected the OPT architecture")
    architecture.use_cache = False
    # The release includes the full state; pretrained base weights are not downloaded.
    model = (
        AutoModelForCausalLM.from_config(
            architecture,
            trust_remote_code=False,
            dtype=torch.float32,
            attn_implementation=config["model"]["attention_implementation"],
        )
        .eval()
        .to(device)
    )
    return model, tokenizer, examples, config, device


def check_metrics(metrics: dict, model_calls: int, item: dict, manifest: dict) -> None:
    require(metrics["examples"] == manifest["data"]["examples"], "Wrong number of scored examples")
    require(model_calls == manifest["evaluation"]["model_calls"], "Wrong number of model forwards")
    require(
        metrics["correct"] == item["expected_correct"],
        f"Correct count {metrics['correct']} != {item['expected_correct']}",
    )
    expected_loss = item["expected_ce"]
    tolerance = manifest["evaluation"]["ce_absolute_tolerance"]
    require(
        math.isclose(metrics["loss"], expected_loss, rel_tol=0, abs_tol=tolerance),
        f"Candidate CE {metrics['loss']:.8f} differs from {expected_loss:.8f} (atol={tolerance:g})",
    )


def verify(
    manifest: dict, entries: list[dict], directory: Path, device_name: str, integrity_only: bool
) -> int:
    suffix = (
        "archives verified (integrity only; no model scoring)"
        if integrity_only
        else ("checkpoints verified")
    )
    if not integrity_only:
        absent = [entry["asset"] for entry in entries if not (directory / entry["asset"]).is_file()]
        if absent:
            raise ValueError("Missing archive(s): " + ", ".join(absent))
        print(f"Preparing frozen SST-2 evaluation on {device_name.upper()}…", flush=True)
        model, tokenizer, examples, config, device = prepare_evaluator(manifest, device_name)
    passed = 0
    with Progress(
        TextColumn("{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task("Verifying checkpoint release", total=len(entries))
        for item in entries:
            label = item["id"]
            progress.update(task, description=label)
            try:
                with TemporaryDirectory(prefix="sst2-checkpoint-") as temporary:
                    root = Path(temporary)
                    require(
                        shutil.disk_usage(root).free >= item["weight_bytes"],
                        "Not enough temporary disk space to read the checkpoint",
                    )
                    weight_path = root / "model.safetensors"
                    unpack_weights(directory / item["asset"], weight_path, item, manifest)
                    if not integrity_only:
                        restore_weights(model, weight_path, manifest)
                        records, timing = score_examples(model, tokenizer, examples, config, device)
                        metrics = aggregate_records(records)
                        check_metrics(metrics, timing["model_calls"], item, manifest)
                        progress.console.print(
                            f"OK {label}: {metrics['correct']}/{metrics['examples']} correct, "
                            f"CE {metrics['loss']:.6f}"
                        )
                passed += 1
            except VERIFY_ERRORS as error:
                progress.console.print(f"FAIL {label}: {error}", markup=False, highlight=False)
            finally:
                progress.advance(task)
    state = "PASS" if passed == len(entries) else "FAIL"
    print(f"{state}: {passed}/{len(entries)} {suffix}", flush=True)
    return int(state == "FAIL")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "runs/checkpoint-assets")
    parser.add_argument(
        "--checkpoint",
        action="append",
        metavar="ID",
        help="Check only this ID; repeat for several. Default: all checkpoints.",
    )
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--integrity-only", action="store_true", help="Do not load/run models.")
    parser.add_argument("--list", action="store_true", help="List IDs and filenames; do no checks.")
    args = parser.parse_args(argv)
    try:
        manifest = read_manifest()
        inventory = {item["id"]: item for item in manifest["checkpoints"]}
        if args.list:
            for item in inventory.values():
                print(f"{item['id']}  {item['asset']}")
            return 0
        if args.checkpoint:
            missing = set(args.checkpoint) - inventory.keys()
            require(not missing, f"Unknown checkpoint ID(s): {', '.join(sorted(missing))}")
            entries = [inventory[name] for name in dict.fromkeys(args.checkpoint)]
        else:
            entries = list(inventory.values())
        return verify(manifest, entries, args.assets_dir, args.device, args.integrity_only)
    except VERIFY_ERRORS as error:
        print(f"FAIL: {error}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("FAIL: verification interrupted", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
