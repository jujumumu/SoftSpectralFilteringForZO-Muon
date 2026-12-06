"""Validation-only entry point and independently regenerable per-example metrics."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .core import ROOT, Example, digest, load_config, setup_cache, write_json
from .objective import objective
from .runtime import (
    environment,
    load_model,
    memory_snapshot,
    select_device,
    synchronize,
    timed_transfer,
)


def aggregate_records(records: list[dict]) -> dict:
    if not records:
        raise ValueError("Cannot aggregate an empty evaluation")
    if len({r["source_id"] for r in records}) != len(records):
        raise ValueError("Duplicate evaluation IDs")
    losses, correct = [], 0
    for row in records:
        a, b = row["scores"]
        if not all(math.isfinite(x) for x in (a, b, row["loss"])):
            raise ValueError("Non-finite saved scores or loss")
        target = row["target"]
        if target not in (0, 1):
            raise ValueError("Invalid saved target")
        m = max(a, b)
        loss = m + math.log(math.exp(a - m) + math.exp(b - m)) - (a, b)[target]
        prediction = 0 if a >= b else 1
        if prediction != row["prediction"] or abs(loss - row["loss"]) > 2e-6:
            raise ValueError("Saved prediction/loss does not agree with saved candidate scores")
        losses.append(loss)
        correct += prediction == target
    return {
        "examples": len(records),
        "correct": correct,
        "accuracy": correct / len(records),
        "loss": math.fsum(losses) / len(records),
    }


def data_lineage(task: str) -> dict:
    manifest = json.loads((ROOT / f"data/manifests/{task}/manifest.json").read_text())
    return {
        "manifest_sha256": manifest["manifest_sha256"],
        "source_content_sha256": manifest["source"]["source_content_sha256"],
        "partition_membership_sha256": manifest["partitions"]["validation"]["membership_sha256"],
        "dataset": manifest["source"]["repo"],
        "revision": manifest["source"]["revision"],
    }


def regenerate_validation(directory: Path, config: dict | None = None) -> dict:
    """Verify saved records against their authoritative frozen validation membership."""
    from .data import load_examples

    config = load_config() if config is None else config
    paths = sorted(directory.glob("*/examples.jsonl"))
    if not paths:
        raise ValueError(f"No saved validation records found in {directory}")
    regenerated = {}
    for path in paths:
        task = path.parent.name
        if task not in config["evaluation"]["task_order"]:
            raise ValueError(f"Unknown saved task: {task}")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        summary = json.loads(path.with_name("summary.json").read_text())
        if summary["task"] != task or summary["partition"] != "validation":
            raise ValueError("Saved task/partition mismatch")
        if summary["config_hash"] != digest(config) or summary["data_lineage"] != data_lineage(
            task
        ):
            raise ValueError("Saved configuration or data lineage mismatch")
        examples = load_examples(task, "validation", config)
        ids = [e.source_id for e in examples]
        if len(records) != 500 or [r["source_id"] for r in records] != ids:
            raise ValueError("Saved records do not match frozen validation membership/order")
        for record, example in zip(records, examples, strict=True):
            prediction = record["prediction"]
            predicted_label = prediction == 0 if task == "boolq" else prediction
            if (
                record["task"] != task
                or record["target"] != example.target
                or record["original_label"] != example.original_label
                or record["predicted_label"] != predicted_label
            ):
                raise ValueError("Saved record task/label mismatch")
        if digest(ids) != summary["validation_membership_hash"]:
            raise ValueError("Saved ID hash mismatch")
        if digest(records) != summary["records_hash"]:
            raise ValueError("Saved records hash mismatch")
        metrics = aggregate_records(records)
        for key, value in metrics.items():
            if abs(value - summary[key]) > 1e-12:
                raise ValueError(f"Regenerated {task}/{key} differs from saved aggregate")
        regenerated[task] = metrics
    return regenerated


def score_examples(
    model,
    tokenizer,
    examples: list[Example],
    config: dict,
    device: torch.device,
    *,
    progress: bool = False,
) -> tuple[list[dict], dict]:
    """Inference helper used for training-data checks and validation; no weight mutation."""
    from .tokenization import collate_candidates, encode_example

    if model.training:
        raise ValueError("Evaluation requires model.eval() with dropout disabled")
    size = config["evaluation"]["batch_examples"]
    prep = config["preprocessing"]
    records, snapshots = [], []
    counts = {
        "model_calls": 0,
        "candidate_sequences": 0,
        "attended_tokens": 0,
        "padded_tokens": 0,
        "truncated_sequences": 0,
        "tokens_removed": 0,
    }
    timings = {
        "tokenization_collation_seconds": 0.0,
        "input_transfer_seconds": 0.0,
        "model_and_objective_seconds": 0.0,
        "output_transfer_seconds": 0.0,
    }
    synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(examples), size):
            selected = examples[offset : offset + size]
            t0 = time.perf_counter()
            candidates = [
                c
                for e in selected
                for c in encode_example(e, tokenizer, max_length=prep["max_length"])
            ]
            host = collate_candidates(
                candidates,
                pad_token_id=prep["pad_token_id"],
                padding_multiple=prep["padding_multiple"],
                max_length=prep["max_length"],
            )
            targets = torch.tensor([e.target for e in selected], dtype=torch.long)
            timings["tokenization_collation_seconds"] += time.perf_counter() - t0
            counts["candidate_sequences"] += len(candidates)
            counts["attended_tokens"] += int(host["attention_mask"].sum())
            counts["padded_tokens"] += host["input_ids"].numel()
            counts["truncated_sequences"] += sum(c.tokens_removed > 0 for c in candidates)
            counts["tokens_removed"] += sum(c.tokens_removed for c in candidates)
            moved, seconds = timed_transfer({**host, "targets": targets}, device)
            timings["input_transfer_seconds"] += seconds
            targets = moved.pop("targets")
            t0 = time.perf_counter()
            result = objective(model, moved, targets)
            counts["model_calls"] += 1
            synchronize(device)
            timings["model_and_objective_seconds"] += time.perf_counter() - t0
            snapshots.append(memory_snapshot(device))
            t0 = time.perf_counter()
            scores = result.scores.cpu().tolist()
            losses = result.losses.cpu().tolist()
            predictions = result.predictions.cpu().tolist()
            synchronize(device)
            timings["output_transfer_seconds"] += time.perf_counter() - t0
            for i, example in enumerate(selected):
                prediction = predictions[i]
                predicted_label = (prediction == 0) if example.task == "boolq" else prediction
                records.append(
                    {
                        "source_id": example.source_id,
                        "task": example.task,
                        "scores": scores[i],
                        "target": example.target,
                        "original_label": example.original_label,
                        "prediction": prediction,
                        "predicted_label": predicted_label,
                        "loss": losses[i],
                    }
                )
            del result, moved, targets
            if progress:
                print(
                    f"{examples[0].task}: {len(records)}/{len(examples)}, "
                    f"calls={counts['model_calls']}, "
                    f"elapsed={time.perf_counter() - start:.1f}s",
                    flush=True,
                )
    synchronize(device)
    elapsed = time.perf_counter() - start
    return records, {
        **counts,
        **timings,
        "elapsed_seconds": elapsed,
        "examples_per_second": len(examples) / elapsed,
        "memory_samples_after_each_batch": snapshots,
        "memory_limitations": "MPS allocation/driver samples are post-call, not peaks. "
        "RSS peak covers process lifetime including loading/warmup; no MPS peak API used.",
    }


def evaluate_validation(
    task: str, model, tokenizer, config: dict, device: torch.device, output: Path, provenance: dict
) -> dict:
    from .data import load_examples

    if (output / task / "summary.json").exists():
        raise FileExistsError(f"Completed result exists: {output / task}; choose a fresh --output")
    examples = load_examples(task, "validation", config)
    if len(examples) != 500:
        raise ValueError("Frozen validation must contain exactly 500 examples")
    records, measurements = score_examples(
        model, tokenizer, examples, config, device, progress=True
    )
    metrics = aggregate_records(records)
    path = output / task
    path.mkdir(parents=True, exist_ok=True)
    (path / "examples.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
    )
    summary = {
        "task": task,
        "partition": "validation",
        **metrics,
        **measurements,
        "records_hash": digest(records),
        "config_hash": digest(config),
        "validation_membership_hash": digest([e.source_id for e in examples]),
        "data_lineage": data_lineage(task),
        "provenance": provenance,
    }
    write_json(path / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate pinned pretrained OPT-125M on frozen validation only"
    )
    parser.add_argument("--task", choices=("sst2",), default="sst2")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/pretrained-validation")
    args = parser.parse_args()
    setup_cache()
    from .data import load_examples
    from .tokenization import load_tokenizer

    config = load_config()
    tasks = [args.task]
    # Refuse before loading a model, running warmup, or changing any provenance.
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output must be empty or new: {args.output}")
    device = select_device(args.device)
    model, metadata = load_model(config, device)
    tokenizer = load_tokenizer(**config["tokenizers"][0])
    # Warm-up is separately timed and counted, using training examples only.
    subset = [
        load_examples(task, "train", config)[0] for task in tasks
    ]
    baseline, warmup = score_examples(model, tokenizer, subset, config, device)
    provenance = {
        "environment": environment(device),
        "model": metadata,
        "warmup_train_only": warmup,
    }
    write_json(args.output / "provenance.json", provenance)
    for task in tasks:
        summary = evaluate_validation(
            task, model, tokenizer, config, device, args.output, provenance
        )
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in ("task", "accuracy", "loss", "model_calls", "elapsed_seconds")
                }
            ),
            flush=True,
        )
    repeated, measurement = score_examples(model, tokenizer, subset, config, device)
    errors = [
        abs(a - b)
        for before, after in zip(baseline, repeated, strict=True)
        for a, b in zip(before["scores"], after["scores"], strict=True)
    ]
    agree = all(a["prediction"] == b["prediction"] for a, b in zip(baseline, repeated, strict=True))
    repeat = {
        "before": baseline,
        "after": repeated,
        "max_absolute_error": max(errors),
        "absolute_tolerance": 1e-6,
        "predictions_agree": agree,
        "measurements": measurement,
        "passed": max(errors) <= 1e-6 and agree,
    }
    write_json(args.output / "post_validation_repeat.json", repeat)
    if not repeat["passed"]:
        raise AssertionError("Training subset changed after validation; investigate saved evidence")


if __name__ == "__main__":
    main()
