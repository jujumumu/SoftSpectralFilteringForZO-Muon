"""Crash-resumable E0 scoring using the unchanged shared candidate evaluator.

Each atomic call reservation is durable *before* entering the model body. A
reservation may conservatively charge work killed immediately before execution.
Committed batches are immutable and bind the checkpoint and ordered membership.
An interrupted, uncommitted batch is replayed; its original call remains charged.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch

from .core import digest
from .e0_storage import atomic_json as _atomic_json
from .evaluate import aggregate_records, score_examples


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _signed(payload: dict) -> dict:
    return {**payload, "payload_sha256": digest(payload)}


def _verified(path: Path) -> dict:
    payload = _read(path)
    checksum = payload.pop("payload_sha256", None)
    if checksum != digest(payload):
        raise ValueError(f"Evaluation integrity failure: {path}")
    return payload


def _spec(examples, config, identity, category) -> dict:
    if category not in ("validation", "test"):
        raise ValueError("E0 evaluation category must be validation or test")
    if not examples or len({e.source_id for e in examples}) != len(examples):
        raise ValueError("Evaluation requires nonempty unique example membership")
    size = config["evaluation"]["batch_examples"]
    if type(size) is not int or size <= 0:
        raise ValueError("Evaluation batch size must be a positive integer")
    return {
        "schema": "cs182-e0-evaluation-v1",
        "category": category,
        "identity": identity,
        "config_hash": digest(config),
        "membership_hash": digest([asdict(e) for e in examples]),
        "batch_examples": size,
        "examples": len(examples),
    }


def _validate_rows(rows: list[dict], examples) -> None:
    if len(rows) != len(examples):
        raise ValueError("Evaluation batch example count mismatch")
    for row, example in zip(rows, examples, strict=True):
        prediction = row["prediction"]
        predicted_label = prediction == 0 if example.task == "boolq" else prediction
        if (
            row["source_id"] != example.source_id
            or row["task"] != example.task
            or row["target"] != example.target
            or row["original_label"] != example.original_label
            or row["predicted_label"] != predicted_label
        ):
            raise ValueError("Evaluation batch membership/order/label mismatch")
    aggregate_records(rows)


def _inspect(output: Path, examples, spec: dict) -> tuple[list[dict], list[dict]]:
    size = spec["batch_examples"]
    total_batches = (len(examples) + size - 1) // size
    calls = []
    for sequence, path in enumerate(sorted((output / "calls").glob("*.json")), start=1):
        row = _verified(path)
        if (
            path.name != f"{sequence:08d}.json"
            or row.get("sequence") != sequence
            or row.get("spec_hash") != digest(spec)
            or type(row.get("batch")) is not int
            or not 0 <= row["batch"] < total_batches
        ):
            raise ValueError("Evaluation call reservations are corrupt or noncontiguous")
        calls.append(row)
    batches = []
    used_calls = set()
    for index, path in enumerate(sorted((output / "batches").glob("*.json"))):
        row = _verified(path)
        if (
            path.name != f"{index:06d}.json"
            or index >= total_batches
            or row.get("batch") != index
            or row.get("spec_hash") != digest(spec)
        ):
            raise ValueError("Evaluation batches are corrupt or have a missing middle batch")
        call = row.get("call_sequence")
        if (
            type(call) is not int or not 1 <= call <= len(calls)
            or call in used_calls or calls[call - 1]["batch"] != index
        ):
            raise ValueError("Evaluation batch call reservation mismatch")
        used_calls.add(call)
        selected = examples[index * size : (index + 1) * size]
        _validate_rows(row["records"], selected)
        if row["records_hash"] != digest(row["records"]):
            raise ValueError("Evaluation records hash mismatch")
        if row["measurement"]["model_calls"] != 1:
            raise ValueError("Evaluation batch must use exactly one shared scorer call")
        batches.append(row)
    return calls, batches


def _summary(spec: dict, calls: list[dict], batches: list[dict]) -> dict:
    records = [row for batch in batches for row in batch["records"]]
    return {
        "status": "complete",
        **aggregate_records(records),
        "identity": spec["identity"],
        "spec_hash": digest(spec),
        "category": spec["category"],
        "config_hash": spec["config_hash"],
        "membership_hash": spec["membership_hash"],
        "records_hash": digest(records),
        "batch_hashes": [digest(batch) for batch in batches],
        "actual_model_calls": len(calls),
        "model_calls": len(calls),
        "committed_batches": len(batches),
        "uncommitted_or_replayed_calls": len(calls) - len(batches),
        "elapsed_seconds": sum(b["measurement"]["elapsed_seconds"] for b in batches),
        "timing_limitations": "Committed scorer time excludes interrupted/replayed attempt time; "
        "whole-study active timing accounts for that time. Memory samples are post-call, "
        "not peaks.",
    }


def verify_evaluation(
    output: Path, examples, config: dict, identity: dict, *, category: str = "test"
) -> dict | None:
    """Read-only integrity verification; return None for an unfinished evaluation."""
    output = Path(output)
    spec = _spec(examples, config, identity, category)
    if not (output / "evaluation.json").exists():
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Evaluation manifest missing in nonempty directory: {output}")
        return None
    if _verified(output / "evaluation.json") != spec:
        raise ValueError(
            f"Evaluation checkpoint/config/source/membership incompatibility: {output}"
        )
    calls, batches = _inspect(output, examples, spec)
    complete = len(batches) == (
        len(examples) + spec["batch_examples"] - 1
    ) // spec["batch_examples"]
    if (output / "summary.json").exists():
        if not complete:
            raise ValueError("Completed evaluation is missing committed batches")
        expected = _summary(spec, calls, batches)
        if _verified(output / "summary.json") != expected:
            raise ValueError("Evaluation summary disagrees with authoritative batches/calls")
        return expected
    return None


def evaluate_resumable(
    model,
    tokenizer,
    examples,
    config: dict,
    device: torch.device,
    output: Path,
    identity: dict,
    *,
    should_stop=lambda: False,
    progress=None,
    category: str = "test",
) -> dict:
    """Commit one scorer batch at a time; resume without duplicate/missing examples.

    The caller owns writer locking and binds ``identity`` to a verified checkpoint
    or a safe current-model fingerprint. Validation's trainer hook independently
    owns its call totals; never sum this ledger with that trainer's same calls.
    """
    from .trainer import TrainingInterrupted

    output = Path(output)
    done = verify_evaluation(output, examples, config, identity, category=category)
    if done is not None:
        return done
    spec = _spec(examples, config, identity, category)
    if not (output / "evaluation.json").exists():
        _atomic_json(output / "evaluation.json", _signed(spec))
    calls, batches = _inspect(output, examples, spec)
    size = spec["batch_examples"]
    total_batches = (len(examples) + size - 1) // size
    current_batch = len(batches)

    def interrupted():
        if should_stop():
            raise TrainingInterrupted("Evaluation stopped at a committed batch boundary")

    def reserve(module, args):
        sequence = len(calls) + 1
        row = {"sequence": sequence, "batch": current_batch, "spec_hash": digest(spec)}
        _atomic_json(output / "calls" / f"{sequence:08d}.json", _signed(row))
        calls.append(row)

    def show():
        if progress is not None:
            progress({
                "kind": "evaluation", "category": category,
                "examples_done": min(len(batches) * size, len(examples)),
                "total_examples": len(examples), "batches_done": len(batches),
                "total_batches": total_batches, "actual_model_calls": len(calls),
                "elapsed_seconds": sum(b["measurement"]["elapsed_seconds"] for b in batches),
                "output": str(output.resolve()),
            })

    show()
    # Reconstructing a fully committed evaluation after a summary-write crash
    # requires no model hook and performs no model work.
    if len(batches) < total_batches:
        interrupted()
        hook = model.register_forward_pre_hook(reserve)
        try:
            for current_batch in range(len(batches), total_batches):
                interrupted()
                before = len(calls)
                selected = examples[current_batch * size : (current_batch + 1) * size]
                rows, measurement = score_examples(model, tokenizer, selected, config, device)
                if len(calls) - before != 1 or measurement["model_calls"] != 1:
                    raise RuntimeError("Shared scorer must invoke the model exactly once per batch")
                _validate_rows(rows, selected)
                batch = {
                    "batch": current_batch, "spec_hash": digest(spec),
                    "call_sequence": calls[-1]["sequence"], "records": rows,
                    "records_hash": digest(rows), "measurement": measurement,
                }
                _atomic_json(
                    output / "batches" / f"{current_batch:06d}.json", _signed(batch)
                )
                batches.append(batch)
                show()
                interrupted()
        finally:
            hook.remove()
    summary = _summary(spec, calls, batches)
    _atomic_json(output / "summary.json", _signed(summary))
    return summary
