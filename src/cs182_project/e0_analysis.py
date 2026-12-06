"""Selection and regenerable E0 reports derived only from saved task evidence."""

from __future__ import annotations

import csv
import html
import json
import math
import statistics
from pathlib import Path

from .core import canonical_json, digest
from .e0_storage import atomic_json
from .trainer import read_ledger
from .training_state import file_sha256


def _metrics(row: dict) -> dict:
    metrics = {key: row[key] for key in ("accuracy", "loss")}
    if not all(math.isfinite(value) for value in metrics.values()) or not (
        0 <= metrics["accuracy"] <= 1
    ):
        raise ValueError("Saved metrics must be finite with accuracy in [0, 1]")
    return metrics


def select_rate(trials: list[dict], *, budget: int = 2000, study_id: str = "") -> dict:
    """Choose final trial accuracy, then loss, then smaller unrounded rate.

    Recovery may consume the final partial step budget without retaining weights
    at exactly ``budget``. The final validation is still the only eligible row;
    charged/recovery counters and actual final position remain in the evidence.
    """
    if len(trials) != 3 or len({trial["rate"] for trial in trials}) != 3:
        raise ValueError("Rate selection requires exactly three distinct completed trials")
    candidates = []
    for trial in sorted(trials, key=lambda item: item["rate"]):
        if trial.get("status") != "complete" or not trial.get("history"):
            raise ValueError("Selection requires completed trial validation evidence")
        rate = trial["rate"]
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Trial rate must be positive and finite")
        final = trial["history"][-1]
        charged = trial["counters"]["training_forwards"]
        unused = budget - charged
        step_cost = trial.get("calls_per_step", trial.get("identity", {}).get(
            "spec", {}).get("calls_per_step", 5))
        if unused < 0 or unused >= step_cost:
            raise ValueError("Trial did not exhaust its approved training-call budget")
        if final["training_forwards"] != charged:
            raise ValueError("Final trial validation does not describe terminal charged budget")
        candidates.append({
            "task_id": trial["task_id"], "rate": rate, "final": _metrics(final),
            "final_training_forwards": final["training_forwards"],
            "unused_training_budget": unused, "input_hash": digest(trial),
        })
    winner = min(candidates, key=lambda row: (
        -row["final"]["accuracy"], row["final"]["loss"], row["rate"]))
    return {
        "schema": "e0-selection-v1", "study_id": study_id, "budget": budget,
        "criterion": "final trial accuracy, lower final loss, smaller learning rate",
        "chosen_rate": winner["rate"], "chosen_task_id": winner["task_id"],
        "candidates": candidates, "input_hashes": [row["input_hash"] for row in candidates],
    }


def commit_selection(path: Path, trials: list[dict], *, budget: int = 2000,
                     study_id: str = "") -> dict:
    """An existing selection must reproduce exactly; never silently revise it."""
    selected = select_rate(trials, budget=budget, study_id=study_id)
    if path.exists():
        if json.loads(path.read_text()) != selected:
            raise ValueError("Immutable selection evidence changed; restore the matching study")
    else:
        atomic_json(path, selected)
    return selected


def sample_summary(values: list[float]) -> dict:
    if len(values) != 5 or not all(math.isfinite(value) for value in values):
        raise ValueError("E0 summaries require exactly five finite seed values")
    return {"values": values, "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values), "n": len(values)}


def _read(path: Path) -> dict:
    record = json.loads(path.read_text())
    for seal in ("record_sha256", "payload_sha256"):
        if seal in record:
            expected = record.pop(seal)
            if digest(record) != expected:
                raise ValueError(f"Saved evidence integrity failure: {path}")
    return record


def _checkpoint(record: dict) -> dict:
    if not isinstance(record, dict) or not {"path", "sha256"}.issubset(record):
        raise ValueError("Checkpoint reference must contain path and sha256")
    path = Path(record["path"])
    if not path.is_file() or file_sha256(path) != record["sha256"]:
        raise ValueError(f"Missing or modified authoritative checkpoint: {path}")
    return record


def method_evidence(root: Path, *, method: str | None = None) -> dict:
    """Validate saved seed membership and selection inputs without model calls."""
    selection = _read(root / "selection.json")
    method = root.name if method is None else method
    if method not in ("mezo", "zomuon"):
        raise ValueError("Unknown E0 method")
    study = _read(root / "study.json") if (root / "study.json").exists() else {}
    study_id = study.get("study_id")
    if study_id is not None and selection["study_id"] != study_id:
        raise ValueError("Selection belongs to a different study")
    trials = [_read(root / "tasks" / f"trial_{i}" / "complete.json") for i in range(3)]
    if study_id is not None and any(row.get("identity", {}).get("study_id") != study_id
                                    for row in trials):
        raise ValueError("Trial evidence belongs to a different study")
    foundation = study.get("identity", {}).get("foundation")
    held_out = None
    if isinstance(foundation, dict):
        from .data import load_examples

        held_out = load_examples("sst2", "held_out", foundation)
    expected = select_rate(trials, budget=selection["budget"], study_id=selection["study_id"])
    if selection != expected:
        raise ValueError("Saved selection does not reproduce from completed trials")
    seeds = []
    for seed in range(5):
        task = _read(root / "tasks" / f"seed_{seed}" / "complete.json")
        test = _read(root / "tests" / f"seed_{seed}" / "summary.json")
        if study_id is not None and task.get("identity", {}).get("study_id") != study_id:
            raise ValueError("Full seed belongs to a different study")
        if task.get("status") != "complete" or task.get("seed") != seed:
            raise ValueError(f"Seed {seed} is incomplete or has mismatched identity")
        if task["rate"] != selection["chosen_rate"] or not task.get("history"):
            raise ValueError("Full seed rate/history disagrees with selected configuration")
        selected = _checkpoint(task["best_checkpoint"])
        final_checkpoint = _checkpoint(task["final_checkpoint"])
        # Workflow owns strict per-batch membership verification; reports bind its
        # summary to task/checkpoint identities and preserve all evidence hashes.
        identity = test.get("identity", {})
        checkpoint_hash = identity.get(
            "checkpoint_sha256", identity.get("checkpoint", {}).get("sha256"))
        if checkpoint_hash != selected["sha256"]:
            raise ValueError("Test summary scored a different selected checkpoint")
        if study_id is not None and identity.get("study_id") != study_id:
            raise ValueError("Test evidence belongs to a different study")
        if held_out is not None:
            from .e0_evaluation import verify_evaluation

            verified = verify_evaluation(root / "tests" / f"seed_{seed}", held_out,
                                         foundation, identity, category="test")
            if verified is None or verified != test:
                raise ValueError("Test evidence does not match complete authoritative batches")
        if not test.get("records_hash"):
            raise ValueError("Test summary lacks authoritative record hash")
        final = task["history"][-1]
        best = task["best"]
        _metrics(best)
        _metrics(final)
        _metrics(test)
        if test.get("status") != "complete":
            raise ValueError("Test evidence is not complete")
        seeds.append({
            "seed": seed, "task_id": task["task_id"], "identity": task["identity"],
            "task_hash": digest(task), "test_hash": digest(test), "rate": task["rate"],
            "selected_validation": best, "final_validation": final,
            "test": test, "best_checkpoint": selected, "final_checkpoint": final_checkpoint,
            "counters": task["counters"], "history": task["history"],
            "timing": {key: value for key, value in task.get("summary", {}).items()
                       if "seconds" in key},
            "lineage": task.get("summary", {}).get("lineage"),
            "ledgers": task.get("ledgers", []),
        })
    summaries = {f"{stage}_{metric}": sample_summary([
        row[stage][metric] for row in seeds])
        for stage in ("selected_validation", "final_validation", "test")
        for metric in ("accuracy", "loss")}
    counters = {key: sum(row["counters"].get(key, 0) for row in seeds)
                for key in set().union(*(row["counters"] for row in seeds))}
    trial_counters = {key: sum(row["counters"].get(key, 0) for row in trials)
                      for key in set().union(*(row["counters"] for row in trials))}
    return {
        "schema": "e0-method-results-v1", "status": "complete", "method": method,
        "selection": selection, "study": study, "trials": trials, "seeds": seeds,
        "summaries": summaries,
        "full_run_counters": counters, "trial_counters": trial_counters,
        "test_actual_model_calls": sum(row["test"]["actual_model_calls"] for row in seeds),
        "source_evidence_hashes": {"selection": digest(selection),
                                   "trials": [digest(row) for row in trials]},
        "memory_limitations": "Allocation samples are post-call, not MPS peaks; process RSS "
                               "includes initialization. Timing varies with saving and refresh.",
        "interpretation": "Five seeds describe observed variation; sample standard deviations "
                          "are not significance thresholds and do not establish equivalence.",
        "e1_reuse": "Reuse these exact selected settings, seeds 0-2, checkpoints and test "
                    "records; preserve all immutable identities.",
    }


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _svg(path: Path, series: list[tuple[str, list[tuple[float, float]]]], title: str,
         ylabel: str) -> None:
    """Dependency-free seed-labelled plot with an explicit actual-call x axis."""
    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c",
              "#0891b2", "#be185d", "#65a30d", "#4f46e5", "#854d0e"]
    points = [point for _, values in series for point in values]
    if not points:
        return
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError("Cannot plot non-finite curve")
    xmax = max(1, max(x for x, _ in points))
    ymin, ymax = min(y for _, y in points), max(y for _, y in points)
    padding = max((ymax - ymin) * .08, .01)
    ymin, ymax = ymin - padding, ymax + padding
    width, height, left, top, plotw, ploth = 920, 470, 75, 50, 610, 340
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#111827">',
        f'<text x="75" y="25" font-size="18">{html.escape(title)}</text>',
        '<text x="265" y="445">Actual charged training forwards</text>',
        f'<text transform="translate(20,300) rotate(-90)">{html.escape(ylabel)}</text>',
    ]
    for i in range(5):
        fraction = i / 4
        x, y = left + plotw * fraction, top + ploth * (1 - fraction)
        elements += [
            f'<path d="M {left} {y} H {left + plotw}" stroke="#e5e7eb"/>',
            f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">'
            f'{ymin + (ymax - ymin) * fraction:.4g}</text>',
            f'<text x="{x}" y="{top + ploth + 22}" text-anchor="middle">'
            f'{xmax * fraction:g}</text>',
        ]
    for i, (label, values) in enumerate(series):
        color = colors[i % len(colors)]
        coordinates = " ".join(f"{left + x / xmax * plotw:.2f},"
                               f"{top + (ymax - y) / (ymax - ymin) * ploth:.2f}"
                               for x, y in values)
        elements += [f'<polyline points="{coordinates}" fill="none" '
                     f'stroke="{color}" stroke-width="1.8"/>',
                     f'<text x="710" y="{65 + i * 25}" fill="{color}">'
                     f'{html.escape(label)}</text>']
    elements += ['</g></svg>']
    path.write_text("\n".join(elements) + "\n")


def _curve_rows(evidence: dict) -> list[dict]:
    return [{"seed": seed["seed"], "training_forwards": row["training_forwards"],
             "update": row["update"], "accuracy": row["accuracy"], "loss": row["loss"]}
            for seed in evidence["seeds"] for row in seed["history"]]



def _training_rows(evidence: dict) -> list[dict]:
    """Keep every completed step observation, with attempt identity and raw scalars.

    A hard recovery can discard a successful weight trajectory after a periodic
    checkpoint. Those observations remain charged evidence, not retained weights.
    """
    rows = []
    for seed in evidence["seeds"]:
        for segment, reference in enumerate(seed.get("ledgers", [])):
            ledger = _checkpoint(reference)
            records, _ = read_ledger(Path(ledger["path"]))
            for event in records:
                if event["kind"] != "step":
                    continue
                loss = event.get("loss_center")
                loss_kind = "shared center"
                if loss is None and "loss_plus" in event and "loss_minus" in event:
                    loss = (event["loss_plus"] + event["loss_minus"]) / 2
                    loss_kind = "mean of positive/negative probes"
                rows.append({
                    "seed": seed["seed"], "attempt_segment": segment,
                    "ledger_path": ledger["path"], "ledger_sequence": event["sequence"],
                    "training_forwards": event["training_forwards"], "update": event["update"],
                    "loss": loss, "loss_kind": loss_kind,
                    "batch_size": event.get("batch_size"),
                    "elapsed_seconds": event.get("elapsed_seconds"),
                    "raw_step_json": canonical_json(event),
                })
    return rows


def _runtime_summary(evidence: dict) -> dict:
    totals = {"training_step_seconds": 0.0, "validation_seconds": 0.0,
              "checkpoint_save_seconds": 0.0, "basis_refresh_seconds": 0.0,
              "checkpoint_saves": 0, "completed_step_observations": 0}
    memory = {}
    seen = set()
    for task in evidence["seeds"] + evidence.get("trials", []):
        for reference in task.get("ledgers", []):
            if reference["sha256"] in seen:
                continue
            seen.add(reference["sha256"])
            records, _ = read_ledger(Path(_checkpoint(reference)["path"]))
            for event in records:
                if event["kind"] == "step":
                    totals["training_step_seconds"] += event.get("elapsed_seconds", 0)
                    totals["basis_refresh_seconds"] += event.get("basis_refresh_seconds", 0)
                    totals["completed_step_observations"] += 1
                    for key, value in event.get("memory", {}).items():
                        if key != "system_available_bytes":
                            memory[key] = max(memory.get(key, 0), value)
                elif event["kind"] == "validation":
                    totals["validation_seconds"] += event.get(
                        "validation_elapsed_seconds", event.get("elapsed_seconds", 0))
                elif (event["kind"] == "checkpoint" and not event.get("rotation")
                      and event.get("elapsed_seconds") is not None):
                    totals["checkpoint_save_seconds"] += event["elapsed_seconds"]
                    totals["checkpoint_saves"] += 1
                elif event["kind"] == "checkpoint_registry":
                    totals["checkpoint_save_seconds"] += event.get("elapsed_seconds", 0)
    totals["post_call_memory_max_samples_bytes"] = memory
    totals["test_committed_scorer_seconds"] = sum(
        seed["test"].get("elapsed_seconds", 0) for seed in evidence["seeds"])
    return totals

def generate_method_report(root: Path, *, method: str | None = None) -> dict:
    evidence = method_evidence(root, method=method)
    evidence["runtime_summary"] = _runtime_summary(evidence)
    atomic_json(root / "results.json", evidence)
    rows = [{
        "seed": row["seed"], "rate": row["rate"],
        "selected_validation_accuracy": row["selected_validation"]["accuracy"],
        "selected_validation_loss": row["selected_validation"]["loss"],
        "selected_training_forwards": row["selected_validation"]["training_forwards"],
        "final_validation_accuracy": row["final_validation"]["accuracy"],
        "final_validation_loss": row["final_validation"]["loss"],
        "test_accuracy": row["test"]["accuracy"], "test_loss": row["test"]["loss"],
        "training_forwards": row["counters"]["training_forwards"],
        "successful_updates": row["counters"]["successful_updates"],
        "test_actual_model_calls": row["test"]["actual_model_calls"],
        "task_id": row["task_id"], "best_checkpoint_sha256": row["best_checkpoint"]["sha256"],
        "final_checkpoint_sha256": row["final_checkpoint"]["sha256"],
    } for row in evidence["seeds"]]
    _csv(root / "seeds.csv", rows)
    _csv(root / "validation_curves.csv", _curve_rows(evidence))
    training = _training_rows(evidence)
    if training:
        _csv(root / "training_curves.csv", training)
        series = []
        for seed in range(5):
            for segment in sorted({row["attempt_segment"] for row in training
                                   if row["seed"] == seed}):
                values = [(row["training_forwards"], row["loss"]) for row in training
                          if row["seed"] == seed and row["attempt_segment"] == segment
                          and row["loss"] is not None]
                series.append((f"seed {seed} attempt {segment}", values))
        _svg(root / "training_loss.svg", series,
             f"{evidence['method']} training probe losses (all attempts)", "probe loss")
    search = [{"rate": row["rate"], **row["final"], "task_id": row["task_id"],
               "input_hash": row["input_hash"]} for row in evidence["selection"]["candidates"]]
    _csv(root / "search.csv", search)
    for metric in ("accuracy", "loss"):
        _svg(root / f"validation_{metric}.svg", [
            (f"seed {row['seed']}", [(v["training_forwards"], v[metric]) for v in row["history"]])
            for row in evidence["seeds"]], f"{evidence['method']} validation {metric}", metric)
    lines = [f"# {evidence['method']} E0 results", "", "Status: method complete.", "",
             f"Selected rate: `{evidence['selection']['chosen_rate']!r}`. "
             f"Selection uses {evidence['selection']['criterion']}.", "",
             "## Validation-only rate selection", "",
             "| Rate | Final accuracy | Final loss | Task |", "| ---: | ---: | ---: | --- |"]
    lines += [f"| {row['rate']!r} | {row['accuracy']:.6f} | {row['loss']:.6f} | "
              f"{row['task_id']} |" for row in search]
    lines += ["", "## Five fresh seeds and held-out outcomes", "",
              "| Seed | Selected val accuracy | Final val accuracy | Test accuracy | Test loss |",
              "| ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {row['seed']} | {row['selected_validation_accuracy']:.6f} | "
              f"{row['final_validation_accuracy']:.6f} | {row['test_accuracy']:.6f} | "
              f"{row['test_loss']:.6f} |" for row in rows]
    lines += ["", "| Quantity | Mean | Sample std (n=5) |", "| --- | ---: | ---: |"]
    lines += [f"| {key} | {value['mean']:.6f} | {value['sample_std']:.6f} |"
              for key, value in evidence["summaries"].items()]
    lines += ["", "## Accounting, identity and reuse", "",
              f"Full-run counters: `{canonical_json(evidence['full_run_counters'])}`.", "",
              f"Trial counters: `{canonical_json(evidence['trial_counters'])}`.", "",
              f"Actual held-out calls including attempted/replayed work: "
              f"{evidence['test_actual_model_calls']}.", "",
              "Full source/config/run/checkpoint identities, timings and recovery lineage are in "
              "[results.json](results.json); scalar curves are in "
              "[validation_curves.csv](validation_curves.csv). Raw completed training-step "
              "scalars, minibatch sizes and attempt segment identities are in "
              "`training_curves.csv` when step ledgers are available. Training losses are "
              "MeZO's mean of two probes or ZO-Muon's shared center. A crash may discard "
              "some completed-step weights; their raw observations remain charged evidence, "
              "and separate attempt segments must not be treated as one retained trajectory.", "",
              evidence["memory_limitations"], "", evidence["interpretation"], "",
              evidence["e1_reuse"], "",
              "![Validation accuracy](validation_accuracy.svg)", "",
              "![Validation loss](validation_loss.svg)", ""]
    if training:
        lines += ["![Training probe losses by attempt](training_loss.svg)", ""]
    lines += ["## Measured timing and allocation samples", "",
              "Timings sum durable observations across trials, full seeds and all attempt "
              "segments, including "
              "discarded weight work. Basis refresh time is included in step time and "
              "must not be added a second time. Test scorer time excludes failed calls "
              "and loading. Save time covers measured checkpoint saves, not every "
              "filesystem/progress operation.", "",
              f"`{canonical_json(evidence['runtime_summary'])}`", "",
              "Combined comparison: " + ("ready; see [E0_REPORT.md](../E0_REPORT.md)."
                  if (root.parent / ("zomuon" if evidence["method"] == "mezo" else "mezo")
                      / "complete.json").exists()
                  else "pending the other method; this method is complete."), ""]
    (root / "REPORT.md").write_text("\n".join(lines))
    return evidence


def generate_combined_report(parent: Path) -> dict:
    """Never infer completion from a report or manufacture absent method metrics."""
    roots = {method: parent / method for method in ("mezo", "zomuon")}
    needed = [root / "selection.json" for root in roots.values()]
    needed += [root / "tasks" / f"{kind}_{i}" / "complete.json"
               for root in roots.values() for kind, count in (("trial", 3), ("seed", 5))
               for i in range(count)]
    needed += [root / "tests" / f"seed_{i}" / "summary.json"
               for root in roots.values() for i in range(5)]
    if any(not path.is_file() for path in needed):
        return {"status": "pending", "reason": "Both complete method studies are required"}
    studies = {method: _read(root / "study.json") for method, root in roots.items()}
    shared_keys = ("foundation", "manifest_sha256", "protocol", "device", "model_sha256",
                   "source", "torch", "packages", "platform")
    for key in shared_keys:
        if studies["mezo"]["identity"].get(key) != studies["zomuon"]["identity"].get(key):
            raise ValueError(f"Cannot combine studies with different {key} identities")
    methods = {method: method_evidence(root, method=method) for method, root in roots.items()}
    for method, evidence in methods.items():
        evidence["study"] = studies[method]
    paired = [{"seed": seed,
               "mezo_test_accuracy": methods["mezo"]["seeds"][seed]["test"]["accuracy"],
               "zomuon_test_accuracy": methods["zomuon"]["seeds"][seed]["test"]["accuracy"],
               "accuracy_difference_zomuon_minus_mezo": (
                   methods["zomuon"]["seeds"][seed]["test"]["accuracy"]
                   - methods["mezo"]["seeds"][seed]["test"]["accuracy"]),
               "loss_difference_zomuon_minus_mezo": (
                   methods["zomuon"]["seeds"][seed]["test"]["loss"]
                   - methods["mezo"]["seeds"][seed]["test"]["loss"])}
              for seed in range(5)]
    result = {"status": "complete", "methods": methods, "paired_seeds": paired,
              "paired_summaries": {key: sample_summary([row[key] for row in paired]) for key in (
                  "accuracy_difference_zomuon_minus_mezo", "loss_difference_zomuon_minus_mezo")}}
    atomic_json(parent / "E0_RESULTS.json", result)
    _csv(parent / "E0_PAIRED.csv", paired)
    lines = ["# E0 baseline comparison", "", "Both baseline workflows are complete.", "",
             "Validation determined rates/checkpoints before each method's held-out scoring.", "",
             "| Method | Selected rate | Test accuracy mean ± sample std | "
             "Test loss mean ± sample std |",
             "| --- | ---: | ---: | ---: |"]
    for method, evidence in methods.items():
        acc, loss = (evidence["summaries"][f"test_{key}"] for key in ("accuracy", "loss"))
        lines.append(f"| {method} | {evidence['selection']['chosen_rate']!r} | "
                     f"{acc['mean']:.6f} ± {acc['sample_std']:.6f} | "
                     f"{loss['mean']:.6f} ± {loss['sample_std']:.6f} |")
    lines += ["", "## Paired seed outcomes", "",
              "| Seed | MeZO test accuracy | ZO-Muon test accuracy | "
              "ZO-Muon − MeZO accuracy | Loss difference |",
              "| ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {row['seed']} | {row['mezo_test_accuracy']:.6f} | "
              f"{row['zomuon_test_accuracy']:.6f} | "
              f"{row['accuracy_difference_zomuon_minus_mezo']:.6f} | "
              f"{row['loss_difference_zomuon_minus_mezo']:.6f} |" for row in paired]
    for key, stats in result["paired_summaries"].items():
        lines += ["", f"{key}: mean {stats['mean']:.6f}; sample std {stats['sample_std']:.6f}."]
    lines += ["", "Five paired seeds describe observed variability; they do not establish "
              "equivalence. A sample standard deviation is not a significance threshold.", "",
              "[Machine-readable identities and results](E0_RESULTS.json) preserve source, "
              "task, checkpoint and test-record hashes. [MeZO report](mezo/REPORT.md), "
              "[ZO-Muon report](zomuon/REPORT.md). Reuse the frozen seeds 0-2 and their existing "
              "test results in E1.", ""]
    for metric in ("accuracy", "loss"):
        _svg(parent / f"E0_validation_{metric}.svg", [
            (f"{method} seed {row['seed']}", [(v["training_forwards"], v[metric])
                                            for v in row["history"]])
            for method, evidence in methods.items() for row in evidence["seeds"]],
            f"E0 validation {metric}", metric)
        lines += [f"![Comparative validation {metric}](E0_validation_{metric}.svg)", ""]
    (parent / "E0_REPORT.md").write_text("\n".join(lines))
    return result
