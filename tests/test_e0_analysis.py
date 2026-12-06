import copy
import json
import math
import statistics

import pytest

from cs182_project.core import digest, write_json
from cs182_project.e0_analysis import (
    commit_selection,
    generate_combined_report,
    generate_method_report,
    sample_summary,
    select_rate,
)
from cs182_project.training_state import file_sha256


def trial(i, rate, accuracy=.5, loss=.7, *, intermediate=.9):
    return {
        "status": "complete", "task_id": f"trial_{i}", "rate": rate,
        "counters": {"training_forwards": 20}, "calls_per_step": 2,
        "history": [
            {"training_forwards": 0, "accuracy": intermediate, "loss": .1, "update": 0},
            {"training_forwards": 20, "accuracy": accuracy, "loss": loss, "update": 10},
        ],
    }


def test_final_only_selection_ties_and_immutability(tmp_path):
    trials = [trial(0, 1e-7 / 3, .6, .9), trial(1, 1e-7, .7, .8), trial(2, 3e-7, .7, .7)]
    chosen = commit_selection(tmp_path / "selection.json", trials, budget=20, study_id="fixture")
    assert chosen["chosen_rate"] == 3e-7
    assert select_rate(list(reversed(trials)), budget=20, study_id="fixture") == chosen
    trials[1]["history"][-1]["loss"] = .7
    assert select_rate(trials, budget=20)["chosen_rate"] == 1e-7
    trials[0]["history"][-1].update(accuracy=.7, loss=.7)
    assert select_rate(trials, budget=20)["chosen_rate"] == 1e-7 / 3
    with pytest.raises(ValueError, match="Immutable"):
        commit_selection(tmp_path / "selection.json", trials, budget=20, study_id="fixture")
    trials[0]["status"] = "interrupted"
    with pytest.raises(ValueError, match="completed"):
        select_rate(trials, budget=20)


def test_recovery_remainder_is_recorded_without_free_extension():
    trials = [trial(i, rate) for i, rate in enumerate((.1, .2, .3))]
    trials[0]["counters"]["training_forwards"] = 19
    trials[0]["history"][-1]["training_forwards"] = 19
    assert select_rate(trials, budget=20)["candidates"][0]["unused_training_budget"] == 1
    trials[0]["counters"]["training_forwards"] = 18
    with pytest.raises(ValueError, match="exhaust"):
        select_rate(trials, budget=20)


def make_method(root, method, shift=0):
    root.mkdir(parents=True)
    write_json(root / "study.json", {"identity": {"foundation": "fixture",
        "manifest_sha256": "frozen", "protocol": {"budget": 20}, "device": "cpu",
        "model_sha256": "tiny"}})
    trials = [trial(i, rate) for i, rate in enumerate((.1, .2, .3))]
    for i, record in enumerate(trials):
        write_json(root / "tasks" / f"trial_{i}" / "complete.json", record)
    commit_selection(root / "selection.json", trials, budget=20, study_id="fixture")
    checkpoint = root / "checkpoint.pt"
    checkpoint.write_bytes(b"fixture checkpoint bytes, never a model")
    ref = {"path": str(checkpoint), "sha256": file_sha256(checkpoint)}
    for seed in range(5):
        history = [{"training_forwards": forwards, "update": forwards // 2,
                    "accuracy": .5 + seed / 100 + shift, "loss": .7}
                   for forwards in (0, 20)]
        record = {
            "status": "complete", "task_id": f"{method}-seed-{seed}", "seed": seed,
            "rate": .1, "history": history, "best": history[0],
            "counters": {"training_forwards": 20, "successful_updates": 10,
                         "failed_attempts": seed},
            "identity": {"method": method, "seed": seed},
            "best_checkpoint": ref, "final_checkpoint": ref,
            "summary": {"elapsed_seconds": 1, "lineage": {"kind": "fresh_pretrained"}},
        }
        write_json(root / "tasks" / f"seed_{seed}" / "complete.json", record)
        write_json(root / "tests" / f"seed_{seed}" / "summary.json", {
            "status": "complete", "accuracy": .5 + seed / 100 + shift, "loss": .7 - shift,
            "identity": {"checkpoint_sha256": ref["sha256"]}, "records_hash": digest(seed),
            "actual_model_calls": 3, "committed_batches": 3,
        })


def test_method_and_combined_evidence_and_sample_std(tmp_path):
    make_method(tmp_path / "mezo", "mezo")
    first = generate_method_report(tmp_path / "mezo", method="mezo")
    assert first["summaries"]["test_accuracy"]["sample_std"] == statistics.stdev(
        [.5, .51, .52, .53, .54])
    assert first["full_run_counters"]["failed_attempts"] == 10
    assert generate_combined_report(tmp_path)["status"] == "pending"
    assert not (tmp_path / "E0_REPORT.md").exists()
    make_method(tmp_path / "zomuon", "zomuon", shift=.1)
    generate_method_report(tmp_path / "zomuon", method="zomuon")
    combined = generate_combined_report(tmp_path)
    assert combined["status"] == "complete"
    assert all(row["accuracy_difference_zomuon_minus_mezo"] == pytest.approx(.1)
               for row in combined["paired_seeds"])
    before = (tmp_path / "E0_RESULTS.json").read_bytes()
    generate_combined_report(tmp_path)
    assert (tmp_path / "E0_RESULTS.json").read_bytes() == before
    assert "Actual charged training forwards" in (tmp_path / "E0_validation_loss.svg").read_text()
    assert "significance threshold" in (tmp_path / "E0_REPORT.md").read_text()
    assert (tmp_path / "mezo" / "seeds.csv").is_file()


def test_rejects_missing_seed_modified_checkpoint_and_bad_identity(tmp_path):
    make_method(tmp_path / "mezo", "mezo")
    test_path = tmp_path / "mezo/tests/seed_1/summary.json"
    summary = json.loads(test_path.read_text())
    damaged = copy.deepcopy(summary)
    damaged["identity"]["checkpoint_sha256"] = "wrong"
    write_json(test_path, damaged)
    with pytest.raises(ValueError, match="different selected"):
        generate_method_report(tmp_path / "mezo")
    write_json(test_path, summary)
    (tmp_path / "mezo/checkpoint.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="modified authoritative"):
        generate_method_report(tmp_path / "mezo")
    with pytest.raises(ValueError, match="exactly five"):
        sample_summary([1, 2])
    with pytest.raises(ValueError):
        sample_summary([1, 2, 3, 4, math.nan])


def test_signed_records_and_cross_study_mismatch(tmp_path):
    for method in ("mezo", "zomuon"):
        make_method(tmp_path / method, method)
        for path in (tmp_path / method).glob("tasks/*/complete.json"):
            record = json.loads(path.read_text())
            write_json(path, {**record, "record_sha256": digest(record)})
        for path in (tmp_path / method).glob("tests/*/summary.json"):
            record = json.loads(path.read_text())
            write_json(path, {**record, "payload_sha256": digest(record)})
    assert generate_combined_report(tmp_path)["status"] == "complete"
    path = tmp_path / "zomuon/study.json"
    study = json.loads(path.read_text())
    study["identity"]["manifest_sha256"] = "different"
    write_json(path, study)
    with pytest.raises(ValueError, match="different manifest_sha256"):
        generate_combined_report(tmp_path)
