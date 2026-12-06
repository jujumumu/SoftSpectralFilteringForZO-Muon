"""Scientific-data checks for the standalone figure generator; no model imports."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/generate_figures.py"
spec = importlib.util.spec_from_file_location("paper_figures", SCRIPT)
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)


@pytest.fixture
def learning():
    return [{"config": method, "seed": str(seed), "training_forwards": str(position),
             "accuracy": str(.6 + .1 * seed), "loss": str(.4 + .1 * seed)}
            for method in figures.METHODS for seed in (0, 1, 2)
            for position in range(0, 20001, 1000)]


def test_learning_uses_sample_sd_and_percentage_units(learning):
    points, summary = figures.learning_data(list(reversed(learning)))
    assert len(points) == 189
    assert len(summary) == 63
    assert summary[0]["accuracy_percent_mean"] == pytest.approx(70)
    assert summary[0]["accuracy_percent_sample_sd"] == pytest.approx(10)
    assert summary[0]["candidate_ce_sample_sd"] == pytest.approx(.1)


@pytest.mark.parametrize("change", ["duplicate", "missing", "extra_seed", "nan", "out_of_range"])
def test_invalid_learning_data_is_not_silently_averaged(learning, change):
    if change == "duplicate":
        learning.append(learning[0].copy())
    elif change == "missing":
        learning.pop()
    elif change == "extra_seed":
        learning[0]["seed"] = "3"
    else:
        learning[0]["accuracy"] = "nan" if change == "nan" else "1.1"
    with pytest.raises(ValueError):
        figures.learning_data(learning)


def endpoint_rows():
    followup = [{"key": f"variance_c{c}", "row_type": "seed", "seed": str(seed),
                 "status": "complete", "target_forwards": "20000",
                 "selected_position": "20000", "accuracy": str(.8 + .01 * (seed - 6)),
                 "loss": ".3"} for c in (4, 8, 16) for seed in (6, 7)]
    confirmation = [{"condition": f"variance_c{c}", "seed": "8",
                     "endpoint_training_forwards": "20000",
                     "endpoint_validation_accuracy": ".82", "endpoint_validation_ce": ".3"}
                    for c in (4, 8, 16)]
    return followup, confirmation


def test_damping_does_not_count_precomputed_means_as_extra_seeds():
    followup, confirmation = endpoint_rows()
    followup.append({"row_type": "mean_sample_sd", "key": "variance_c4", "accuracy": "1"})
    points, summary = figures.damping_data(followup, confirmation)
    assert len(points) == 9
    assert summary[0]["validation_accuracy_percent_mean"] == pytest.approx(81)
    assert summary[0]["validation_accuracy_percent_sample_sd"] == pytest.approx(1)
    assert {p["seed"] for p in points} == {6, 7, 8}


@pytest.mark.parametrize("change", ["best_checkpoint", "short_run", "duplicate", "missing"])
def test_damping_requires_complete_fixed_endpoints(change):
    followup, confirmation = endpoint_rows()
    if change == "best_checkpoint":
        followup[0]["selected_position"] = "16000"
    elif change == "short_run":
        confirmation[0]["endpoint_training_forwards"] = "6000"
    elif change == "duplicate":
        confirmation.append(confirmation[0].copy())
    else:
        followup.pop()
    with pytest.raises(ValueError):
        figures.damping_data(followup, confirmation)


def timing_rows():
    return [{"key": method, "seed": "7", "status": "complete",
             "window_start_exclusive": "6000", "window_end_inclusive": "20000",
             "observed_steps": "2800", "retained_observed_steps": "2800",
             "discarded_observed_steps": "0", "replayed_update_positions": "0",
             "step_seconds_per_forward": json.dumps({"observed": 2800, "mean": value,
                                                      "sum": value * 2800})}
            for method, value in [("variance_c8", .34), ("energy_shape_c8", .29)]]


def test_timing_is_one_matching_seed_not_an_average_over_incompatible_rows():
    rows = timing_rows()
    extra = copy.deepcopy(rows[0])
    extra.update(seed="6", window_start_exclusive="20000", observed_steps="0")
    points = figures.timing_data([extra] + rows)
    assert len(points) == 2
    assert all(point["seed"] == 7 for point in points)
    assert points[0]["mean_step_seconds_per_training_forward"] == .34


@pytest.mark.parametrize("field,value", [("window_start_exclusive", "0"),
                                        ("discarded_observed_steps", "1"),
                                        ("observed_steps", "2799")])
def test_noncomparable_timing_is_rejected(field, value):
    rows = timing_rows()
    rows[0][field] = value
    with pytest.raises(ValueError):
        figures.timing_data(rows)


def test_timing_checks_summary_arithmetic():
    rows = timing_rows()
    rows[0]["step_seconds_per_forward"] = json.dumps({"observed": 2800, "mean": .34, "sum": 1})
    with pytest.raises(ValueError, match="mean/sum/count"):
        figures.timing_data(rows)


def test_cli_rejects_output_inside_raw_results_before_writing(tmp_path):
    with pytest.raises(SystemExit) as error:
        figures.main(["--repo-root", str(tmp_path), "--output-dir", str(tmp_path / "results/new")])
    assert error.value.code == 2
    assert not (tmp_path / "results").exists()


def training_rows():
    return [
        {"config": method, "seed": str(seed), "attempt_segment": "0", "update": str(u),
         "training_forwards": str(u * cost), "batch_size": str(8 if u % 63 == 0 else 16),
         "loss_kind": "mean of positive/negative probes" if method == "mezo" else "shared center",
         "loss": str(seed + (5 if u % 63 == 0 else 1))}
        for method in figures.TRAINING_METHODS for seed in (0, 1, 2)
        for cost in (2 if method == "mezo" else 5,) for u in range(1, 320 // cost + 1)
    ]


def test_training_bins_keep_step_endpoints_and_weight_short_minibatches():
    points, summary = figures.training_data(training_rows(), budget=320, bin_width=10)
    assert points[0]["n_steps"] == 5  # updates ending at 2, 4, 6, 8 and 10
    assert points[0]["end_inclusive"] == 10
    assert points[0]["candidate_ce_weighted_mean"] == 1
    first_center = next(row for row in points if row["method"] == "zomuon")
    assert first_center["n_steps"] == 2
    assert first_center["loss_measurement"] == "unperturbed_center"
    last_center = next(row for row in points if row["method"] == "zomuon"
                       and row["seed"] == 0 and row["end_inclusive"] == 320)
    assert last_center["n_example_observations"] == 24
    assert last_center["candidate_ce_weighted_mean"] == pytest.approx((8 * 5 + 16) / 24)
    last_summary = next(row for row in summary if row["method"] == "zomuon"
                        and row["end_inclusive"] == 320)
    assert last_summary["candidate_ce_mean"] == pytest.approx((8 * 5 + 16) / 24 + 1)
    assert last_summary["candidate_ce_sample_sd"] == pytest.approx(1)


@pytest.mark.parametrize("change", ["duplicate", "missing", "replay", "wrong_loss", "bad_position"])
def test_training_rejects_incomplete_or_noncomparable_input(change):
    rows = training_rows()
    if change == "duplicate":
        rows.append(rows[0].copy())
    elif change == "missing":
        rows.pop()
    elif change == "replay":
        rows[0]["attempt_segment"] = "1"
    elif change == "wrong_loss":
        rows[0]["loss_kind"] = "shared center"
    else:
        rows[0]["training_forwards"] = "3"
    with pytest.raises(ValueError):
        figures.training_data(rows, budget=320, bin_width=10)
