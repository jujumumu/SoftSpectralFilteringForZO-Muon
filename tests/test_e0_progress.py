import io
import json

import pytest

from cs182_project.e0_progress import Progress


class Clock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def test_active_time_excludes_offline_gap_and_counts_absolute_work(tmp_path):
    clock, stream = Clock(), io.StringIO()
    progress = Progress(tmp_path, "mezo", 100, 10, clock=clock, stream=stream)
    progress.event("task_start", task_id="trial_0", target=20, calls_per_step=2)
    clock.advance(4)
    progress.event("step", update=1, training_forwards=2, elapsed_seconds=4)
    progress.close("interrupted")
    clock.advance(10000)
    resumed = Progress(tmp_path, "mezo", 100, 10, clock=clock, stream=stream)
    resumed.event("task_start", task_id="trial_0", target=20, calls_per_step=2)
    resumed.event("resume", counters={"training_forwards": 2, "successful_updates": 1})
    clock.advance(3)
    resumed.event("step", update=2, training_forwards=4, elapsed_seconds=3)
    state = resumed.snapshot()
    assert state["active_seconds"] == 7
    assert state["session_seconds"] == 3
    assert state["charged_training_forwards"] == 4
    assert state["retained_training_forwards"] == 4
    assert state["remaining_seconds_estimate"] is None
    assert "estimating" in stream.getvalue()


def test_eta_includes_training_validation_save_and_clamps_recovery(tmp_path):
    clock, stream = Clock(), io.StringIO()
    progress = Progress(tmp_path, "zomuon", 1000, 100, clock=clock, stream=stream)
    progress.event("task_start", task_id="seed_0", target=1000, calls_per_step=5)
    progress.event("step", update=1, training_forwards=8, elapsed_seconds=10)
    progress.event("checkpoint", elapsed_seconds=3, path="latest.pt")
    progress.event("validation", model_calls=10, elapsed_seconds=20)
    snapshot = progress.snapshot()
    assert snapshot["charged_training_forwards"] == 8
    assert snapshot["retained_training_forwards"] == 5
    expected = 992 * 2 + 90 * 2 + (5 + 90 / 32) * 3
    assert snapshot["remaining_seconds_estimate"] == expected
    assert snapshot["current_remaining_seconds_estimate"] > 992 * 2
    progress.event("evaluation", examples=16, total_examples=1000, batches=1, total_batches=63)
    progress.display(force=True)
    assert "examples=16/1000" in stream.getvalue()
    assert "batches=1/63" in stream.getvalue()
    assert "\x1b" not in (tmp_path / "events.jsonl").read_text()
    progress.update_totals(0, 0)
    assert progress.snapshot()["remaining_seconds_estimate"] == 0
    with pytest.raises(ValueError):
        progress.update_totals(-1, 0)


def test_tty_bar_and_safe_zero_time(tmp_path):
    class TTY(io.StringIO):
        def isatty(self):
            return True

    stream, clock = TTY(), Clock()
    progress = Progress(tmp_path, "mezo", 2, 0, stream=stream, clock=clock)
    progress.event("task_start", task_id="trial_0", target=2, calls_per_step=2)
    progress.event("step", update=1, training_forwards=2, elapsed_seconds=0)
    progress.event("task_complete")
    progress.close("complete")
    assert "[====================]" in stream.getvalue()
    assert "nan" not in stream.getvalue().lower()
    saved = json.loads((tmp_path / "progress.json").read_text())
    assert saved["status"] == "complete"
    assert saved["tasks"]["trial_0"]["status"] == "complete"


def test_attempt_is_not_retained_and_none_checkpoint_is_tolerated(tmp_path):
    progress = Progress(tmp_path, "mezo", 20, 0, stream=io.StringIO())
    progress.event("task_start", task_id="trial_0", target=20, calls_per_step=2)
    progress.event("attempt", update=1)
    assert progress.snapshot()["retained_training_forwards"] == 0
    progress.event("checkpoint", update=None, rotation=True)
    progress.event("task_skip", task_id="seed_0", target=20, calls_per_step=2,
                   counters={"training_forwards": 20, "successful_updates": 10})
    state = progress.snapshot()
    assert state["retained_training_forwards"] == 20
    assert state["completed_tasks"] == 1
    progress.close("complete")
    progress.close("stopped")
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "complete"


def test_replay_committed_event_after_snapshot_gap(tmp_path):
    clock = Clock()
    progress = Progress(tmp_path, "mezo", 20, 2, clock=clock, stream=io.StringIO())
    progress.event("task_start", task_id="trial_0", target=20, calls_per_step=2)
    saved = (tmp_path / "progress.json").read_bytes()
    clock.advance(4)
    progress.event("step", update=1, training_forwards=2, elapsed_seconds=4)
    event_bytes = (tmp_path / "events.jsonl").read_bytes()
    (tmp_path / "progress.json").write_bytes(saved)
    clock.advance(10000)
    recovered = Progress(tmp_path, "mezo", 20, 2, clock=clock, stream=io.StringIO())
    assert recovered.snapshot()["charged_training_forwards"] == 2
    assert recovered.snapshot()["active_seconds"] == 4
    assert (tmp_path / "events.jsonl").read_bytes() == event_bytes


def test_committed_eval_progress_deduplicates_attempts_and_rotation(tmp_path):
    progress = Progress(tmp_path, "mezo", 20, 10, stream=io.StringIO())
    progress.event("checkpoint", rotation=True)
    assert progress.data["measured_saves"] == 0
    progress.event("evaluation", output="val0", batches_done=2, actual_model_calls=4,
                   examples_done=4, total_examples=6, total_batches=3)
    progress.event("evaluation", output="val0", batches_done=3, actual_model_calls=5,
                   examples_done=6, total_examples=6, total_batches=3)
    progress.event("validation", evaluation_output="val0", committed_batches=3,
                   model_calls=5, elapsed_seconds=5)
    assert sum(progress.data["evaluations"].values()) == 3
    assert progress.data["completed_evaluation_calls"] == 0
    assert progress.data["measured_evaluation_calls"] == 5
    progress.event("test_start", task_id="test_0", seed=0, target=0)
    progress.event("test_complete", seed=0, output="test0", committed_batches=3,
                   actual_model_calls=3, elapsed_seconds=3)
    assert progress.snapshot()["completed_tasks"] == 1


def test_partial_display_event_is_preserved_and_append_repaired(tmp_path):
    progress = Progress(tmp_path, "mezo", 20, 0, stream=io.StringIO())
    progress.event("state", stage="preflight")
    with (tmp_path / "events.jsonl").open("ab") as stream:
        stream.write(b'{"sequence":2,"kind":')
    restored = Progress(tmp_path, "mezo", 20, 0, stream=io.StringIO())
    restored.event("state", stage="resuming")
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [row["sequence"] for row in rows] == [1, 2]
    assert (tmp_path / "progress-crash-fragment.txt").read_bytes().startswith(b'{"sequence":2')


def test_validation_guard_time_and_current_run_elapsed_are_visible(tmp_path):
    clock, stream = Clock(), io.StringIO()
    progress = Progress(tmp_path, "mezo", 20, 4, clock=clock, stream=stream)
    progress.event("task_start", task_id="trial_0", target=20, calls_per_step=2)
    clock.advance(5)
    progress.event("validation", model_calls=2, elapsed_seconds=1,
                   validation_elapsed_seconds=5)
    assert progress.data["evaluation_seconds"] == 5
    assert "run_elapsed=0h00m05s" in stream.getvalue()
