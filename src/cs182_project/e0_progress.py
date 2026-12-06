"""Durable E0 progress with active time and measured, explicitly approximate ETAs."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .core import canonical_json
from .e0_storage import atomic_json


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "estimating"
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s"


class Progress:
    """Absolute per-task counters prevent resume/inheritance double counting.

    The persisted active clock advances only while this instance is running.
    A kill can lose time since the last durable event, never add offline time.
    ETA includes measured step (and therefore basis-refresh), evaluation and save
    times. Until all needed cost categories have samples, it says estimating.
    """

    def __init__(
        self, root: Path, method: str, total_training_forwards: int,
        total_evaluation_calls: int, *, clock=time.monotonic, stream=None,
        throttle_seconds: float = 5.0,
    ):
        if min(total_training_forwards, total_evaluation_calls) < 0:
            raise ValueError("Progress totals cannot be negative")
        self.root, self.method = Path(root), method
        self.clock, self.stream = clock, sys.stdout if stream is None else stream
        self.throttle_seconds = throttle_seconds
        self.closed = False
        self.started = self.last_tick = self.last_print = clock()
        self.path = self.root / "progress.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            "schema": "e0-progress-v1", "method": method, "active_seconds": 0.0,
            "sequence": 0, "tasks": {}, "current_task": None,
            "training_seconds": 0.0, "measured_training_calls": 0,
            "evaluation_seconds": 0.0, "measured_evaluation_calls": 0,
            "save_seconds": 0.0, "measured_saves": 0,
            "completed_evaluation_calls": 0, "status": "running",
            "load_seconds": 0.0, "measured_loads": 0, "tests_complete": [],
            "evaluations": {}, "completed_evaluation_keys": [],
        }
        if self.data["schema"] != "e0-progress-v1" or self.data["method"] != method:
            raise ValueError("Progress state method/schema mismatch")
        self.data["status"] = "running"
        self.update_totals(total_training_forwards, total_evaluation_calls)
        self._replaying = True
        events = self.root / "events.jsonl"
        if events.exists():
            lines = events.read_bytes().splitlines(keepends=True)
            if lines and not lines[-1].endswith(b"\n"):
                fragment = lines.pop()
                # Display events are not the call ledger. Preserve the crash
                # fragment, then repair the append point before another event.
                (self.root / "progress-crash-fragment.txt").write_bytes(fragment)
                with events.open("r+b") as stream:
                    stream.truncate(sum(map(len, lines)))
                    stream.flush()
                    os.fsync(stream.fileno())
            for line in lines:
                row = json.loads(line)
                if row["sequence"] <= self.data["sequence"]:
                    continue
                if row["sequence"] != self.data["sequence"] + 1:
                    raise ValueError("Progress event sequence gap; "
                                     "preserve authoritative task ledgers")
                previous_active = self.data["active_seconds"]
                self.data["active_seconds"] = max(previous_active, row["active_seconds"])
                current = self.data["tasks"].get(self.data["current_task"])
                if current is not None:
                    current["active_seconds"] += self.data["active_seconds"] - previous_active
                self.last_tick = self.clock()
                self.event(row["kind"], **{key: value for key, value in row.items()
                           if key not in ("kind", "sequence", "active_seconds")})
        self._replaying = False

    def update_totals(self, training_forwards: int, evaluation_calls: int) -> None:
        if min(training_forwards, evaluation_calls) < 0:
            raise ValueError("Progress totals cannot be negative")
        self.total_training, self.total_evaluation = training_forwards, evaluation_calls

    def _tick(self) -> None:
        now = self.clock()
        if self.closed:
            return
        delta = max(0.0, now - self.last_tick)
        self.data["active_seconds"] += delta
        current = self.data["current_task"]
        if current in self.data["tasks"]:
            self.data["tasks"][current]["active_seconds"] += delta
        self.last_tick = now

    def event(self, kind: str, **values) -> None:
        self._tick()
        self.data["sequence"] += 1
        if "examples_done" in values:
            values.setdefault("examples", values["examples_done"])
        if "batches_done" in values:
            values.setdefault("batches", values["batches_done"])
        task_id = values.get("task_id", self.data["current_task"])
        if kind in ("task_start", "task_skip", "test_start"):
            self.data["current_task"] = task_id
            task = self.data["tasks"].setdefault(task_id, {
                "training_forwards": 0, "successful_updates": 0, "active_seconds": 0,
            })
            task.update({key: value for key, value in values.items() if key != "sequence"})
            task["status"] = "complete" if kind == "task_skip" else "running"
        task = self.data["tasks"].get(task_id)
        if task is not None:
            counters = values.get("counters", {})
            for key in ("training_forwards", "successful_updates"):
                value = values.get(key, counters.get(key))
                if value is not None:
                    task[key] = int(value)
            if kind in ("step", "checkpoint", "validation") and values.get("update") is not None:
                task["successful_updates"] = int(values["update"])
            if kind == "task_complete":
                task["status"] = "complete"
        elapsed = values.get("validation_elapsed_seconds", values.get("elapsed_seconds", 0))
        elapsed = elapsed if isinstance(elapsed, (int, float)) and math.isfinite(elapsed) else 0
        if kind == "step":
            self.data["training_seconds"] += max(0, elapsed)
            self.data["measured_training_calls"] += int(values.get(
                "calls_per_step", task.get("calls_per_step", 0) if task else 0))
        elif kind in ("validation", "test_complete"):
            calls = int(values.get("model_calls", values.get("actual_model_calls", 0)))
            self.data["evaluation_seconds"] += max(0, elapsed)
            self.data["measured_evaluation_calls"] += calls
            evaluation_key = values.get("evaluation_output", values.get("output"))
            completed_keys = self.data.setdefault("completed_evaluation_keys", [])
            if evaluation_key is None:
                self.data["completed_evaluation_calls"] += calls
            elif evaluation_key not in completed_keys:
                completed_keys.append(evaluation_key)
            if kind == "test_complete" and values.get("seed") is not None:
                if values["seed"] not in self.data["tests_complete"]:
                    self.data["tests_complete"].append(values["seed"])
        elif kind == "checkpoint" and not values.get("rotation"):
            self.data["save_seconds"] += max(0, elapsed)
            self.data["measured_saves"] += 1
        if kind == "model_load":
            self.data.setdefault("load_seconds", 0.0)
            self.data.setdefault("measured_loads", 0)
            self.data["load_seconds"] += max(0, elapsed)
            self.data["measured_loads"] += 1
        if kind == "test_skip" and values.get("seed") is not None:
            self.data.setdefault("tests_complete", [])
            if values["seed"] not in self.data["tests_complete"]:
                self.data["tests_complete"].append(values["seed"])
        evaluation_key = values.get("evaluation_output", values.get("output"))
        if evaluation_key is not None and kind in ("evaluation", "validation", "test_complete"):
            evaluations = self.data.setdefault("evaluations", {})
            evaluations[evaluation_key] = max(evaluations.get(evaluation_key, 0),
                int(values.get("batches", values.get("committed_batches", 0))))
        if "completed_evaluation_calls" in values:
            self.data["completed_evaluation_calls"] = int(values["completed_evaluation_calls"])
        self.data["activity"] = {"kind": kind, **values}
        row = {"sequence": self.data["sequence"], "kind": kind,
               "active_seconds": self.data["active_seconds"], **values}
        if not self._replaying:
            with (self.root / "events.jsonl").open("a") as stream:
                stream.write(canonical_json(row) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        atomic_json(self.path, self.data)
        if not self._replaying and kind not in ("model_call", "attempt"):
            self.display(force=kind in (
                "task_start", "task_complete", "checkpoint", "interrupted", "state",
                "validation", "test_complete", "resume", "failure"))

    def snapshot(self) -> dict:
        self._tick()
        charged = sum(t.get("training_forwards", 0) for t in self.data["tasks"].values())
        retained = sum(t.get("successful_updates", 0) * t.get("calls_per_step", 0)
                       for t in self.data["tasks"].values())
        remaining_train = max(0, self.total_training - charged)
        completed_eval = (self.data["completed_evaluation_calls"]
                          + sum(self.data.get("evaluations", {}).values()))
        remaining_eval = max(0, self.total_evaluation - completed_eval)
        train_n, eval_n = (self.data["measured_training_calls"],
                           self.data["measured_evaluation_calls"])
        train_rate = self.data["training_seconds"] / train_n if train_n else None
        eval_rate = self.data["evaluation_seconds"] / eval_n if eval_n else None
        saves = self.data["measured_saves"]
        save_rate = self.data["save_seconds"] / saves if saves else None
        estimable = ((not remaining_train or train_rate is not None)
                     and (not remaining_eval or eval_rate is not None)
                     and (not remaining_train or save_rate is not None))
        remaining_loads = max(0, 8 - sum(
            t.get("status") == "complete" for key, t in self.data["tasks"].items()
            if not key.startswith("test_"))) + max(
                0, 5 - len(self.data.get("tests_complete", [])))
        measured_loads = self.data.get("measured_loads", 0)
        load_rate = self.data.get("load_seconds", 0) / measured_loads if measured_loads else 0
        remaining = None
        if estimable:
            remaining = (remaining_train * (train_rate or 0) + remaining_eval * (eval_rate or 0)
                         + (math.ceil(remaining_train / 200) + remaining_eval / 32)
                         * (save_rate or 0) + remaining_loads * load_rate)
        current = self.data["tasks"].get(self.data["current_task"], {})
        local_remaining = None
        if train_rate is not None and current.get("target") is not None:
            remaining_run_calls = max(0, current["target"] - current["training_forwards"])
            validations = max(0, math.ceil(current["target"] / current.get(
                "validation_interval", 1000)) - current["training_forwards"] // current.get(
                    "validation_interval", 1000))
            local_remaining = (remaining_run_calls * (train_rate + (save_rate or 0) / 200)
                               + validations * current.get("eval_calls_per_pass", 32)
                               * (eval_rate or 0) + validations * (save_rate or 0))
        if self.data["status"] == "complete":
            remaining = local_remaining = 0
        activity = self.data.get("activity", {})
        if activity.get("category") == "test" and "batches" in activity and eval_rate is not None:
            local_remaining = max(
                0, activity.get("total_batches", 0) - activity["batches"]) * eval_rate
        return {
            "method": self.method, "status": self.data["status"],
            "session_seconds": max(0, self.clock() - self.started),
            "active_seconds": self.data["active_seconds"], "charged_training_forwards": charged,
            "retained_training_forwards": retained, "target_training_forwards": self.total_training,
            "remaining_seconds_estimate": remaining,
            "current_remaining_seconds_estimate": local_remaining,
            "training_forwards_per_second": (1 / train_rate
                                            if train_rate and train_rate > 0 else None),
            "completed_tasks": sum(t.get("status") == "complete"
                                   for key, t in self.data["tasks"].items()
                                   if not key.startswith("test_"))
                               + len(self.data.get("tests_complete", [])),
            "current_task": self.data["current_task"], "current": current,
            "activity": self.data.get("activity", {}),
        }

    def display(self, *, force=False) -> None:
        if not force and self.clock() - self.last_print < self.throttle_seconds:
            return
        state = self.snapshot()
        self.last_print = self.clock()
        current, activity = state["current"], state["activity"]
        eta = state["remaining_seconds_estimate"]
        finish = (datetime.now(ZoneInfo("America/Los_Angeles"))
                  + timedelta(seconds=eta)).isoformat(
            timespec="minutes") if eta is not None else "estimating"
        fraction = min(1, state["charged_training_forwards"] / max(1, self.total_training))
        bar = ""
        if getattr(self.stream, "isatty", lambda: False)():
            filled = round(20 * fraction)
            bar = "[" + "=" * filled + " " * (20 - filled) + "] "
        message = (
            f"{self.method} {bar}{self.data['status']} tasks={state['completed_tasks']}/13 "
            f"stage={activity.get('stage', activity.get('kind', 'initializing'))} "
            f"task={state['current_task']} "
            f"rate={current.get('rate', '-')} seed={current.get('seed', '-')} "
            f"updates={current.get('successful_updates', 0)} "
            f"task_forwards={current.get('training_forwards', 0)}/{current.get('target', '?')} "
            f"charged={state['charged_training_forwards']}/{self.total_training} "
            f"retained={state['retained_training_forwards']} "
            f"throughput={state['training_forwards_per_second'] or 0:.2f} calls/s "
            f"session={duration(state['session_seconds'])} "
            f"active={duration(state['active_seconds'])} "
            f"run_elapsed={duration(current.get('active_seconds', 0))} "
            f"run_remaining~{duration(state['current_remaining_seconds_estimate'])} "
            f"whole_remaining~{duration(eta)} finish~{finish}"
        )
        if "examples" in activity:
            message += f" examples={activity['examples']}/{activity.get('total_examples', '?')}"
        if "batches" in activity:
            message += f" batches={activity['batches']}/{activity.get('total_batches', '?')}"
        if "path" in activity:
            message += f" path={activity['path']}"
        print(message, file=self.stream, flush=True)

    def close(self, status: str) -> None:
        if self.closed:
            return
        self._tick()
        self.data["status"] = status
        atomic_json(self.path, self.data)
        self.display(force=True)
        self.closed = True
