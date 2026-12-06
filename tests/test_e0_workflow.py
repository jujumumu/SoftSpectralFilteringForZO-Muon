"""Actual workflow/trainer/scorer paths, exclusively synthetic tiny models."""

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import cs182_project.e0 as workflow
from cs182_project.core import Example, load_config
from cs182_project.e0 import ProductionBackend, Protocol, StopRequest, Study, task_spec
from cs182_project.e0_progress import Progress
from cs182_project.e0_storage import model_lock
from cs182_project.tokenization import TokenizedCandidate
from cs182_project.training_state import load_checkpoint


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(25).reshape(5, 5).float() / 50)
        self.bias = torch.nn.Parameter(torch.zeros(5))
        self.eval()

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.weight[input_ids] + self.bias)


class TinyBackend(ProductionBackend):
    def __init__(self):
        self.config = load_config()
        self.device = torch.device("cpu")
        self.train = self.examples("train", 5)
        self.validation = self.examples("validation", 3)
        self.held_out = self.examples("held_out", 5)
        self.config["evaluation"]["batch_examples"] = 2
        self.tokenizer = object()
        self.encoded = [encode(e, None, 2048) for e in self.train]
        self.loads = 0

    @staticmethod
    def examples(partition, count):
        return [Example(f"{partition}-{i}", "sst2", {"sentence": "synthetic"}, i % 2)
                for i in range(count)]

    def load(self):
        self.loads += 1
        return TinyLM(), {"identity": "synthetic-not-OPT"}


def encode(example, tokenizer, max_length):
    return [TokenizedCandidate((0, 4, 2 + i), (False, False, True),
                               example.source_id, i, 3, 0) for i in range(2)]


@pytest.fixture
def backend(monkeypatch):
    import cs182_project.tokenization as tokenization

    monkeypatch.setattr(tokenization, "encode_example", encode)
    return TinyBackend()


TINY = Protocol(trial_budget=10, full_budget=20, validation_interval=10,
                rolling_forwards=10, batch_examples=2, rank=2,
                refresh_interval=2, diagnostic_forwards=(10, 20))


def test_approved_production_protocol_rates_seeds_and_budgets():
    protocol = Protocol()
    assert protocol.rates("mezo") == (1e-7 / 3, 1e-7, 3e-7)
    assert protocol.rates("zomuon") == (.01 / 3, .01, .03)
    assert (protocol.rank, protocol.refresh_interval, protocol.batch_examples) == (64, 100, 16)
    assert protocol.diagnostic_forwards == (5000, 10000, 15000, 20000)
    for method, calls in (("mezo", 2), ("zomuon", 5)):
        for task_id, seed, budget in (("trial_0", 5, 2000), ("seed_0", 0, 20000),
                                      ("seed_4", 4, 20000)):
            spec = task_spec(method, task_id, protocol.rates(method)[0], protocol)
            assert spec["seed"] == spec["data_seed"] == seed
            assert spec["budget"] == budget
            assert spec["calls_per_step"] == calls
            assert spec["basis_seed"] == seed + 2_000_003
            assert spec["perturbation_seed"] == seed + 1_000_003
            assert spec["basis_device"] == "cpu"
            assert spec["vector_learning_rate"] == 1e-7


def study(root, backend, method="mezo", **kwargs):
    return Study(root, method, {"synthetic": True, "method": method}, backend,
                 protocol=TINY, **kwargs)


@pytest.mark.parametrize("method", ["mezo", "zomuon"])
def test_full_shared_workflow_and_zero_load_rerun(tmp_path, backend, method):
    root = tmp_path / method
    progress = Progress(root, method, 130, 51, stream=io.StringIO(), throttle_seconds=999)
    # Initialize manifest before the progress files, as the CLI does.
    (root / "progress.json").unlink(missing_ok=True)
    root.rmdir()
    run = study(root, backend, method)
    run.initialize()
    run.progress = progress
    assert run.run() == "complete"
    assert backend.loads == 13  # Eight fresh train tasks, five selected checkpoint loads.
    selection = json.loads((root / "selection.json").read_text())
    assert selection["chosen_rate"] in TINY.rates(method)
    for seed in range(5):
        record = workflow.verified_record(root / "tasks" / f"seed_{seed}" / "complete.json")
        assert record["counters"]["training_forwards"] == 20
        assert record["counters"]["successful_updates"] == 20 // (2 if method == "mezo" else 5)
        assert [r["training_forwards"] for r in record["history"]] == [0, 10, 20]
        if method == "zomuon" and seed < 3:
            assert len(record["diagnostic_checkpoints"]) == 3
        summary = json.loads((root / "tests" / f"seed_{seed}" / "summary.json").read_text())
        assert summary["actual_model_calls"] == 3  # final partial batch
    backend.load = lambda: pytest.fail("Completed study must not load a model")
    assert study(root, backend, method).run() == "complete"
    assert (root / "REPORT.md").exists()
    assert not (tmp_path / "E0_REPORT.md").exists()


@pytest.mark.parametrize("method", ["mezo", "zomuon"])
def test_graceful_resume_matches_uninterrupted(tmp_path, backend, method):
    full = study(tmp_path / "full", backend, method)
    full.initialize()
    spec = task_spec(method, "seed_0", TINY.rates(method)[0], TINY)
    expected = full.train_task(spec)
    stop = StopRequest()

    class StopProgress:
        def event(self, kind, **values):
            if kind == "step" and values["update"] == 3:
                stop.requested = True

    partial = study(tmp_path / "partial", backend, method, stop=stop, progress=StopProgress())
    partial.initialize()
    assert partial.train_task(spec) is None
    assert not (partial.root / "tasks/seed_0/complete.json").exists()
    actual = study(partial.root, backend, method).train_task(spec)
    a = load_checkpoint(actual["final_checkpoint"]["path"])
    b = load_checkpoint(expected["final_checkpoint"]["path"])
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key])
    assert a["counters"] == b["counters"]
    assert a["training_state"] == b["training_state"]


def test_commit_crash_reconstructs_without_model_load(tmp_path, backend, monkeypatch):
    run = study(tmp_path, backend)
    run.initialize()
    spec = task_spec("mezo", "trial_0", TINY.rates("mezo")[0], TINY)
    original = workflow.atomic_json

    def crash(path, value):
        if path.name == "complete.json":
            raise OSError("synthetic completion crash")
        original(path, value)

    monkeypatch.setattr(workflow, "atomic_json", crash)
    with pytest.raises(OSError, match="completion crash"):
        run.train_task(spec)
    monkeypatch.setattr(workflow, "atomic_json", original)
    backend.load = lambda: pytest.fail("Completion reconstruction must avoid model load")
    assert study(tmp_path, backend).train_task(spec)["status"] == "complete"


def test_study_identity_mismatch_refuses_before_load(tmp_path, backend):
    run = study(tmp_path, backend)
    run.initialize()
    changed = Study(tmp_path, "mezo", {"synthetic": "changed"}, backend, protocol=TINY)
    with pytest.raises(ValueError, match="mismatch"):
        changed.run()
    assert backend.loads == 0


def test_project_lock_excludes_process_and_releases(tmp_path):
    lock = tmp_path / "model.lock"
    code = ("from pathlib import Path\nfrom cs182_project.e0_storage import model_lock\n"
            "import sys\nwith model_lock(Path(sys.argv[1]), {'method':'second'}): pass\n")
    with model_lock(lock, {"method": "first"}):
        result = subprocess.run([sys.executable, "-c", code, str(lock)], capture_output=True)
        assert result.returncode != 0
        assert b"Another E0 process" in result.stderr
    with model_lock(lock, {"method": "after"}):
        pass


def test_help_status_never_load_or_mutate(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(workflow, "ProductionBackend", lambda *a: pytest.fail("model backend"))
    monkeypatch.setattr(sys, "argv", ["e0_mezo.py", "--status", "--output", str(tmp_path / "none")])
    workflow.main("mezo")
    assert '"status": "not_started"' in capsys.readouterr().out
    assert not (tmp_path / "none").exists()


def test_corrupt_final_after_completion_crash_uses_verified_fallback(tmp_path, backend):
    run = study(tmp_path, backend)
    run.initialize()
    spec = task_spec("mezo", "trial_0", TINY.rates("mezo")[0], TINY)
    original = run.train_task(spec)
    (tmp_path / "tasks/trial_0/complete.json").unlink()
    final_path = original["final_checkpoint"]["path"]
    Path(final_path).write_bytes(b"synthetic corrupt latest final")
    recovered = study(tmp_path, backend).train_task(spec)
    assert recovered["status"] == "complete"
    assert recovered["counters"]["training_forwards"] == TINY.trial_budget
    assert recovered["summary"]["local_model_calls"]["training"] == 0


@pytest.mark.parametrize("method,charged,remainder", [("mezo", 4, 0), ("zomuon", 2, 3)])
def test_hard_failure_charges_discarded_calls_without_budget_extension(
    tmp_path, backend, method, charged, remainder
):
    stop = StopRequest()

    class Crash:
        def event(self, kind, **values):
            if (kind == "model_call" and values["category"] == "training"
                and values["counters"]["training_forwards"] == charged):
                raise RuntimeError("synthetic hard failure inside probe")

    run = study(tmp_path, backend, method, stop=stop, progress=Crash())
    run.initialize()
    spec = task_spec(method, "seed_0", TINY.rates(method)[0], TINY)
    with pytest.raises(Exception, match="synthetic|probe"):
        run.train_task(spec)
    result = study(tmp_path, backend, method).train_task(spec)
    assert result["summary"]["discarded_training_forwards"] == charged
    assert result["summary"]["unused_training_budget"] == remainder
    assert result["counters"]["training_forwards"] == 20 - remainder
    if method == "zomuon":
        assert any(item["path"].endswith("final.pt")
                   for item in result["diagnostic_checkpoints"])


@pytest.mark.parametrize("stage", ["selection", "task_complete", "evaluation"])
def test_cancellation_at_workflow_transitions_resumes(tmp_path, backend, stage):
    stop = StopRequest()
    fired = False

    class Cancel:
        def event(self, kind, **values):
            nonlocal fired
            if not fired and kind == stage:
                if stage == "evaluation" and values.get("category") != "test":
                    return
                fired = True
                stop.requested = True

    run = study(tmp_path, backend, stop=stop, progress=Cancel())
    assert run.run() == "interrupted"
    assert not (tmp_path / "complete.json").exists()
    assert study(tmp_path, backend).run() == "complete"


def test_sigint_handler_only_flags_then_second_interrupts():
    stop = StopRequest()
    stop.handler(None, None)
    assert stop.requested
    assert not stop.announced
    with pytest.raises(KeyboardInterrupt, match="Second interrupt"):
        stop.handler(None, None)


def test_changed_approved_revision_refused_without_cache_or_model_access():
    config = load_config()
    config["model"]["revision"] = "0" * 40
    with pytest.raises(ValueError, match="pinned OPT"):
        workflow.study_identity("mezo", "mps", config, Protocol())


def test_os_lock_releases_after_kill(tmp_path):
    lock = tmp_path / "model.lock"
    code = ("from pathlib import Path\nfrom cs182_project.e0_storage import model_lock\n"
            "import sys\nwith model_lock(Path(sys.argv[1]), {'method':'killed'}):\n"
            " print('locked', flush=True)\n sys.stdin.read()\n")
    process = subprocess.Popen([sys.executable, "-c", code, str(lock)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "locked"
        process.kill()
        process.wait(timeout=10)
        with model_lock(lock, {"method": "after-kill"}):
            pass
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def test_real_sigint_cli_saves_and_identical_command_resumes_tiny_model(tmp_path):
    """Invoke the real main with a tiny backend; no OPT loader is reachable."""
    code = """
import os, signal, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import test_e0_workflow as fixtures
import cs182_project.e0 as workflow
import cs182_project.tokenization as tokenization
tokenization.encode_example = fixtures.encode
workflow.ROOT = Path(sys.argv[2])
workflow.Protocol = lambda: fixtures.TINY
workflow.study_identity = lambda *args: {'synthetic': True, 'method': 'mezo'}
marker = workflow.ROOT / 'signal-sent'
class Backend(fixtures.TinyBackend):
 def load(self):
  model, metadata = super().load()
  if not marker.exists():
   calls = [0]
   def interrupt(module, args):
    calls[0] += 1
    if calls[0] == 3:
     marker.write_text('synthetic first training probe')
     os.kill(os.getpid(), signal.SIGINT)
   model.register_forward_pre_hook(interrupt)
  return model, metadata
workflow.ProductionBackend = lambda *args: Backend()
if sys.argv[3] == 'no-load':
 Backend.load = lambda self: (_ for _ in ()).throw(AssertionError('model load on complete'))
sys.argv = ['e0_mezo.py', '--output', str(workflow.ROOT / 'study'), '--device', 'cpu']
workflow.main('mezo')
"""
    argv = [sys.executable, "-c", code, str(Path(__file__).parent), str(tmp_path)]
    first = subprocess.run([*argv, "run"], capture_output=True, text=True, timeout=30)
    assert first.returncode == 130, first.stdout + first.stderr
    assert "Resume with SAME command" in first.stdout
    checkpoint = load_checkpoint(tmp_path / "study/tasks/trial_0/attempts/attempt_0000/latest.pt")
    assert checkpoint["counters"]["training_forwards"] == 2
    assert checkpoint["counters"]["successful_updates"] == 1
    resumed = subprocess.run([*argv, "run"], capture_output=True, text=True, timeout=30)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    no_op = subprocess.run([*argv, "no-load"], capture_output=True, text=True, timeout=30)
    assert no_op.returncode == 0, no_op.stdout + no_op.stderr


def test_repeated_resume_retains_valid_lineage_and_corrupt_latest_falls_back(tmp_path, backend):
    spec = task_spec("zomuon", "seed_0", TINY.rates("zomuon")[0], TINY)
    for threshold in (1, 2, 3):
        stop = StopRequest()

        class Cancel:
            def event(self, kind, **values):
                if kind == "step" and values["update"] >= threshold:
                    stop.requested = True

        run = study(tmp_path, backend, "zomuon", stop=stop, progress=Cancel())
        run.initialize()
        assert run.train_task(spec) is None
    latest = tmp_path / "tasks/seed_0/attempts/attempt_0002/latest.pt"
    latest.write_bytes(b"synthetic broken newest checkpoint")
    complete = study(tmp_path, backend, "zomuon").train_task(spec)
    assert complete["counters"]["training_forwards"] == 20
    for path in (tmp_path / "tasks/seed_0/attempts").glob("*/*.pt"):
        payload = load_checkpoint(path)
        best = payload.get("best_checkpoint")
        if best:
            assert Path(best).is_file()
        lineage = payload["lineage"]
        while lineage.get("parent_checkpoint"):
            assert Path(lineage["parent_checkpoint"]).is_file()
            lineage = lineage["parent_lineage"]


def test_combined_report_verifies_other_method_batches_and_status_read_only(
    tmp_path, backend, monkeypatch
):
    import cs182_project.data as data

    monkeypatch.setattr(data, "load_examples", lambda task, partition, config: backend.held_out)
    for method in ("mezo", "zomuon"):
        run = Study(tmp_path / method, method, {"synthetic": True, "method": method,
            "foundation": backend.config}, backend, protocol=TINY)
        assert run.run() == "complete"
    assert (tmp_path / "E0_REPORT.md").exists()
    root = tmp_path / "mezo"
    before = {str(path): (path.stat().st_mtime_ns, path.stat().st_size)
              for path in tmp_path.rglob("*") if path.is_file()}
    assert workflow.status(root, "mezo")["status"] == "complete"
    after = {str(path): (path.stat().st_mtime_ns, path.stat().st_size)
             for path in tmp_path.rglob("*") if path.is_file()}
    assert before == after
    (root / "tests/seed_0/batches/000001.json").unlink()
    backend.load = lambda: pytest.fail("Corruption check must avoid model load")
    with pytest.raises(ValueError, match="missing middle|missing committed"):
        Study(tmp_path / "zomuon", "zomuon", {"synthetic": True, "method": "zomuon",
              "foundation": backend.config}, backend, protocol=TINY).run()
    with pytest.raises(ValueError, match="missing middle|missing committed"):
        workflow.status(root, "mezo")


def test_corrupt_selected_best_cannot_be_blessed_by_completion_reconstruction(tmp_path, backend):
    class ImproveValidation(TinyBackend):
        def evaluate(self, *args, **kwargs):
            result = super().evaluate(*args, **kwargs)
            if args[-1] == "validation":
                # Force a later selected best, preserving the distinct valid initial fallback.
                self.validation_passes = getattr(self, "validation_passes", 0) + 1
                return {**result, "loss": 1 / self.validation_passes, "accuracy": .5}
            return result

    custom = ImproveValidation()
    run = study(tmp_path, custom)
    run.initialize()
    spec = task_spec("mezo", "trial_0", TINY.rates("mezo")[0], TINY)
    result = run.train_task(spec)
    (tmp_path / "tasks/trial_0/complete.json").unlink()
    damaged_path = Path(result["best_checkpoint"]["path"])
    damaged_path.write_bytes(b"synthetic damaged selected weights")
    repaired = study(tmp_path, custom).train_task(spec)
    assert repaired["best_checkpoint"]["sha256"] != result["best_checkpoint"]["sha256"]
    assert repaired["best_checkpoint"]["path"] != str(damaged_path)
    load_checkpoint(repaired["best_checkpoint"]["path"])
    assert repaired["summary"]["local_model_calls"]["training"] == 0
