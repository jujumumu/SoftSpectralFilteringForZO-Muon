"""User-run E0 orchestration: immutable protocol, fresh tasks, safe continuations.

Only ``main`` constructs the production backend. Tests inject tiny models into
the same workflow and trainer; help/status and verified complete reruns never
construct a model. Trusted local checkpoints and their ledgers must stay together.
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import pickle
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .core import ROOT, digest, load_config, source_snapshot
from .e0_storage import atomic_json, model_lock, read_json
from .trainer import Trainer, TrainingSettings, model_fingerprint, read_ledger
from .training_state import file_sha256, load_checkpoint


@dataclass(frozen=True)
class Protocol:
    """No CLI knobs for the approved scientific settings; reduced fixtures only in tests."""

    trial_budget: int = 2000
    full_budget: int = 20000
    validation_interval: int = 1000
    rolling_forwards: int = 200
    batch_examples: int = 16
    rank: int = 64
    refresh_interval: int = 100
    diagnostic_forwards: tuple[int, ...] = (5000, 10000, 15000, 20000)

    def rates(self, method):
        anchor = 1e-7 if method == "mezo" else 0.01
        return (anchor / 3, anchor, anchor * 3)


def task_spec(method: str, task_id: str, rate: float, protocol: Protocol) -> dict:
    trial = task_id.startswith("trial_")
    seed = 5 if trial else int(task_id.split("_")[1])
    cost = 2 if method == "mezo" else 5
    # Independent basis stream, same data seed roles across both estimators.
    basis_seed = seed + 2_000_003
    return {
        "task_id": task_id, "method": method, "seed": seed, "rate": rate,
        "rate_hex": rate.hex(), "budget": protocol.trial_budget if trial else protocol.full_budget,
        "calls_per_step": cost, "epsilon": 0.001, "data_seed": seed,
        "perturbation_seed": seed + 1_000_003, "basis_seed": basis_seed,
        "basis_seed_mapping": "data_seed + 2000003; independent CPU generator",
        "basis_device": "cpu", "vector_learning_rate": 1e-7,
        "protocol": asdict(protocol),
    }


class StopRequest:
    """Signal handlers set flags only. Trainer/evaluator own safe-boundary IO."""

    def __init__(self):
        self.requested = False
        self.announced = False

    def __call__(self):
        if self.requested and not self.announced:
            print("Interrupt requested: finishing the current safe boundary and saving. "
                  "A second interrupt may require recovery from the previous checkpoint.",
                  flush=True)
            self.announced = True
        return self.requested

    def handler(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt("Second interrupt: recover from the last committed checkpoint")
        self.requested = True


class ProductionBackend:
    """Reuse the frozen objective, tokenizer, model loader, estimators and scorer."""

    def __init__(self, config: dict, device: str):
        from .data import load_examples

        self.config = config
        self.device = torch.device(device)
        self.train = load_examples("sst2", "train", config)
        self.validation = load_examples("sst2", "validation", config)
        self.held_out = load_examples("sst2", "held_out", config)
        self.tokenizer = None
        self.encoded = None

    def prepare(self):
        if self.tokenizer is None:
            from .tokenization import encode_example, load_tokenizer

            # E0 never fetches a changed or missing checkpoint from the network.
            os.environ["HF_HUB_OFFLINE"] = "1"
            self.tokenizer = load_tokenizer(**self.config["tokenizers"][0])
            self.encoded = [encode_example(e, self.tokenizer,
                            self.config["preprocessing"]["max_length"]) for e in self.train]

    def load(self):
        from .runtime import load_model

        self.prepare()
        return load_model(self.config, self.device)

    def estimator(self, model, spec):
        if spec["method"] == "mezo":
            from .mezo import MeZO

            return MeZO(model, epsilon=spec["epsilon"], learning_rate=spec["rate"])
        from .zomuon import ZOMuon

        return ZOMuon(model, epsilon=spec["epsilon"], matrix_learning_rate=spec["rate"],
                      vector_learning_rate=spec["vector_learning_rate"],
                      rank=spec["protocol"]["rank"], q=4,
                      refresh_interval=spec["protocol"]["refresh_interval"],
                      basis_seed=spec["basis_seed"], basis_device="cpu")

    def loss(self, model, indices):
        from .objective import objective
        from .runtime import timed_transfer
        from .tokenization import collate_candidates

        host = collate_candidates([c for i in indices for c in self.encoded[i]], **{
            k: self.config["preprocessing"][k]
            for k in ("pad_token_id", "padding_multiple", "max_length")})
        moved, _ = timed_transfer(host, self.device)
        targets = torch.tensor([self.train[i].target for i in indices], device=self.device)
        return objective(model, moved, targets).loss

    def evaluate(self, model, examples, output, identity, stop, progress, category):
        from .e0_evaluation import evaluate_resumable

        return evaluate_resumable(model, self.tokenizer, examples, self.config, self.device,
                                  output, identity, should_stop=stop, progress=progress,
                                  category=category)


def study_identity(method: str, device: str, config: dict, protocol: Protocol) -> dict:
    import importlib.metadata
    import platform

    from .data import load_examples

    if (config["model"]["revision"] != "27dcfa74d334bc871f3234de431e71c6eeba5dd6"
        or config["tokenizers"][0] != {"repo": "facebook/opt-125m",
            "revision": "27dcfa74d334bc871f3234de431e71c6eeba5dd6"}
        or config["data"] != {"seed": 42, "sizes":
            {"train": 1000, "validation": 500, "held_out": 1000}}):
        raise ValueError("E0 requires the approved pinned OPT-125M/tokenizer "
                         "and seed-42 partitions")
    if digest(config) != "31dc7367db5b035fc81e7ed99a4db7976737ef4a97ab713f13248ae166523f1c":
        raise ValueError("E0 foundation configuration differs from the verified Chunk 3 protocol")
    manifest_path = ROOT / "data/manifests/sst2/manifest.json"
    # Verify the cached content and every partition before expensive model loading.
    for partition in ("train", "validation", "held_out"):
        load_examples("sst2", partition, config)
    manifest = read_json(manifest_path)
    if manifest["manifest_sha256"] != (
        "e9c99128d8dcce2ab9395e1e7c01028554f2000c2c4e0f4e4e1662979f93b68b"
    ):
        raise ValueError("E0 SST-2 membership differs from the approved frozen partition")
    model_path = (ROOT / ".cache/huggingface/hub/models--facebook--opt-125m/snapshots"
                  / config["model"]["revision"] / "pytorch_model.bin")
    if not model_path.is_file():
        raise FileNotFoundError(f"Pinned original model cache missing: {model_path}")
    model_hash = file_sha256(model_path)
    original_hash = "2d74da6615135c58cf3cf9ad4cb11e7c613ff9e55fe658a47ab83b6c8d1174a9"
    if model_hash != original_hash:
        raise ValueError("Cached original OPT-125M bytes differ from verified Chunk 1 retrieval")
    return {
        "schema": "e0-study-v1", "method": method, "device": device,
        "foundation": config, "protocol": asdict(protocol),
        "model_sha256": model_hash, "source": source_snapshot(),
        "manifest_sha256": manifest["manifest_sha256"],
        "torch": torch.__version__, "rates": list(protocol.rates(method)),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "transformers", "tokenizers", "huggingface-hub", "numpy")},
        "platform": {"machine": platform.machine(), "system": platform.system(),
                     "macos": platform.mac_ver()[0]},
    }


def seal(payload: dict) -> dict:
    return {**payload, "record_sha256": digest(payload)}


def verified_record(path: Path) -> dict:
    record = read_json(path)
    expected = record.pop("record_sha256")
    if digest(record) != expected:
        raise ValueError(f"Record integrity failure: {path}")
    return record


def check_file(record: dict):
    path = Path(record["path"])
    if not path.is_file() or file_sha256(path) != record["sha256"]:
        raise ValueError(f"Checkpoint missing/corrupt: {path}; preserve task files for recovery")


def checkpoint_record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": file_sha256(path)}


class Study:
    """Tasks are independent; attempts preserve ledgers without unsafe appends."""

    def __init__(self, root: Path, method: str, identity: dict, backend,
                 *, protocol: Protocol = Protocol(), stop=None, progress=None):
        if method not in ("mezo", "zomuon"):
            raise ValueError("Unknown E0 method")
        self.root, self.method = root.resolve(), method
        # Normalize dataclass tuples through canonical JSON representation.
        import json

        self.identity = json.loads(json.dumps(identity))
        self.study_id = digest(self.identity)
        self.backend, self.protocol = backend, protocol
        self.stop = stop or StopRequest()
        self.progress = progress
        self.initialized = False

    def event(self, kind, **values):
        if self.progress:
            self.progress.event(kind, **values)

    def initialize(self):
        if self.initialized:
            return
        path = self.root / "study.json"
        expected = {"study_id": self.study_id, "method": self.method, "identity": self.identity}
        if path.exists():
            if verified_record(path) != expected:
                raise ValueError(f"Study source/config/data/model/device mismatch: {path}. "
                                 "Restore the original source/settings, or explicitly choose "
                                 "--output for a deliberately separate study.")
            print(f"Automatic resume / integrity check: {self.root}", flush=True)
        else:
            if self.root.exists() and any(self.root.iterdir()):
                raise ValueError(f"Unrecognized nonempty study root: {self.root}")
            atomic_json(path, seal(expected))
            print(f"New {self.method} study: {self.root}", flush=True)
        self.initialized = True

    @staticmethod
    def _checkpoint_reference(path, attempts):
        for attempt in reversed(attempts):
            index = attempt / "checkpoints.json"
            if index.exists():
                for entry in reversed(verified_record(index)["checkpoints"]):
                    if entry["path"] == str(Path(path).resolve()):
                        check_file(entry)
                        return entry
        raise ValueError(f"Checkpoint has no committed identity: {path}")

    def task_identity(self, spec):
        import json

        return json.loads(json.dumps({"study_id": self.study_id, "spec": spec}))

    def completed(self, task_id, spec):
        path = self.root / "tasks" / task_id / "complete.json"
        if not path.exists():
            return None
        record = verified_record(path)
        if record["identity"] != self.task_identity(spec) or record["status"] != "complete":
            raise ValueError(f"Task identity mismatch: {path}")
        for key in ("best_checkpoint", "final_checkpoint"):
            check_file(record[key])
        for state in record.get("diagnostic_checkpoints", []):
            check_file(state)
        for item in record["ledgers"]:
            check_file(item)
        return record

    def _candidates(self, task_root, spec):
        candidates = []
        rejected = []
        attempts = sorted((task_root / "attempts").glob("attempt_*"))
        for attempt in reversed(attempts):
            index = attempt / "checkpoints.json"
            if not index.exists():
                continue
            for entry in reversed(verified_record(index)["checkpoints"]):
                try:
                    check_file(entry)
                    state = load_checkpoint(Path(entry["path"]))
                    if (state.get("schema") != "cs182-training-v1" or
                        state["compatibility"]["task_identity"] != self.task_identity(spec)):
                        raise ValueError("Task checkpoint identity mismatch")
                    records, _ = read_ledger(Path(state["ledger_path"]))
                    if digest(records[:state["ledger_sequence"]]) != state["ledger_prefix_hash"]:
                        raise ValueError("Checkpoint ledger prefix mismatch")
                    best = state.get("best_checkpoint")
                    if best:
                        self._checkpoint_reference(best, attempts)
                    # Keep metadata only, never many full 500+ MB payloads in RAM.
                    candidates.append((entry, {"ledger_sequence": state["ledger_sequence"]},
                                       attempt))
                    del state
                except (OSError, ValueError, RuntimeError, EOFError, KeyError, TypeError,
                        pickle.UnpicklingError, IndexError) as error:
                    rejected.append(f"{entry['path']}: {error}")
            if candidates:
                break
        if rejected:
            self.event("recovery", rejected=rejected)
            print("Recovery rejected checkpoints:\n" + "\n".join(rejected), flush=True)
        if not candidates:
            calls = sum(sum(r["kind"] == "model_call" for r in read_ledger(a / "ledger.jsonl")[0])
                        for a in attempts if (a / "ledger.jsonl").exists())
            if calls:
                raise ValueError("No verified checkpoint remains; refusing to reset charged work")
            return None, attempts
        # Greatest durable ledger position wins; filenames/mtime are not progress.
        candidate = max(candidates, key=lambda item: item[1]["ledger_sequence"])
        if rejected:
            print(f"Verified fallback: {candidate[0]['path']}", flush=True)
        return candidate, attempts

    def _register_checkpoint(self, attempt, path, trainer, *, rotation=False):
        index = attempt / "checkpoints.json"
        entries = verified_record(index)["checkpoints"] if index.exists() else []
        previous_latest = next((r for r in entries if Path(r["path"]).name == "latest.pt"), {})
        entries = [r for r in entries if r["path"] != str(path.resolve())
                   and Path(r["path"]).exists()]
        metadata = previous_latest if rotation else {
            "best_checkpoint": trainer.best_checkpoint, "lineage": trainer.lineage}
        entries.append({**checkpoint_record(path), **{key: metadata.get(key)
                       for key in ("best_checkpoint", "lineage")}})
        atomic_json(index, seal({"checkpoints": entries}))

    def _prune_attempts(self, attempts):
        """Retain current rolling states, required states and recursive parent references.

        Ledgers/provenance survive all pruning. Only this workflow's old generated
        checkpoints are candidates; referenced lineage can grow after repeated kills.
        """
        catalog = {}
        for attempt in attempts:
            index = attempt / "checkpoints.json"
            if index.exists():
                catalog.update({entry["path"]: entry
                                for entry in verified_record(index)["checkpoints"]})
        keep = {str(path.resolve()) for path in attempts[-1].glob("*.pt")}
        for attempt in attempts:
            keep.update(str(path.resolve()) for path in attempt.glob("update_*.pt"))
        initial = next((a / "initial.pt" for a in attempts if (a / "initial.pt").exists()), None)
        if initial:
            keep.add(str(initial.resolve()))

        def lineage_paths(value):
            if not isinstance(value, dict):
                return set()
            paths = {value[key] for key in ("parent_checkpoint", "inherited_best_checkpoint")
                     if value.get(key)}
            return paths | lineage_paths(value.get("parent_lineage"))

        pending = list(keep)
        while pending:
            entry = catalog.get(pending.pop(), {})
            references = lineage_paths(entry.get("lineage"))
            if entry.get("best_checkpoint"):
                references.add(entry["best_checkpoint"])
            for reference in references - keep:
                keep.add(reference)
                pending.append(reference)
        removed = []
        for attempt in attempts[:-1]:
            for path in attempt.glob("*.pt"):
                if str(path.resolve()) not in keep:
                    path.unlink()
                    removed.append(str(path))
            index = attempt / "checkpoints.json"
            if index.exists():
                entries = [r for r in verified_record(index)["checkpoints"]
                           if Path(r["path"]).exists()]
                atomic_json(index, seal({"checkpoints": entries}))
        if removed:
            self.event("retention", removed=removed)

    def _finish_task(self, task_root, spec, summary, final_path, best_path, attempts):
        def reference(path):
            committed = self._checkpoint_reference(path, attempts)
            return {key: committed[key] for key in ("path", "sha256")}

        diagnostics = []
        if self._retain_diagnostics(spec):
            # Keep exact actually observed charged boundaries; failures may shift them.
            for attempt in attempts:
                for path in sorted(attempt.glob("update_*.pt")):
                    diagnostics.append(reference(path))
            initial = next((a / "initial.pt" for a in attempts
                            if (a / "initial.pt").exists()), None)
            if initial:
                diagnostics.insert(0, reference(initial))
            final_update = summary["counters"]["successful_updates"]
            if not any(Path(r["path"]).name == f"update_{final_update:06d}.pt"
                       for r in diagnostics):
                diagnostics.append(reference(final_path))
        record = {
            "status": "complete", "identity": self.task_identity(spec), **{
                k: spec[k] for k in ("task_id", "seed", "rate")},
            "history": summary["history"], "best": summary["best"],
            "counters": summary["counters"], "summary": summary,
            "best_checkpoint": reference(best_path),
            "final_checkpoint": reference(final_path),
            "diagnostic_checkpoints": diagnostics,
            "diagnostic_boundary_note": "Update-index snapshots retain optimizer positions. "
                "After charged discarded calls, exact training-call positions may be unavailable; "
                "each checkpoint's saved counters are authoritative. Final state is also retained.",
            "ledgers": [checkpoint_record(a / "ledger.jsonl") for a in attempts
                        if (a / "ledger.jsonl").exists()],
            "ledger_paths": [str((a / "ledger.jsonl").resolve()) for a in attempts
                             if (a / "ledger.jsonl").exists()],
            "calls_per_step": spec["calls_per_step"],
        }
        atomic_json(task_root / "complete.json", seal(record))
        self.event("task_complete", task_id=spec["task_id"], **summary["counters"])
        return record

    def train_task(self, spec):
        task_id = spec["task_id"]
        done = self.completed(task_id, spec)
        if done:
            self.event("task_skip", task_id=task_id, calls_per_step=spec["calls_per_step"],
                       target=spec["budget"], rate=spec["rate"], seed=spec["seed"],
                       **done["counters"])
            return done
        task_root = self.root / "tasks" / task_id
        candidate, attempts = self._candidates(task_root, spec)
        # A completed trainer event is sufficient to reconstruct a task commit after a crash.
        for attempt in reversed(attempts):
            ledger = attempt / "ledger.jsonl"
            if not ledger.exists():
                continue
            rows, _ = read_ledger(ledger)
            completed = [row for row in rows if row["kind"] == "complete"]
            if completed:
                final = attempt / "final.pt"
                try:
                    entries = verified_record(attempt / "checkpoints.json")["checkpoints"]
                    match = next(e for e in entries if e["path"] == str(final.resolve()))
                    check_file(match)
                    state = load_checkpoint(final)
                    if state["compatibility"]["task_identity"] != self.task_identity(spec):
                        raise ValueError("Completed trainer/task identity mismatch")
                    best_path = Path(state["best_checkpoint"])
                    self._checkpoint_reference(best_path, attempts)
                    if (state["counters"] != completed[-1]["counters"] or
                        state["best"] != completed[-1]["best"] or
                        state["history"] != completed[-1]["history"]):
                        raise ValueError("Completed trainer event/checkpoint evidence mismatch")
                except (OSError, ValueError, KeyError, StopIteration) as error:
                    print(f"Completion reconstruction unavailable: {error}; "
                          "recovering a verified safe checkpoint with charged costs.", flush=True)
                    continue
                return self._finish_task(task_root, spec, completed[-1], final, best_path, attempts)
        if self.stop():
            return None
        attempt = task_root / "attempts" / f"attempt_{len(attempts):04d}"
        self.event("task_start", task_id=task_id, rate=spec["rate"], seed=spec["seed"],
                   target=spec["budget"], training_forward_budget=spec["budget"],
                   calls_per_step=spec["calls_per_step"],
                   validation_interval=self.protocol.validation_interval,
                   eval_calls_per_pass=math.ceil(len(self.backend.validation) /
                       self.backend.config["evaluation"]["batch_examples"]))
        started = time.monotonic()
        model, metadata = self.backend.load()
        self.event("model_load", task_id=task_id, elapsed_seconds=time.monotonic() - started)
        optimizer = self.backend.estimator(model, spec)
        cost = optimizer.calls_per_step
        settings = TrainingSettings(
            seed=spec["seed"], batch_examples=self.protocol.batch_examples,
            training_forward_budget=spec["budget"],
            validation_interval_forwards=self.protocol.validation_interval,
            checkpoint_interval_updates=max(1, self.protocol.rolling_forwards // cost),
            checkpoint_updates=tuple(n // cost for n in self.protocol.diagnostic_forwards
                if self._retain_diagnostics(spec) and n <= spec["budget"]),
        )
        compatibility = {"task_identity": self.task_identity(spec),
                         "device": str(self.backend.device),
                         "parameter_order": optimizer.parameter_order, "model_metadata": metadata}
        trainer = None

        def evaluate():
            # Stable per-safe-state key: restart can finish a committed prefix without repeats.
            key = digest({"weights": model_fingerprint(model),
                          "update": trainer.counters["successful_updates"]})
            result = self.backend.evaluate(model, self.backend.validation,
                task_root / "validation" / key,
                {**self.task_identity(spec), "state": key, "partition": "validation"},
                self.stop, self._evaluation_progress, "validation")
            return {**{k: result[k] for k in
                       ("accuracy", "loss", "model_calls", "elapsed_seconds", "committed_batches")},
                    "evaluation_output": str((task_root / "validation" / key).resolve())}

        def callback(row):
            values = {k: v for k, v in row.items() if k not in ("kind", "sequence")}
            if row["kind"] == "checkpoint":
                started = time.monotonic()
                self._register_checkpoint(attempt, Path(row["path"]), trainer,
                                          rotation=row.get("rotation", False))
                overhead = time.monotonic() - started
                if not row.get("rotation"):
                    trainer.timings["save_seconds"] += overhead
                    trainer.event("checkpoint_registry", elapsed_seconds=overhead)
                values["elapsed_seconds"] = row.get("elapsed_seconds", 0) + overhead
            self.event(row["kind"], task_id=task_id, **values)

        trainer = Trainer(model, optimizer, [e.source_id for e in self.backend.train],
            lambda indices: self.backend.loss(model, indices), evaluate, settings,
            compatibility, attempt, self.backend.device, event_callback=callback,
            should_stop=self.stop, rolling_checkpoints=True)
        atomic_json(attempt / "identity.json", seal(self.task_identity(spec)))
        atomic_json(attempt / "provenance.json", seal({"compatibility": compatibility}))
        if candidate:
            entry, _, parent_attempt = candidate
            trainer.resume(Path(entry["path"]), charge_completed_tail=True)
            # If all checkpoints in a newer segment are corrupt, its LOCAL calls
            # remain charged. Inherited counters are never summed again.
            for orphan in attempts[attempts.index(parent_attempt) + 1:]:
                if not (orphan / "ledger.jsonl").exists():
                    continue
                rows, _ = read_ledger(orphan / "ledger.jsonl")
                for category in ("training", "validation", "diagnostic"):
                    trainer.counters[category + "_forwards"] += sum(
                        row["kind"] == "model_call" and row["category"] == category for row in rows)
                trainer.counters["failed_attempts"] += sum(r["kind"] == "failure" for r in rows)
                trainer.event("orphan_recovery", ledger=str(orphan / "ledger.jsonl"),
                              counters=trainer.counters.copy())
        summary = self._run_trainer(trainer, spec)
        self._prune_attempts([*attempts, attempt])
        result = None
        if summary.get("status") != "interrupted":
            result = self._finish_task(task_root, spec, summary, attempt / "final.pt",
                                       Path(trainer.best_checkpoint), [*attempts, attempt])
        trainer = optimizer = model = None
        gc.collect()
        if self.backend.device.type == "mps":
            torch.mps.empty_cache()
        return result

    def _retain_diagnostics(self, spec):
        """E0 retains the first three full-run ZO states for later diagnostics."""
        return (self.method == "zomuon" and spec["task_id"].startswith("seed_")
                and spec["seed"] < 3)

    def _run_trainer(self, trainer, spec):
        """Narrow orchestration hook; E0 retains its original validation schedule."""
        return trainer.run()

    def _evaluation_progress(self, row):
        self.event(row["kind"], **{k: v for k, v in row.items() if k != "kind"})

    def run(self):
        from .e0_analysis import commit_selection, generate_combined_report, generate_method_report

        self.initialize()
        trials = []
        for index, rate in enumerate(self.protocol.rates(self.method)):
            result = self.train_task(task_spec(self.method, f"trial_{index}", rate, self.protocol))
            if result is None or self.stop():
                return "interrupted"
            trials.append(result)
        selection = commit_selection(self.root / "selection.json", trials,
                                      budget=self.protocol.trial_budget, study_id=self.study_id)
        self.event("selection", chosen_rate=selection["chosen_rate"])
        seeds = []
        for seed in range(5):
            result = self.train_task(task_spec(self.method, f"seed_{seed}",
                                              selection["chosen_rate"], self.protocol))
            if result is None or self.stop():
                return "interrupted"
            seeds.append(result)
        frozen = seal({"study_id": self.study_id, "selection_sha256": file_sha256(
            self.root / "selection.json"), "checkpoints": [r["best_checkpoint"] for r in seeds]})
        path = self.root / "test_selection.json"
        if path.exists() and read_json(path) != frozen:
            raise ValueError("Frozen test checkpoint selection changed")
        atomic_json(path, frozen)
        from .e0_evaluation import verify_evaluation

        for seed, record in enumerate(seeds):
            if self.stop():
                return "interrupted"
            output = self.root / "tests" / f"seed_{seed}"
            identity = {"study_id": self.study_id, "seed": seed, "partition": "held_out",
                        "checkpoint": record["best_checkpoint"],
                        "selection_sha256": frozen["selection_sha256"]}
            if verify_evaluation(output, self.backend.held_out, self.backend.config, identity,
                                 category="test") is not None:
                self.event("test_skip", seed=seed)
                continue
            started = time.monotonic()
            model, _ = self.backend.load()
            self.event("model_load", test_seed=seed, elapsed_seconds=time.monotonic() - started)
            model.load_state_dict(load_checkpoint(Path(record["best_checkpoint"]["path"]))["model"])
            self.event("test_start", task_id=f"test_{seed}", stage="test", seed=seed, target=0)
            try:
                metrics = self.backend.evaluate(model, self.backend.held_out, output, identity,
                                                self.stop, self._evaluation_progress, "test")
                self.event("test_complete", seed=seed, output=str(output.resolve()), **metrics)
            except Exception as error:
                from .trainer import TrainingInterrupted

                if not isinstance(error, TrainingInterrupted):
                    raise
                return "interrupted"
            finally:
                del model
                gc.collect()
            if self.stop():
                return "interrupted"
        generate_method_report(self.root, method=self.method)
        combined = generate_combined_report(self.root.parent)
        if combined["status"] == "pending":
            print("Method complete; combined comparison pending the other method.", flush=True)
        atomic_json(self.root / "complete.json", seal({"study_id": self.study_id,
                    "status": "complete", "selection_sha256": frozen["selection_sha256"]}))
        self.event("state", stage="complete", status="complete")
        return "complete"


def status(root: Path, method: str) -> dict:
    """Read-only: no cache setup, locking, source writes, or model construction."""
    result = {"method": method, "root": str(root.resolve()), "status": "not_started",
              "completed_tasks": [], "pending_tasks": []}
    if not (root / "study.json").exists():
        result["pending_tasks"] = [*(f"trial_{i}" for i in range(3)),
                                   *(f"seed_{i}" for i in range(5)),
                                   *(f"test_{i}" for i in range(5))]
        return result
    study = verified_record(root / "study.json")
    if study["method"] != method or study["study_id"] != digest(study["identity"]):
        raise ValueError("Stored study method/identity integrity mismatch")
    result["study_id"] = study["study_id"]
    result["recorded_device"] = study["identity"].get("device")
    if "source" in study["identity"]:
        result["current_source_matches"] = source_snapshot() == study["identity"]["source"]
    if (root / "progress.json").exists():
        display = read_json(root / "progress.json")
        result["last_observed_progress"] = {key: display.get(key) for key in
            ("active_seconds", "current_task", "activity", "status")}
    for task in [*(f"trial_{i}" for i in range(3)), *(f"seed_{i}" for i in range(5))]:
        path = root / "tasks" / task / "complete.json"
        if path.exists():
            record = verified_record(path)
            if record["identity"]["study_id"] != study["study_id"]:
                raise ValueError(f"Task/study identity mismatch: {path}")
            for key in ("best_checkpoint", "final_checkpoint"):
                check_file(record[key])
            result["completed_tasks"].append(task)
        else:
            result["pending_tasks"].append(task)
    result["completed_tests"] = []
    if "foundation" in study["identity"]:
        from .data import load_examples
        from .e0_evaluation import verify_evaluation

        config = study["identity"]["foundation"]
        examples = load_examples("sst2", "held_out", config)
        for i in range(5):
            directory = root / "tests" / f"seed_{i}"
            if (directory / "evaluation.json").exists():
                identity = read_json(directory / "evaluation.json")["identity"]
                seed_task = verified_record(root / "tasks" / f"seed_{i}" / "complete.json")
                expected_identity = {"study_id": study["study_id"], "seed": i,
                    "partition": "held_out", "checkpoint": seed_task["best_checkpoint"],
                    "selection_sha256": file_sha256(root / "selection.json")}
                if identity != expected_identity:
                    raise ValueError("Test/study/selected-checkpoint identity mismatch")
                if verify_evaluation(directory, examples, config, identity) is not None:
                    result["completed_tests"].append(i)
    if (root / "complete.json").exists():
        final = verified_record(root / "complete.json")
        if final["study_id"] != study["study_id"] or result["pending_tasks"]:
            raise ValueError("Study completion record mismatches authoritative tasks")
        if final["selection_sha256"] != file_sha256(root / "selection.json"):
            raise ValueError("Study selection changed after completion")
        frozen = verified_record(root / "test_selection.json")
        if frozen["selection_sha256"] != final["selection_sha256"]:
            raise ValueError("Frozen test selection differs from completed study")
        result["status"] = "complete" if len(result["completed_tests"]) == 5 else "invalid"
    else:
        result["status"] = "partial"
    return result


def disk_estimate(method: str) -> dict:
    # Conservative full FP32 model + cached bases/serialization headroom.
    state = 650_000_000 if method == "zomuon" else 510_000_000
    retained = 100 if method == "zomuon" else 72
    return {"estimated_state_bytes": state, "estimated_study_bytes": state * retained,
            "minimum_safe_write_free_bytes": state * 3,
            "note": "Estimate includes initial/best/final, two rolling copies and ZO E2. "
                    "Interrupted lineage can require additional storage; no disk peak guarantee."}


def main(method: str):
    import json
    import shutil

    parser = argparse.ArgumentParser(description=f"Full resumable {method} E0 study. "
        "The user runs this command: three LR trials, five fresh seeds, held-out tests, reports.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/e0" / method,
                        help="Stable study root; rerun identical arguments to resume")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--status", action="store_true", help="Read-only; zero model calls")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status(args.output, method), indent=2))
        return
    from .runtime import select_device

    config, protocol = load_config(), Protocol()
    identity = study_identity(method, args.device, config, protocol)
    select_device(args.device)
    stop = StopRequest()
    previous_handler = signal.signal(signal.SIGINT, stop.handler)
    progress = None
    command = ".venv/bin/python -u scripts/e0_" + method + ".py"
    if args.output.resolve() != (ROOT / "runs/e0" / method).resolve():
        import shlex

        command += " --output " + shlex.quote(str(args.output))
    if args.device != "mps":
        command += " --device " + args.device
    try:
        with model_lock(ROOT / "runs/e0/.model.lock", {"method": method,
                        "study": str(args.output.resolve())}):
            estimate = disk_estimate(method)
            ancestor = args.output.resolve()
            while not ancestor.exists():
                ancestor = ancestor.parent
            free = shutil.disk_usage(ancestor).free
            print(f"Disk estimate: {estimate['estimated_study_bytes'] / 1e9:.1f} GB; "
                  f"free {free / 1e9:.1f} GB. {estimate['note']}", flush=True)
            if free < estimate["minimum_safe_write_free_bytes"]:
                raise OSError("Insufficient free space for atomic safe checkpoint writes")
            backend = ProductionBackend(config, args.device)
            study = Study(args.output, method, identity, backend, protocol=protocol, stop=stop)
            study.initialize()
            from .e0_progress import Progress

            progress = Progress(args.output, method,
                3 * protocol.trial_budget + 5 * protocol.full_budget,
                (3 * 3 + 5 * 21) * math.ceil(500 / 16) + 5 * math.ceil(1000 / 16))
            study.progress = progress
            result = study.run()
            progress.close(result)
            progress = None
            print(f"{result}: {args.output.resolve()}", flush=True)
            if result == "interrupted":
                print(f"Saved safe state. Resume with SAME command:\n{command}\n"
                      "A second interrupt/force quit can require the previous checkpoint.",
                      flush=True)
                raise SystemExit(130)
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if progress is not None:
            progress.close("interrupted" if stop() else "stopped")


if __name__ == "__main__":
    raise SystemExit("Use scripts/e0_mezo.py or scripts/e0_zomuon.py")
