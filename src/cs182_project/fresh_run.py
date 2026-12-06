"""Repeat one paper configuration with new outputs and no archived checkpoints."""

from __future__ import annotations

import argparse
import gc
import math
import signal
from pathlib import Path

from .core import ROOT, load_config
from .e0 import (
    ProductionBackend,
    Protocol,
    StopRequest,
    Study,
    check_file,
    seal,
    study_identity,
    task_spec,
)
from .e0_evaluation import verify_evaluation
from .e0_progress import Progress
from .e0_storage import atomic_json, model_lock, read_json
from .runtime import select_device
from .trainer import TrainingInterrupted
from .training_state import file_sha256, load_checkpoint

METHODS = ("mezo", "zomuon", "soft-variance", "exploratory-variance", "energy-shape")


def make_spec(method, seed, c, protocol):
    allowed = {"mezo": (None,), "zomuon": (None,), "soft-variance": (.25, 1., 4.),
               "exploratory-variance": (4., 8., 16.), "energy-shape": (8.,)}
    if method not in allowed or c not in allowed[method] or seed < 0:
        raise ValueError(f"Invalid seed/coefficient for {method}; use c in {allowed.get(method)}")
    base = "mezo" if method == "mezo" else "zomuon"
    rate = 3e-7 if base == "mezo" else .03
    return {**task_spec(base, f"seed_{seed}", rate, protocol), "variant": method, "c": c}


class FixedStudy(Study):
    def _retain_diagnostics(self, spec):
        return spec["variant"] == "zomuon" and super()._retain_diagnostics(spec)


class FixedBackend(ProductionBackend):
    def estimator(self, model, spec):
        variant = spec["variant"]
        if variant in ("mezo", "zomuon"):
            return super().estimator(model, spec)
        kwargs = dict(epsilon=spec["epsilon"], vector_learning_rate=spec["vector_learning_rate"],
                      rank=spec["protocol"]["rank"], q=4,
                      refresh_interval=spec["protocol"]["refresh_interval"],
                      basis_seed=spec["basis_seed"], basis_device="cpu")
        if variant == "soft-variance":
            from .soft_zomuon import SoftZOMuon

            return SoftZOMuon(model, c=spec["c"], matrix_learning_rate=spec["rate"], **kwargs)
        if variant == "exploratory-variance":
            from .exploration_optim import ExplorationZOMuon
            from .exploration_policy import BY_KEY

            return ExplorationZOMuon(model, candidate=BY_KEY[f"variance_c{spec['c']:g}"], **kwargs)
        from .followup_optim import EnergyShapeZOMuon

        return EnergyShapeZOMuon(model, **kwargs)


def run(output, spec, identity, backend, stop, *, protocol, score_test=False, progress=True):
    identity = {**identity, "fresh_run_schema": 1, "run_spec": spec}
    study = FixedStudy(output, spec["method"], identity, backend, protocol=protocol, stop=stop)
    study.initialize()
    batch_size = backend.config["evaluation"]["batch_examples"]
    validations = (1 + spec["budget"] // protocol.validation_interval) * math.ceil(
        len(backend.validation) / batch_size)
    tests = math.ceil(len(backend.held_out) / batch_size) if score_test else 0
    if progress:
        study.progress = Progress(study.root, spec["method"], spec["budget"], validations + tests)
    status = "failed"
    try:
        record = study.train_task(spec)
        if record is None or stop():
            status = "interrupted"
            return status
        if score_test:
            selection_path = study.root / "test_selection.json"
            selection = seal({"study_id": study.study_id,
                              "checkpoint": record["best_checkpoint"]})
            if selection_path.exists() and read_json(selection_path) != selection:
                raise ValueError("Frozen test selection changed")
            if not selection_path.exists():
                atomic_json(selection_path, selection)
            score_dir = study.root / "held-out"
            test_identity = {**selection, "selection_sha256": file_sha256(selection_path),
                             "partition": "held_out"}
            result = verify_evaluation(score_dir, backend.held_out, backend.config, test_identity,
                                       category="test")
            if result is None:
                study.event("test_start", task_id=f"test_{spec['seed']}", stage="test",
                            seed=spec["seed"], target=0)
                check_file(selection["checkpoint"])
                model, _ = backend.load()
                try:
                    model.load_state_dict(load_checkpoint(Path(selection["checkpoint"]["path"]))[
                        "model"])
                    result = backend.evaluate(model, backend.held_out, score_dir, test_identity,
                                               stop, study._evaluation_progress, "test")
                finally:
                    del model
                    gc.collect()
                study.event("test_complete", seed=spec["seed"], output=str(score_dir), **result)
            else:
                study.event("test_skip", seed=spec["seed"])
            print(f"Held-out accuracy: {result['accuracy']:.4f}; loss: {result['loss']:.6f}")
        best = record["best"]
        print(f"Selected validation checkpoint: {best['training_forwards']:,} training forwards; "
              f"accuracy {best['accuracy']:.4f}; loss {best['loss']:.6f}")
        status = "complete"
        return status
    except TrainingInterrupted:
        status = "interrupted"
        return status
    finally:
        if study.progress is not None:
            study.progress.close(status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--c", type=float)
    parser.add_argument("--output", type=Path, required=True, help="New or matching run directory")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--score-test", action="store_true",
                        help="Score after validation selection")
    args = parser.parse_args(argv)
    protocol = Protocol()
    try:
        spec = make_spec(args.method, args.seed, args.c, protocol)
    except ValueError as error:
        parser.error(str(error))
    output = args.output.resolve()
    if any(output.is_relative_to(ROOT / name) for name in ("paper", "data", "src", "configs")):
        parser.error("Choose a run output directory outside paper, data, src, and configs")
    select_device(args.device)
    config = load_config()
    identity = study_identity(spec["method"], args.device, config, protocol)
    stop = StopRequest()
    previous = signal.signal(signal.SIGINT, stop.handler)
    try:
        with model_lock(ROOT / "runs/e0/.model.lock", {"method": args.method,
                                                        "study": str(output)}):
            status = run(output, spec, identity, FixedBackend(config, args.device), stop,
                         protocol=protocol, score_test=args.score_test)
    finally:
        signal.signal(signal.SIGINT, previous)
    if status == "interrupted":
        print("Paused. Repeat the same command to resume.")
        return 130
    return 0
