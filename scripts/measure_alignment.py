#!/usr/bin/env python3
"""Repeat one alignment measurement on a trusted, locally generated ZO-Muon checkpoint."""

import argparse
import json
import random
from pathlib import Path

from cs182_project.core import ROOT, load_config
from cs182_project.e0 import ProductionBackend, Protocol, study_identity
from cs182_project.e0_storage import atomic_json, model_lock
from cs182_project.e2_measure import measure_context
from cs182_project.runtime import select_device
from cs182_project.training_state import DeterministicSampler, file_sha256, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Trusted initial.pt or update_*.pt from your own ZO-Muon run")
    parser.add_argument("--output", type=Path, required=True, help="New JSON path under runs/")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        parser.error("Choose a new JSON file under this checkout's runs/ directory")
    select_device(args.device)
    config = load_config()
    identity = study_identity("zomuon", args.device, config, Protocol())
    state = load_checkpoint(args.checkpoint)
    if state["compatibility"]["device"] != args.device:
        raise ValueError("Use the checkpoint's original device to replay its probe stream")
    spec = state["compatibility"]["task_identity"]["spec"]
    if (spec["method"] != "zomuon" or spec.get("variant", "zomuon") != "zomuon"
            or spec["rate"] != .03):
        raise ValueError("Use a baseline ZO-Muon checkpoint at the paper's matrix rate 0.03")
    with model_lock(ROOT / "runs/e0/.model.lock", {"method": "measure_alignment"}):
        if output.exists():
            raise FileExistsError(output)
        backend = ProductionBackend(config, args.device)
        sampler_state = state["training_state"]["sampler"]
        sampler = DeterministicSampler([e.source_id for e in backend.train],
                                       sampler_state["batch_size"], spec["seed"])
        sampler.load_state_dict(sampler_state)
        batch = sampler.next_batch()
        rng = random.Random()
        rng.setstate(state["training_state"]["perturbation_rng"])
        model, _ = backend.load()
        model.load_state_dict(state["model"])
        measured = measure_context(model, lambda: backend.loss(model, batch), state["estimator"],
                                   rng.randrange(1_000_000_000), charge=lambda _: None)
        atomic_json(output, {
            "schema": "fresh-alignment-v1", "seed": spec["seed"],
            "source_counters": state["counters"],
            "checkpoint_sha256": file_sha256(args.checkpoint),
            "manifest_sha256": identity["manifest_sha256"],
            "example_ids": [backend.train[i].source_id for i in batch],
            "measurement": measured["record"],
            "matrix_statistics": [{"name": row["name"], "stats": row["stats"]}
                                  for row in measured["matrices"]],
        })
    print(json.dumps({"output": str(output), "costs": measured["record"]["costs"]}, indent=2))


if __name__ == "__main__":
    main()
