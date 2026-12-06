"""Small shared representations, canonical hashes, and project-local paths."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("sst2", "rte", "boolq")
CANDIDATES = {"sst2": (" terrible", " great"), "rte": ("Yes", "No"), "boolq": ("Yes", "No")}


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    )


def setup_cache() -> None:
    # Set before importing the Hugging Face libraries; no global configuration edits.
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_config(path: str | Path = ROOT / "configs/foundation.yaml") -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text())
    expected = {task: list(candidates) for task, candidates in CANDIDATES.items()}
    if config["preprocessing"]["candidates"] != expected:
        raise ValueError("Configured candidate order must match the verified source templates")
    if config["preprocessing"]["original_label_to_candidate"] != {
        "sst2": {"0": 0, "1": 1},
        "rte": {"0": 0, "1": 1},
        "boolq": {"true": 0, "false": 1},
    }:
        raise ValueError("Configured gold mapping must match the verified source labels")
    fixed = {
        "model": {
            "repo": "facebook/opt-125m",
            "dtype": "float32",
            "attention_implementation": "eager",
        },
        "preprocessing": {
            "use_fast": False,
            "bos_token_id": 0,
            "pad_token_id": 1,
            "max_length": 2048,
            "padding_multiple": 8,
            "truncation": "preserve_bos_and_tail",
        },
        "evaluation": {
            "batch_examples": 16,
            "task_order": ["sst2", "rte", "boolq"],
            "scoring": "mean_answer_token_log_probability",
            "loss": "candidate_cross_entropy",
            "ties": "first_candidate",
            "use_cache": False,
            "output_attentions": False,
            "output_hidden_states": False,
            "dtype": "float32",
        },
    }
    for section, choices in fixed.items():
        for key, value in choices.items():
            if config[section][key] != value:
                raise ValueError(f"Unsupported Chunk 1 protocol setting: {section}.{key}")
    return config


def source_snapshot() -> dict[str, Any]:
    """Content-address the implementation actually used for a run."""
    paths = [ROOT / name for name in ("pyproject.toml", "uv.lock")]
    for folder in ("src", "scripts", "tests", "configs"):
        paths += [
            p for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in (".py", ".yaml")
        ]
    files = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
    }
    return {"files": files, "sha256": digest(files)}


@dataclass(frozen=True)
class Example:
    source_id: str
    task: str
    inputs: dict[str, str]
    original_label: int | bool

    @property
    def candidates(self) -> tuple[str, str]:
        return CANDIDATES[self.task]

    @property
    def target(self) -> int:
        if self.task == "boolq":
            if type(self.original_label) is not bool:
                raise ValueError("BoolQ requires the source boolean answer")
            return 0 if self.original_label else 1
        if type(self.original_label) is not int or self.original_label not in (0, 1):
            raise ValueError(f"Invalid {self.task} source label: {self.original_label!r}")
        return self.original_label
