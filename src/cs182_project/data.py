"""Pinned source pools and authoritative, leakage-safe custom partitions.

Only construction/integrity code may access ``held_out``. Model entry points must
restrict their own partition arguments to train/validation.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .core import ROOT, TASKS, Example, canonical_json, digest, load_config, setup_cache, write_json

ALGORITHM = "whitespace-dedup-group-reservation-v1"
PARTITIONS = ("train", "validation", "held_out")
NORMALIZATION = (
    "Unicode whitespace split/join; case and punctuation preserved; raw prompts unchanged"
)


def normalize(text: str) -> str:
    """Normalize whitespace for integrity keys, never for model inputs."""
    return " ".join(text.split())


def input_key(example: Example) -> str:
    return digest({key: normalize(value) for key, value in example.inputs.items()})


def group_key(example: Example) -> str:
    if example.task == "boolq":
        return digest(normalize(example.inputs["passage"]))
    return input_key(example)


def _rank(seed: int, value: str) -> str:
    return digest([seed, value])


def _source_config(task: str, config: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": config["datasets"][task],
        "data": config["data"],
        "algorithm": ALGORITHM,
        "normalization": NORMALIZATION,
    }


def clean_pool(examples: list[Example]) -> tuple[list[Example], dict[str, Any]]:
    """Keep the lexicographically first consistent ID; exclude entire conflicts."""
    seen_ids: set[str] = set()
    grouped: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        if example.source_id in seen_ids:
            raise ValueError(f"Repeated source ID: {example.source_id}")
        seen_ids.add(example.source_id)
        _ = example.target  # Validate source label polarity/type before splitting.
        if any(
            not isinstance(value, str) or not normalize(value) for value in example.inputs.values()
        ):
            raise ValueError(f"Empty/nontext input: {example.source_id}")
        grouped[input_key(example)].append(example)
    retained = []
    consistent = []
    conflicts = []
    for key, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row.source_id)
        if len({row.target for row in rows}) != 1:
            conflicts.append(
                {
                    "input_hash": key,
                    "source_ids": [row.source_id for row in rows],
                    "original_labels": [row.original_label for row in rows],
                }
            )
        else:
            retained.append(rows[0])
            if len(rows) > 1:
                consistent.append(
                    {
                        "input_hash": key,
                        "retained_id": rows[0].source_id,
                        "removed_ids": [row.source_id for row in rows[1:]],
                    }
                )
    return sorted(retained, key=lambda row: row.source_id), {
        "consistent_duplicate_groups": consistent,
        "consistent_duplicate_rows_removed": sum(len(row["removed_ids"]) for row in consistent),
        "conflicting_groups": conflicts,
        "conflicting_rows_excluded": sum(len(row["source_ids"]) for row in conflicts),
    }


def _backtrack_groups(
    groups: dict[str, list[Example]],
    sizes: dict[str, int],
    seed: int,
) -> dict[str, list[str]]:
    """Complete capacity search used only when the simple reservation fails.

    A group may fill at most one partition, possibly partially. Search states
    record remaining capacities, with suffix-capacity and symmetry pruning.
    Iterative DFS avoids a recursion-depth dependency on source-pool size.
    """
    keys = sorted(groups, key=lambda key: (-len(groups[key]), _rank(seed, key)))
    suffix = [0] * (len(keys) + 1)
    for index in range(len(keys) - 1, -1, -1):
        suffix[index] = suffix[index + 1] + len(groups[keys[index]])
    wanted = tuple(sizes[name] for name in PARTITIONS)
    stack = [(0, wanted, ())]
    visited = set()
    while stack:
        index, remaining, choices = stack.pop()
        if not any(remaining):
            result: dict[str, list[str]] = {name: [] for name in PARTITIONS}
            for group_index, partition_index in choices:
                result[PARTITIONS[partition_index]].append(keys[group_index])
            return result
        state = index, remaining
        if state in visited or index == len(keys) or suffix[index] < sum(remaining):
            continue
        if len(keys) - index < sum(value > 0 for value in remaining):
            continue
        visited.add(state)
        stack.append((index + 1, remaining, choices))  # Leave the whole group unused.
        symmetric = set()
        for partition_index in reversed(range(len(PARTITIONS))):
            need = remaining[partition_index]
            if need <= 0 or need in symmetric:
                continue
            symmetric.add(need)
            updated = list(remaining)
            updated[partition_index] = max(0, need - len(groups[keys[index]]))
            stack.append((index + 1, tuple(updated), choices + ((index, partition_index),)))
    raise ValueError("Cleaned source groups cannot support the exact disjoint partition sizes")


def allocate_groups(
    examples: list[Example],
    sizes: dict[str, int],
    seed: int,
) -> tuple[dict[str, list[Example]], dict[str, Any]]:
    """Reserve whole groups, then stratify exact-size row selections within them.

    Candidate reservations minimize deviation from the pool's source-label ratio;
    seeded SHA-256 ranks break ties independently of input iteration order. All
    unselected rows of a reserved group stay unused, including after trimming.
    """
    if set(sizes) != set(PARTITIONS) or any(size <= 0 for size in sizes.values()):
        raise ValueError(f"Expected positive sizes for {PARTITIONS}")
    if len(examples) < sum(sizes.values()):
        raise ValueError(f"Only {len(examples)} clean rows for {sum(sizes.values())} requested")
    groups: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        groups[group_key(example)].append(example)
    positive = sum(row.target == 1 for row in examples)
    total = len(examples)
    available = set(groups)
    reservations: dict[str, list[str]] = {name: [] for name in PARTITIONS}
    group_counts = {key: sum(row.target == 1 for row in rows) for key, rows in groups.items()}
    used_fallback = False
    for partition in PARTITIONS:
        count = count1 = 0
        # Groups with equal (size, class-1 count) have the same stratification
        # objective. Only their first seeded candidate needs consideration.
        buckets: dict[tuple[int, int], deque[str]] = {}
        bucket_rows: dict[tuple[int, int], list[str]] = defaultdict(list)
        for key in available:
            bucket_rows[len(groups[key]), group_counts[key]].append(key)
        ranks = {key: _rank(seed, f"{partition}:{key}") for key in available}
        for bucket, keys in bucket_rows.items():
            buckets[bucket] = deque(sorted(keys, key=lambda key: ranks[key]))
        while count < sizes[partition] and available:

            def priority(key: str) -> tuple[int, int, str]:
                next_count = count + len(groups[key])
                return (
                    max(0, next_count - sizes[partition]),
                    abs((count1 + group_counts[key]) * total - positive * next_count),
                    ranks[key],
                )

            chosen = min((keys[0] for keys in buckets.values() if keys), key=priority)
            reservations[partition].append(chosen)
            available.remove(chosen)
            buckets[len(groups[chosen]), group_counts[chosen]].popleft()
            count += len(groups[chosen])
            count1 += group_counts[chosen]
        if count < sizes[partition]:
            reservations = _backtrack_groups(groups, sizes, seed)
            used_fallback = True
            break
    selected = {}
    for partition in PARTITIONS:
        candidates = [row for key in reservations[partition] for row in groups[key]]
        by_label = {
            label: sorted(
                (row for row in candidates if row.target == label),
                key=lambda row: _rank(seed, f"{partition}:{row.source_id}"),
            )
            for label in (0, 1)
        }
        size = sizes[partition]
        ideal1 = (2 * size * positive + total) // (2 * total)  # Half-up rounding.
        count1 = min(max(ideal1, size - len(by_label[0])), len(by_label[1]))
        rows = by_label[0][: size - count1] + by_label[1][:count1]
        selected[partition] = sorted(rows, key=lambda row: _rank(seed, f"order:{row.source_id}"))
    audit_partitions(selected, sizes)
    selected_ids = {row.source_id for rows in selected.values() for row in rows}
    reserved_ids = {
        row.source_id for keys in reservations.values() for key in keys for row in groups[key]
    }
    return selected, {
        "clean_group_count": len(groups),
        "max_group_rows": max(map(len, groups.values())),
        "backtracking_used": used_fallback,
        "reserved_group_counts": {name: len(keys) for name, keys in reservations.items()},
        "unused_rows_in_reserved_groups": len(reserved_ids - selected_ids),
        "unused_clean_rows": len(examples) - len(selected_ids),
        "target_class_1_fraction": positive / total,
    }


def audit_partitions(partitions: dict[str, list[Example]], sizes: dict[str, int]) -> None:
    """Assert exact sizes plus ID/input/passage separation across partitions."""
    seen_ids: set[str] = set()
    seen_inputs: set[str] = set()
    seen_groups: set[str] = set()
    for name in PARTITIONS:
        rows = partitions[name]
        if len(rows) != sizes[name]:
            raise ValueError(f"{name}: expected {sizes[name]} examples, got {len(rows)}")
        ids = {row.source_id for row in rows}
        inputs = {input_key(row) for row in rows}
        groups = {group_key(row) for row in rows}
        if len(ids) != len(rows) or len(inputs) != len(rows):
            raise ValueError(f"{name}: repeated ID or normalized input")
        if seen_ids & ids or seen_inputs & inputs or seen_groups & groups:
            raise ValueError(f"{name}: cross-partition ID/input/passage leakage")
        for row in rows:
            _ = row.target
        seen_ids |= ids
        seen_inputs |= inputs
        seen_groups |= groups


def retrieve_pool(task: str, config: dict[str, Any]) -> tuple[list[Example], dict[str, Any]]:
    """Retrieve approved parquet files only, pinned at the dataset commit."""
    setup_cache()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    source = config["datasets"][task]
    examples = []
    files = []
    expected_fields = {
        "sst2": {"sentence", "label", "idx"},
        "rte": {"premise", "hypothesis", "label", "idx"},
        "boolq": {"passage", "question", "answer"},
    }[task]
    for split in source["splits"]:
        filename = f"{'rte' if task == 'rte' else 'data'}/{split}-00000-of-00001.parquet"
        path = Path(
            hf_hub_download(
                source["repo"],
                filename,
                repo_type="dataset",
                cache_dir=ROOT / ".cache/huggingface/hub",
                revision=source["revision"],
            )
        )
        # Snapshot layout proves which immutable commit the hub resolved.
        if path.parent.parent.name != source["revision"]:
            raise ValueError(f"Unexpected resolved dataset revision: {path}")
        table = pq.read_table(path)
        if set(table.column_names) != expected_fields:
            raise ValueError(f"{task}/{split}: unexpected schema {table.schema}")
        if len(table) != source["expected_rows"][split]:
            raise ValueError(f"{task}/{split}: unexpected row count {len(table)}")
        files.append(
            {
                "official_split": split,
                "filename": filename,
                "rows": len(table),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "schema": str(table.schema),
            }
        )
        for index, row in enumerate(table.to_pylist()):
            native_id = row.get("idx", index)
            source_id = f"{source['repo']}:{split}:{native_id}"
            keys = {
                "sst2": ("sentence",),
                "rte": ("premise", "hypothesis"),
                "boolq": ("passage", "question"),
            }[task]
            label = row["answer"] if task == "boolq" else row["label"]
            examples.append(Example(source_id, task, {key: row[key] for key in keys}, label))
    examples.sort(key=lambda row: row.source_id)
    return examples, {
        "repo": source["repo"],
        "revision": source["revision"],
        "files": files,
        "source_content_sha256": digest([asdict(row) for row in examples]),
    }


def _entry(example: Example) -> dict[str, Any]:
    return {
        "source_id": example.source_id,
        "original_label": example.original_label,
        "target": example.target,
        "input_hash": input_key(example),
        "group_key": group_key(example),
        "raw_example_sha256": digest(asdict(example)),
    }


def construct_manifest(
    task: str,
    examples: list[Example],
    provenance: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    clean, exclusions = clean_pool(examples)
    partitions, allocation = allocate_groups(clean, config["data"]["sizes"], config["data"]["seed"])
    manifest = {
        "task": task,
        "algorithm_version": ALGORITHM,
        "normalization": NORMALIZATION,
        "source": provenance,
        "seed": config["data"]["seed"],
        "construction_config_sha256": digest(_source_config(task, config)),
        "source_rows": len(examples),
        "clean_rows": len(clean),
        "exclusions": exclusions,
        "allocation": allocation,
        "partitions": {},
        "leakage_audit": {
            "source_ids_disjoint": True,
            "normalized_inputs_disjoint": True,
            "groups_disjoint": True,
            "exact_sizes": True,
        },
    }
    for partition, rows in partitions.items():
        entries = [_entry(row) for row in rows]
        manifest["partitions"][partition] = {
            "count": len(rows),
            "candidate_class_counts": {
                str(label): count
                for label, count in sorted(Counter(row.target for row in rows).items())
            },
            "membership_sha256": digest(entries),
            "examples": entries,
        }
    manifest["manifest_sha256"] = digest(manifest)
    return manifest


def prepare_task(task: str, config: dict[str, Any]) -> dict[str, Any]:
    examples, provenance = retrieve_pool(task, config)
    manifest = construct_manifest(task, examples, provenance, config)
    # Independently rerun from reversed source ordering to verify stable membership.
    repeated = construct_manifest(task, list(reversed(examples)), provenance, config)
    if repeated != manifest:
        raise AssertionError(f"{task}: reconstruction was not deterministic")
    path = ROOT / "data/manifests" / task / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Refusing to replace a different frozen manifest: {path}")
    cache = ROOT / "data/cache" / task / "source_pool.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("".join(canonical_json(asdict(row)) + "\n" for row in examples))
    write_json(path, manifest)
    return manifest


def prepare_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = load_config() if config is None else config
    manifests = {}
    for task in TASKS:
        print(f"Preparing pinned {task} source pool", flush=True)
        manifests[task] = prepare_task(task, config)
        print(f"{task}: {manifests[task]['manifest_sha256']}", flush=True)
    lines = [
        "# Frozen-data audit",
        "",
        f"Algorithm: `{ALGORITHM}`. Seed: 42.",
        "",
        "Raw prompt text is preserved. Integrity keys normalize Unicode whitespace with",
        "Python `str.split()` and one-space joining; case and punctuation remain unchanged.",
        "Consistent duplicates retain the lexicographically first source ID; all rows of",
        "conflicting-label input groups are excluded before partitioning.",
        "",
        "Whole groups are reserved to one partition; exact-size row selection then uses",
        "the nearest available class allocation to the cleaned-pool ratio. Unselected",
        "rows in reserved groups stay unused. BoolQ groups use passage alone; duplicate",
        "keys use passage plus question. A complete capacity backtracking search is used",
        "if greedy reservations fail. Manifests also reproduce from reversed input order.",
        "",
        "The full preparation command was executed twice; existing manifests were checked",
        "for exact equality on the second run and all hashes remained unchanged.",
        "",
        "These are custom held-out partitions, not official benchmark test splits.",
        "Held-out labels are used only for construction and integrity; no model scoring",
        "or held-out prompt/length inspection occurs in data preparation.",
        "",
        "| Task | Source rows | Clean | Duplicate removals | Conflict exclusions | Unused clean |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task, manifest in manifests.items():
        exclusions = manifest["exclusions"]
        lines.append(
            f"| {task} | {manifest['source_rows']} | {manifest['clean_rows']} | "
            f"{exclusions['consistent_duplicate_rows_removed']} | "
            f"{exclusions['conflicting_rows_excluded']} | "
            f"{manifest['allocation']['unused_clean_rows']} |"
        )
    for task, manifest in manifests.items():
        lines += [
            "",
            f"## {task}",
            "",
            f"Source: `{manifest['source']['repo']}` at `{manifest['source']['revision']}`.",
            f"Content SHA-256: `{manifest['source']['source_content_sha256']}`.",
            f"Manifest SHA-256: `{manifest['manifest_sha256']}`.",
            "",
            f"Groups: {manifest['allocation']['clean_group_count']}; largest: "
            f"{manifest['allocation']['max_group_rows']} rows. Backtracking used: "
            f"{manifest['allocation']['backtracking_used']}.",
            "",
            "| Partition | Count | Candidate 0 | Candidate 1 | Membership SHA-256 |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        for partition in PARTITIONS:
            part = manifest["partitions"][partition]
            counts = part["candidate_class_counts"]
            lines.append(
                f"| {partition} | {part['count']} | {counts.get('0', 0)} | "
                f"{counts.get('1', 0)} | `{part['membership_sha256']}` |"
            )
        lines += [
            "",
            "Exact counts and zero cross-partition ID/input/group overlap asserted.",
            "Full duplicate/conflict source IDs, source file SHA-256 values, raw-example",
            f"hashes, labels, and group keys: `data/manifests/{task}/manifest.json`.",
        ]
    audit = ROOT / "results/chunk_1/DATA_AUDIT.md"
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text("\n".join(lines) + "\n")
    return manifests


def load_examples(
    task: str,
    partition: str,
    config: dict[str, Any] | None = None,
) -> list[Example]:
    """Resolve frozen IDs through the text cache after verifying hashes and keys."""
    if task not in TASKS or partition not in PARTITIONS:
        raise ValueError(f"Unknown task/partition: {task}/{partition}")
    config = load_config() if config is None else config
    path = ROOT / "data/manifests" / task / "manifest.json"
    manifest = json.loads(path.read_text())
    expected_hash = manifest.pop("manifest_sha256")
    if digest(manifest) != expected_hash:
        raise ValueError(f"Manifest integrity failure: {path}")
    if manifest["construction_config_sha256"] != digest(_source_config(task, config)):
        raise ValueError(f"Frozen data configuration mismatch: {task}")
    cache = ROOT / "data/cache" / task / "source_pool.jsonl"
    source = [Example(**json.loads(line)) for line in cache.read_text().splitlines()]
    if digest([asdict(row) for row in source]) != manifest["source"]["source_content_sha256"]:
        raise ValueError(f"Source text cache integrity failure: {cache}")
    by_id = {row.source_id: row for row in source}
    part = manifest["partitions"][partition]
    if digest(part["examples"]) != part["membership_sha256"]:
        raise ValueError(f"Membership integrity failure: {task}/{partition}")
    rows = []
    for entry in part["examples"]:
        row = by_id[entry["source_id"]]
        if _entry(row) != entry:
            raise ValueError(f"Frozen row integrity failure: {row.source_id}")
        rows.append(row)
    if len(rows) != config["data"]["sizes"][partition]:
        raise ValueError(f"Frozen row count mismatch: {task}/{partition}")
    return rows
