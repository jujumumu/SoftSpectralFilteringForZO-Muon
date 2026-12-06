import json
from dataclasses import asdict

import pytest

from cs182_project import data
from cs182_project.core import Example, canonical_json, digest, write_json
from cs182_project.data import (
    _backtrack_groups,
    allocate_groups,
    audit_partitions,
    clean_pool,
    construct_manifest,
    group_key,
    input_key,
    load_examples,
)


def example(index, text, label=0, task="sst2", question="question"):
    inputs = {"sentence": text} if task == "sst2" else {"passage": text, "question": question}
    return Example(f"source:train:{index}", task, inputs, label)


def test_deduplication_preserves_text_excludes_entire_conflicts():
    rows = [
        example(2, "a  b"),
        example(1, "a\nb"),
        example(3, "yes", 0),
        example(4, "yes ", 1),
        example(5, "A b", 1),
    ]
    clean, audit = clean_pool(rows)
    assert {row.source_id for row in clean} == {"source:train:1", "source:train:5"}
    assert next(row for row in clean if row.source_id.endswith(":1")).inputs["sentence"] == "a\nb"
    assert audit["consistent_duplicate_rows_removed"] == 1
    assert audit["conflicting_rows_excluded"] == 2
    assert audit["conflicting_groups"][0]["source_ids"] == ["source:train:3", "source:train:4"]
    assert clean_pool(list(reversed(rows))) == (clean, audit)


def test_exact_stratified_group_safe_reproducible_allocation():
    rows = [
        example(
            f"{passage}-{question}",
            f"passage {passage}",
            bool(question % 2),
            "boolq",
            f"question {question}",
        )
        for passage in range(18)
        for question in range(3)
    ]
    sizes = {"train": 10, "validation": 5, "held_out": 10}
    selected, audit = allocate_groups(rows, sizes, 42)
    repeated, second_audit = allocate_groups(list(reversed(rows)), sizes, 42)
    assert selected == repeated
    assert audit == second_audit
    audit_partitions(selected, sizes)
    owners = {}
    for partition, examples in selected.items():
        for row in examples:
            assert owners.setdefault(group_key(row), partition) == partition
    assert audit["unused_clean_rows"] == len(rows) - 25
    assert audit["unused_rows_in_reserved_groups"] > 0
    assert group_key(rows[0]) == group_key(rows[1])
    assert input_key(rows[0]) != input_key(rows[1])


def test_integrity_checks_reject_leakage_even_for_different_questions():
    rows = [
        example(1, "same passage", True, "boolq", "q1"),
        example(2, "same\npassage", False, "boolq", "q2"),
        example(3, "other passage", True, "boolq", "q3"),
    ]
    parts = dict(zip(("train", "validation", "held_out"), ([row] for row in rows), strict=True))
    with pytest.raises(ValueError, match="leakage"):
        audit_partitions(parts, {name: 1 for name in parts})


def test_capacity_backtracking_finds_valid_assignment_and_real_infeasibility():
    groups = {
        str(i): [example(f"{i}-{j}", f"text {i}-{j}") for j in range(count)]
        for i, count in enumerate((5, 3, 2, 2))
    }
    sizes = {"train": 5, "validation": 4, "held_out": 3}
    result = _backtrack_groups(groups, sizes, 42)
    assert len({key for keys in result.values() for key in keys}) == sum(map(len, result.values()))
    for name, keys in result.items():
        assert sum(len(groups[key]) for key in keys) >= sizes[name]
    with pytest.raises(ValueError, match="cannot support"):
        _backtrack_groups({"only": groups["0"] * 3}, {name: 1 for name in sizes}, 42)


def test_manifest_hashes_and_seed_are_reproducible():
    rows = [example(index, f"row {index}", index % 2) for index in range(30)]
    config = {
        "datasets": {"sst2": {"repo": "source", "revision": "pinned"}},
        "data": {"seed": 42, "sizes": {"train": 10, "validation": 5, "held_out": 10}},
    }
    provenance = {"source_content_sha256": digest([asdict(row) for row in rows])}
    first = construct_manifest("sst2", rows, provenance, config)
    assert first == construct_manifest("sst2", list(reversed(rows)), provenance, config)
    claimed = first.pop("manifest_sha256")
    assert claimed == digest(first)
    config["data"]["seed"] = 43
    assert claimed != construct_manifest("sst2", rows, provenance, config)["manifest_sha256"]


def test_source_label_type_and_origin_ids_are_not_conflated():
    assert Example("repo:train:0", "rte", {"premise": "p", "hypothesis": "h"}, 0).target == 0
    assert Example("repo:validation:0", "rte", {"premise": "x", "hypothesis": "h"}, 1).target == 1
    assert example(1, "p", True, "boolq").target == 0
    assert example(2, "p", False, "boolq").target == 1
    with pytest.raises(ValueError, match="boolean"):
        _ = example(3, "p", 1, "boolq").target


def test_loader_checks_authoritative_manifest_and_source_cache(tmp_path, monkeypatch):
    rows = [example(index, f"row {index}", index % 2) for index in range(6)]
    config = {
        "datasets": {"sst2": {"repo": "source", "revision": "pinned"}},
        "data": {"seed": 42, "sizes": {"train": 2, "validation": 2, "held_out": 2}},
    }
    provenance = {"source_content_sha256": digest([asdict(row) for row in rows])}
    manifest = construct_manifest("sst2", rows, provenance, config)
    path = tmp_path / "data/manifests/sst2/manifest.json"
    cache = tmp_path / "data/cache/sst2/source_pool.jsonl"
    write_json(path, manifest)
    cache.parent.mkdir(parents=True)
    original_cache = "".join(canonical_json(asdict(row)) + "\n" for row in rows)
    cache.write_text(original_cache)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    assert len(load_examples("sst2", "validation", config)) == 2
    cache.write_text(original_cache.replace("row 0", "row X"))
    with pytest.raises(ValueError, match="cache integrity"):
        load_examples("sst2", "validation", config)
    cache.write_text(original_cache)
    changed = json.loads(path.read_text())
    changed["seed"] = 43
    write_json(path, changed)
    with pytest.raises(ValueError, match="Manifest integrity"):
        load_examples("sst2", "validation", config)
    write_json(path, manifest)
    config["data"]["seed"] = 43
    with pytest.raises(ValueError, match="configuration mismatch"):
        load_examples("sst2", "validation", config)


@pytest.mark.parametrize("task", ["sst2", "rte", "boolq"])
def test_prepared_data_integrity_when_available(task):
    if not (data.ROOT / f"data/cache/{task}/source_pool.jsonl").exists():
        pytest.skip("Run scripts/prepare_data.py for source-backed integrity checks")
    config = data.load_config()
    partitions = {name: load_examples(task, name, config) for name in data.PARTITIONS}
    audit_partitions(partitions, config["data"]["sizes"])
    manifest = json.loads((data.ROOT / f"data/manifests/{task}/manifest.json").read_text())
    for name, rows in partitions.items():
        assert len(rows) == manifest["partitions"][name]["count"]
        assert {str(label): sum(row.target == label for row in rows) for label in (0, 1)} == (
            manifest["partitions"][name]["candidate_class_counts"]
        )
