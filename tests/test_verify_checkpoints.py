import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch
from cs182_project import tokenization
from cs182_project.core import Example, load_config
from cs182_project.evaluate import aggregate_records, score_examples
from cs182_project.tokenization import TokenizedCandidate
from safetensors.torch import save_file
from transformers import OPTConfig, OPTForCausalLM

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify_checkpoints.py"
SPEC = importlib.util.spec_from_file_location("verify_checkpoints", SCRIPT)
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


def tiny_model():
    settings = OPTConfig(
        vocab_size=9,
        hidden_size=8,
        ffn_dim=16,
        word_embed_proj_dim=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=16,
        dropout=0.0,
        use_cache=False,
    )
    settings._attn_implementation = "eager"
    return OPTForCausalLM(settings).eval()


@pytest.fixture
def mini_release(tmp_path, monkeypatch):
    def encode(example, tokenizer, max_length):
        return [
            TokenizedCandidate((0, 4, k + 2), (False, False, True), example.source_id, k, 3, 0)
            for k in range(2)
        ]

    monkeypatch.setattr(tokenization, "encode_example", encode)
    model = tiny_model()
    config = load_config()
    device = torch.device("cpu")
    examples = [Example(str(i), "sst2", {"sentence": "example"}, i % 2) for i in range(17)]
    records, timing = score_examples(model, None, examples, config, device)
    metrics = aggregate_records(records)
    assert timing["model_calls"] == 2  # includes a one-example final batch
    manifest = {
        "schema": "sst2-checkpoint-release-v1",
        "model": {"repo": "tiny-opt-fixture", "revision": "fixture"},
        "tied_weights": {"lm_head.weight": "model.decoder.embed_tokens.weight"},
        "data": {"examples": 17},
        "evaluation": {"model_calls": 2, "ce_absolute_tolerance": 1e-4},
    }
    state = dict(model.state_dict())
    assert (
        state.pop("lm_head.weight").data_ptr()
        == state["model.decoder.embed_tokens.weight"].data_ptr()
    )
    tensor_file = tmp_path / "model.safetensors"
    save_file(
        state,
        tensor_file,
        metadata={
            "base_model": "tiny-opt-fixture",
            "base_revision": "fixture",
            **manifest["tied_weights"],
        },
    )
    name = "opt125m-sst2-fixture-seed0"
    item = {
        "id": name,
        "asset": f"{name}.zip",
        "group": "main",
        "method": "fixture",
        "seed": 0,
        "selected_training_forwards": 1,
        "selected_update": 1,
        "original_trainer_sha256": "0" * 64,
        "expected_correct": metrics["correct"],
        "expected_ce": metrics["loss"],
        "weight_bytes": tensor_file.stat().st_size,
        "weight_sha256": verify.sha256(tensor_file),
    }
    license_file = tmp_path / "OPT-LICENSE.md"
    license_file.write_text("Test fixture license.\n")
    manifest["opt_license_sha256"] = verify.sha256(license_file)
    archive = tmp_path / item["asset"]
    with ZipFile(archive, "w") as zip_file:
        zip_file.write(tensor_file, "model.safetensors")
        zip_file.write(license_file, "OPT-LICENSE.md")
        zip_file.writestr("NOTICE.txt", verify.ATTRIBUTION + "\n")
        zip_file.writestr(
            "checkpoint.json",
            json.dumps(
                {
                    **item,
                    "model": manifest["model"],
                    "tied_weights": manifest["tied_weights"],
                }
            ),
        )
    item.update(archive_bytes=archive.stat().st_size, archive_sha256=verify.sha256(archive))
    manifest["checkpoints"] = [item]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(verify, "MANIFEST", path)
    return path, archive, (tiny_model(), None, examples, config, device)


def test_cli_scores_restored_tiny_model(mini_release, monkeypatch, capsys):
    _, archive, evaluator = mini_release
    monkeypatch.setattr(verify, "prepare_evaluator", lambda *args: evaluator)
    assert verify.main(["--assets-dir", str(archive.parent), "--device", "cpu"]) == 0
    assert "PASS: 1/1 checkpoints verified" in capsys.readouterr().out
    assert torch.equal(
        evaluator[0].get_input_embeddings().weight, evaluator[0].get_output_embeddings().weight
    )


def test_cli_rejects_a_forged_archive_without_running_model(mini_release, monkeypatch, capsys):
    _, archive, _ = mini_release
    monkeypatch.setattr(verify, "prepare_evaluator", lambda *args: pytest.fail("Loaded a model"))
    data = archive.read_bytes()
    archive.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    assert verify.main(["--assets-dir", str(archive.parent), "--integrity-only"]) == 1
    output = capsys.readouterr().out
    assert "Archive SHA-256 mismatch" in output
    assert "FAIL: 0/1 archives verified" in output


def test_score_check_rejects_wrong_count_and_loss():
    manifest = {
        "data": {"examples": 1000},
        "evaluation": {
            "model_calls": 63,
            "ce_absolute_tolerance": 1e-4,
        },
    }
    item = {"expected_correct": 840, "expected_ce": 0.38}
    metrics = {"examples": 1000, "correct": 840, "loss": 0.38009}
    verify.check_metrics(metrics, 63, item, manifest)
    with pytest.raises(ValueError, match="Correct count"):
        verify.check_metrics({**metrics, "correct": 841}, 63, item, manifest)
    with pytest.raises(ValueError, match="Candidate CE"):
        verify.check_metrics({**metrics, "loss": 0.38011}, 63, item, manifest)


def test_cli_reports_a_score_mismatch(mini_release, monkeypatch, capsys):
    _, archive, evaluator = mini_release
    monkeypatch.setattr(verify, "prepare_evaluator", lambda *args: evaluator)
    real_agg = verify.aggregate_records

    def wrong_count(records):
        metrics = real_agg(records)
        return {**metrics, "correct": metrics["correct"] + 1}

    monkeypatch.setattr(verify, "aggregate_records", wrong_count)
    assert verify.main(["--assets-dir", str(archive.parent), "--device", "cpu"]) == 1
    output = capsys.readouterr().out
    assert "Correct count" in output
    assert "FAIL: 0/1 checkpoints verified" in output
