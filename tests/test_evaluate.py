import math

import pytest
import torch

from cs182_project.core import Example, load_config
from cs182_project.evaluate import aggregate_records, score_examples


def test_regeneration_rejects_empty_directory(tmp_path):
    from cs182_project.evaluate import regenerate_validation

    with pytest.raises(ValueError, match="No saved validation"):
        regenerate_validation(tmp_path)


def test_configuration_rejects_claiming_unimplemented_protocol(tmp_path):
    import yaml

    config = load_config()
    config["model"]["dtype"] = "float16"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Unsupported.*model.dtype"):
        load_config(path)


def test_completed_output_refused_before_model_loading(tmp_path, monkeypatch):
    import sys

    from cs182_project.evaluate import main

    provenance = tmp_path / "provenance.json"
    provenance.write_text("original")
    monkeypatch.setattr(sys, "argv", ["evaluate", "--output", str(tmp_path)])
    with pytest.raises(FileExistsError, match="empty or new"):
        main()
    assert provenance.read_text() == "original"


def test_partial_batch_weights_saved_records_and_duplicate_rejection():
    rows = [
        {
            "source_id": str(i),
            "scores": [0.0, 0.0],
            "target": 0,
            "prediction": 0,
            "loss": math.log(2),
        }
        for i in range(16)
    ]
    rows.append(
        {
            "source_id": "last",
            "scores": [-4.0, 0.0],
            "target": 0,
            "prediction": 1,
            "loss": math.log1p(math.exp(4.0)),
        }
    )
    result = aggregate_records(rows)
    assert result["accuracy"] == 16 / 17
    assert result["loss"] == pytest.approx((16 * math.log(2) + rows[-1]["loss"]) / 17)
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate_records(rows + [rows[0]])
    rows[-1]["prediction"] = 0
    with pytest.raises(ValueError, match="does not agree"):
        aggregate_records(rows)


def test_evaluation_counts_actual_calls_and_partial_batch(monkeypatch):
    from types import SimpleNamespace

    import cs182_project.tokenization as tokenization
    from cs182_project.tokenization import TokenizedCandidate

    def encode(example, tokenizer, max_length):
        return [
            TokenizedCandidate((0, 4, 2 + i), (False, False, True), example.source_id, i, 3, 0)
            for i in range(2)
        ]

    class Model:
        training = False
        calls = 0

        def __call__(self, input_ids, **kwargs):
            self.calls += 1
            logits = torch.zeros(*input_ids.shape, 5)
            logits[:, :, 2] = 2
            return SimpleNamespace(logits=logits)

    monkeypatch.setattr(tokenization, "encode_example", encode)
    examples = [Example(str(i), "sst2", {"sentence": "hello"}, i % 2) for i in range(17)]
    model = Model()
    rows, measured = score_examples(model, None, examples, load_config(), torch.device("cpu"))
    assert len(rows) == 17
    assert model.calls == measured["model_calls"] == 2
    assert measured["candidate_sequences"] == 34
    assert measured["attended_tokens"] == 34 * 3
    assert measured["padded_tokens"] == 34 * 8
    assert aggregate_records(rows)["accuracy"] == 9 / 17
