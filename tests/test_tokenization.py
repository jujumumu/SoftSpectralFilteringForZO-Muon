"""Runtime tokenizer boundaries and length-derived padding/truncation."""

import pytest
import torch

from cs182_project.core import ROOT, Example, load_config
from cs182_project.tokenization import (
    EXPECTED_ANSWER_IDS,
    TokenizedCandidate,
    collate_candidates,
    encode_example,
    load_tokenizer,
)


@pytest.fixture(scope="module")
def tokenizer():
    specification = load_config()["tokenizers"][0]
    cached = (ROOT / ".cache/huggingface/hub/models--facebook--opt-125m/snapshots"
              / specification["revision"])
    required = ("config.json", "tokenizer_config.json", "special_tokens_map.json",
                "vocab.json", "merges.txt")
    if not all((cached / name).is_file() for name in required):
        pytest.skip("pinned tokenizer not cached; run scripts/fetch_model.py to enable")
    return load_tokenizer(**specification)


@pytest.mark.parametrize(
    "task,inputs,label",
    [
        ("sst2", {"sentence": " A lovely film. "}, 1),
        ("rte", {"premise": "\n A cat slept.", "hypothesis": "A cat was asleep."}, 0),
        ("boolq", {"passage": " A cat slept.", "question": "was a cat asleep?"}, True),
    ],
)
def test_complete_encoding_expected_answer_and_newline(tokenizer, task, inputs, label):
    candidates = encode_example(Example("train/1", task, inputs, label), tokenizer)
    for index, candidate in enumerate(candidates):
        assert candidate.input_ids[0] == 0
        assert sum(candidate.answer_mask) == 1
        assert candidate.answer_mask[-1]
        assert candidate.input_ids[-1] == EXPECTED_ANSWER_IDS[task][index]
        assert not candidate.answer_mask[0]
        if task != "sst2":
            assert candidate.input_ids[-2] == 50118


def test_preserve_bos_and_tail_including_answer(tokenizer):
    example = Example(
        "train/long", "boolq", {"passage": "word " * 100, "question": "is this a passage"}, False
    )
    original = encode_example(example, tokenizer)
    truncated = encode_example(example, tokenizer, max_length=16)
    for full, short in zip(original, truncated, strict=True):
        assert short.input_ids == (0, *full.input_ids[-15:])
        assert len(short.input_ids) == 16
        assert short.tokens_removed == full.original_length - 16
        assert short.input_ids[-1] == full.input_ids[-1]
        assert sum(short.answer_mask) == 1


def test_padding_attention_uses_lengths_even_with_literal_pad_token():
    first = TokenizedCandidate((0, 1, 9), (False, False, True), "a", 0, 3, 0)
    second = TokenizedCandidate((0, 5, 6, 9), (False, False, False, True), "a", 1, 4, 0)
    batch = collate_candidates([first, second])
    assert batch["input_ids"].shape == (2, 8)
    assert batch["attention_mask"][0].tolist() == [0, 0, 0, 0, 0, 1, 1, 1]
    assert batch["attention_mask"][1].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert batch["input_ids"][0, 6] == 1
    assert batch["attention_mask"][0, 6] == 1
    assert batch["answer_mask"].dtype == torch.bool
    assert batch["answer_mask"].sum().item() == 2
    assert not (batch["answer_mask"] & ~batch["attention_mask"].bool()).any()


def test_empty_or_overlong_batch_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        collate_candidates([])
    bad = TokenizedCandidate((0,) * 9, (False,) * 8 + (True,), "a", 0, 9, 0)
    with pytest.raises(ValueError, match="exceeds"):
        collate_candidates([bad], max_length=8)
