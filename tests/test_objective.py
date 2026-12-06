from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from cs182_project.objective import answer_scores, classify_scores, objective


def test_causal_shift_answer_only_and_candidate_ce():
    # Answer at index 2 must use logits at index 1. Other rows are deliberately wrong.
    ids = torch.tensor([[0, 1, 2], [0, 1, 3]])
    logits = torch.full((2, 3, 4), -30.0, requires_grad=True)
    with torch.no_grad():
        logits[:, 1, :] = torch.tensor([0.0, 0.0, 2.0, 1.0])
    mask = torch.tensor([[False, False, True]] * 2)
    scores = answer_scores(logits, ids, torch.ones_like(ids), mask).reshape(1, 2)
    result = classify_scores(scores, torch.tensor([0]))
    assert result.predictions.tolist() == [0]
    assert result.loss.item() == pytest.approx(torch.log1p(torch.exp(torch.tensor(-1.0))).item())
    vocabulary_nll = -scores[0, 0].item()
    assert abs(vocabulary_nll - result.loss.item()) > 0.1
    result.loss.backward()
    assert logits.grad is not None
    assert logits.grad[:, 0, :].abs().sum() == 0
    assert logits.grad[:, 2, :].abs().sum() == 0
    assert logits.grad[:, 1, :].abs().sum() > 0


def test_multitoken_mean_padding_and_real_pad_token():
    ids = torch.tensor([[1, 0, 1, 2, 3], [0, 1, 2, 3, 1]])
    attention = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    answers = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 1, 1, 0]])
    logits = torch.arange(40, dtype=torch.float32).reshape(2, 5, 4) / 10
    actual = answer_scores(logits, ids, attention, answers)
    expected = torch.stack(
        [
            (F.log_softmax(logits[0, 2], -1)[2] + F.log_softmax(logits[0, 3], -1)[3]) / 2,
            (F.log_softmax(logits[1, 1], -1)[2] + F.log_softmax(logits[1, 2], -1)[3]) / 2,
        ]
    )
    torch.testing.assert_close(actual, expected)


def test_tie_first_and_invalid_masks():
    assert classify_scores(torch.tensor([[-4.0, -4.0]]), torch.tensor([1])).predictions.item() == 0
    ids = torch.tensor([[0, 1, 2]])
    for answer, attention in [
        ([[1, 0, 0]], [[1, 1, 1]]),
        ([[0, 0, 1]], [[1, 1, 0]]),
        ([[0, 0, 1]], [[1, 0, 1]]),
        ([[0, 0, 0]], [[1, 1, 1]]),
    ]:
        with pytest.raises(ValueError):
            answer_scores(torch.zeros(1, 3, 4), ids, torch.tensor(attention), torch.tensor(answer))


def test_objective_one_invocation_and_gradients():
    class Model:
        calls = 0
        logits = torch.randn(4, 3, 6, requires_grad=True)

        def __call__(self, **kwargs):
            self.calls += 1
            assert kwargs["use_cache"] is False
            assert kwargs["output_hidden_states"] is False
            return SimpleNamespace(logits=self.logits)

    model = Model()
    batch = {
        "input_ids": torch.tensor([[0, 4, 2], [0, 4, 3]] * 2),
        "attention_mask": torch.ones(4, 3, dtype=torch.long),
        "answer_mask": torch.tensor([[0, 0, 1]] * 4),
    }
    result = objective(model, batch, torch.tensor([0, 1]))
    result.loss.backward()
    assert model.calls == 1
    assert model.logits.grad.abs().sum() > 0
