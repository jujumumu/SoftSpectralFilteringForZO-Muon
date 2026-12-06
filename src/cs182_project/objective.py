"""Differentiable answer scoring shared by every future estimator.

Inference mode is intentionally the caller's responsibility. We run the complete
candidate sequences, then select only answer-predicting rows before log-softmax.
This avoids a second full [sequences, length, vocabulary] allocation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass
class ClassificationOutput:
    scores: Tensor
    losses: Tensor
    predictions: Tensor

    @property
    def loss(self) -> Tensor:
        return self.losses.mean()


def answer_scores(
    logits: Tensor, input_ids: Tensor, attention_mask: Tensor, answer_mask: Tensor
) -> Tensor:
    """Return mean causal answer log-probability for each candidate sequence."""
    if logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
        raise ValueError("Logits must have shape [sequences, length, vocabulary]")
    if attention_mask.shape != input_ids.shape or answer_mask.shape != input_ids.shape:
        raise ValueError("Input, attention and answer masks must have identical shapes")
    answer_mask = answer_mask.bool()
    if torch.any(answer_mask[:, 0]) or torch.any(answer_mask & ~attention_mask.bool()):
        raise ValueError("Answers cannot occupy the first position or padding")
    valid = answer_mask[:, 1:]
    if torch.any(valid & ~attention_mask[:, :-1].bool()):
        raise ValueError("Every answer token must have an attended predecessor")
    rows, positions = valid.nonzero(as_tuple=True)
    counts = valid.sum(dim=1)
    if torch.any(counts == 0):
        raise ValueError("Every candidate must have at least one answer token")
    selected = logits[rows, positions].float()
    targets = input_ids[rows, positions + 1]
    token_scores = F.log_softmax(selected, dim=-1).gather(1, targets[:, None]).squeeze(1)
    sums = torch.zeros(input_ids.shape[0], device=logits.device, dtype=torch.float32)
    return sums.scatter_add(0, rows, token_scores) / counts


def classify_scores(scores: Tensor, targets: Tensor) -> ClassificationOutput:
    if scores.ndim != 2 or scores.shape[1] != 2 or targets.shape != scores.shape[:1]:
        raise ValueError("Expected binary scores [examples, 2] and targets [examples]")
    if torch.any((targets < 0) | (targets > 1)):
        raise ValueError("Candidate target must be 0 or 1")
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite candidate scores")
    return ClassificationOutput(
        scores, F.cross_entropy(scores, targets, reduction="none"), scores.argmax(dim=-1)
    )


def objective(model, batch: dict[str, Tensor], targets: Tensor) -> ClassificationOutput:
    """Exactly one model invocation for all candidates in an example minibatch."""
    if batch["input_ids"].shape[0] != 2 * targets.numel():
        raise ValueError("Flatten exactly two candidates per example in candidate order")
    outputs = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    )
    scores = answer_scores(
        outputs.logits, batch["input_ids"], batch["attention_mask"], batch["answer_mask"]
    )
    return classify_scores(scores.reshape(-1, 2), targets)
