"""Complete-string OPT tokenization and explicit answer/padding masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .core import ROOT, Example, setup_cache
from .prompts import raw_prompt, render_candidate, render_prompt

EXPECTED_ANSWER_IDS = {"sst2": (6587, 372), "rte": (9904, 3084), "boolq": (9904, 3084)}


@dataclass(frozen=True)
class TokenizedCandidate:
    input_ids: tuple[int, ...]
    answer_mask: tuple[bool, ...]
    example_id: str
    candidate_index: int
    original_length: int
    tokens_removed: int

    @property
    def attention_mask(self) -> tuple[int, ...]:
        return (1,) * len(self.input_ids)


def load_tokenizer(repo: str, revision: str) -> Any:
    """Load only tokenizer files at an immutable revision; enforce actual BOS."""
    setup_cache()
    from transformers import AutoTokenizer

    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Tokenizer revision must be a full immutable commit SHA")
    tokenizer = AutoTokenizer.from_pretrained(
        repo,
        revision=revision,
        use_fast=False,
        trust_remote_code=False,
        cache_dir=ROOT / ".cache/huggingface/hub",
    )
    tokenizer.bos_token_id = 0
    tokenizer.pad_token_id = 1
    tokenizer.padding_side = "left"
    if tokenizer.is_fast:
        raise RuntimeError("The source contract requires the slow OPT tokenizer")
    if not getattr(tokenizer, "add_bos_token", False):
        raise RuntimeError("The pinned OPT tokenizer must add BOS")
    encoded = tokenizer.encode("tokenizer check", add_special_tokens=True)
    plain = tokenizer.encode("tokenizer check", add_special_tokens=False)
    if encoded != [0, *plain] or tokenizer.pad_token_id != 1:
        raise RuntimeError("Actual tokenizer encoding violates BOS=0 / pad=1 policy")
    return tokenizer


def encode_example(
    example: Example, tokenizer: Any, max_length: int = 2048
) -> list[TokenizedCandidate]:
    """Encode each full prompted string, preserving BOS plus tail if necessary.

    Answer lengths reproduce the source's full-minus-unverbalized length
    calculation. We additionally require an unchanged token prefix and the
    audited answer IDs, so a boundary merge cannot silently score prompt text.
    """
    if max_length < 2:
        raise ValueError("max_length must leave room for BOS and an answer")
    source_prefix = raw_prompt(example).strip(" ")
    source_prefix_ids = tokenizer.encode(source_prefix, add_special_tokens=True)
    prefix_ids = tokenizer.encode(render_prompt(example), add_special_tokens=True)
    result = []
    for index in range(2):
        raw_complete = (raw_prompt(example) + example.candidates[index]).strip(" ")
        source_full_ids = tokenizer.encode(raw_complete, add_special_tokens=True)
        answer_length = len(source_full_ids) - len(source_prefix_ids)
        full_ids = tokenizer.encode(render_candidate(example, index), add_special_tokens=True)
        if answer_length <= 0 or full_ids[:-answer_length] != prefix_ids:
            raise ValueError(f"Unstable answer token boundary for {example.source_id}/{index}")
        if full_ids[-answer_length:] != [EXPECTED_ANSWER_IDS[example.task][index]]:
            raise ValueError(
                f"Unexpected label IDs for {example.source_id}/{index}: {full_ids[-answer_length:]}"
            )
        if full_ids[0] != 0:
            raise ValueError("Encoded BOS must be 0; use load_tokenizer()")
        if answer_length >= max_length:
            raise ValueError("Truncation would discard part of the candidate answer")
        original_length = len(full_ids)
        if original_length > max_length:
            full_ids = full_ids[:1] + full_ids[-(max_length - 1) :]
        answer_mask = [False] * (len(full_ids) - answer_length) + [True] * answer_length
        result.append(
            TokenizedCandidate(
                input_ids=tuple(full_ids),
                answer_mask=tuple(answer_mask),
                example_id=example.source_id,
                candidate_index=index,
                original_length=original_length,
                tokens_removed=original_length - len(full_ids),
            )
        )
    return result


def collate_candidates(
    candidates: list[TokenizedCandidate],
    pad_token_id: int = 1,
    padding_multiple: int = 8,
    max_length: int = 2048,
) -> dict[str, torch.Tensor]:
    """Flattened candidate rows with length-derived dynamic left padding.

    A literal pad token inside source text remains attended. Only introduced
    padding is masked. OPT uses the attention mask to compute position IDs.
    """
    if not candidates:
        raise ValueError("Cannot collate an empty candidate batch")
    if padding_multiple <= 0 or max_length % padding_multiple:
        raise ValueError("max_length must be divisible by a positive padding_multiple")
    longest = max(len(candidate.input_ids) for candidate in candidates)
    padded_length = ((longest + padding_multiple - 1) // padding_multiple) * padding_multiple
    if padded_length > max_length:
        raise ValueError("Candidate exceeds max_length; truncate in encode_example first")
    ids = torch.full((len(candidates), padded_length), pad_token_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    answer = torch.zeros_like(ids, dtype=torch.bool)
    for row, candidate in enumerate(candidates):
        length = len(candidate.input_ids)
        if (
            length < 2
            or len(candidate.answer_mask) != length
            or not any(candidate.answer_mask)
            or candidate.answer_mask[0]
        ):
            raise ValueError(f"Malformed candidate sequence for {candidate.example_id}")
        ids[row, -length:] = torch.tensor(candidate.input_ids, dtype=torch.long)
        attention[row, -length:] = 1
        answer[row, -length:] = torch.tensor(candidate.answer_mask, dtype=torch.bool)
    return {"input_ids": ids, "attention_mask": attention, "answer_mask": answer}
