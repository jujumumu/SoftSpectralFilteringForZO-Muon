"""Pinned MeZO templates without demonstrations or calibration.

The raw templates reproduce ``large_models/templates.py`` at commit
552cb1b710767f9a6e1dc8f9645d7640376f9941. Final prompt outer whitespace
matches the no-demonstration path in that revision's ``encode_prompt``.
"""

from __future__ import annotations

from .core import Example


def raw_prompt(example: Example) -> str:
    """Render the template before the source encoder's outer-space handling."""
    values = example.inputs
    if example.task == "sst2":
        return f"{values['sentence'].strip()} It was"
    if example.task == "rte":
        return (
            f"{values['premise']}\n"
            f'Does this mean that "{values["hypothesis"]}" is true? Yes or No?\n'
        )
    if example.task == "boolq":
        question = values["question"]
        if not question:
            raise ValueError(f"Empty BoolQ question in {example.source_id}")
        if not question.endswith("?"):
            question += "?"
        question = question[0].upper() + question[1:]
        return f"{values['passage']} {question}\n"
    raise ValueError(f"Unknown task: {example.task!r}")


def source_outer_whitespace(text: str) -> str:
    """Source no-demo path: strip literal spaces, then left whitespace.

    Internal spaces/newlines and the final answer-boundary newline survive.
    SST-2 additionally strips its sentence in the template itself. BoolQ's
    question is deliberately not stripped or title-cased.
    """
    return text.strip(" ").lstrip().strip(" ")


def render_prompt(example: Example) -> str:
    return source_outer_whitespace(raw_prompt(example))


def render_candidate(example: Example, candidate_index: int) -> str:
    if candidate_index not in (0, 1):
        raise ValueError(f"Expected candidate index 0 or 1, got {candidate_index}")
    return source_outer_whitespace(raw_prompt(example) + example.candidates[candidate_index])
