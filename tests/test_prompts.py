"""Source strings and label polarity are experimental correctness contracts."""

import pytest

from cs182_project.core import Example
from cs182_project.prompts import render_candidate, render_prompt


@pytest.mark.parametrize("label", [0, 1])
def test_sst2_strip_and_verbalizers(label):
    example = Example("sst/train/1", "sst2", {"sentence": " \tGood film.\n "}, label)
    assert render_prompt(example) == "Good film. It was"
    assert render_candidate(example, 0) == "Good film. It was terrible"
    assert render_candidate(example, 1) == "Good film. It was great"
    assert example.target == label


def test_rte_label_order_newline_and_internal_whitespace():
    example = Example(
        "rte/train/1", "rte", {"premise": " \n A premise. ", "hypothesis": "An hypothesis. "}, 0
    )
    assert render_prompt(example) == (
        'A premise. \nDoes this mean that "An hypothesis. " is true? Yes or No?\n'
    )
    assert render_candidate(example, 0).endswith("No?\nYes")
    assert render_candidate(example, 1).endswith("No?\nNo")
    assert example.target == 0


@pytest.mark.parametrize(
    "question,formatted",
    [
        ("is NASA here", "Is NASA here?"),
        ("is NASA here?", "Is NASA here?"),
        ("iS NASA here?", "IS NASA here?"),
        (" is NASA here? ", " is NASA here? ?"),
    ],
)
@pytest.mark.parametrize("label,target", [(True, 0), (False, 1)])
def test_boolq_punctuation_capitalization_and_polarity(question, formatted, label, target):
    example = Example("boolq/train/1", "boolq", {"passage": " P. ", "question": question}, label)
    assert render_prompt(example) == f"P.  {formatted}\n"
    assert render_candidate(example, 0) == f"P.  {formatted}\nYes"
    assert render_candidate(example, 1) == f"P.  {formatted}\nNo"
    assert example.target == target


def test_boolq_empty_question_and_nonboolean_label_rejected():
    with pytest.raises(ValueError, match="Empty BoolQ question"):
        render_prompt(Example("bad", "boolq", {"passage": "P", "question": ""}, True))
    with pytest.raises(ValueError, match="boolean"):
        _ = Example("bad", "boolq", {}, 1).target
