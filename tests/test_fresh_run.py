"""Public training command wiring, using only the existing tiny test backend."""

import pytest
from test_e0_workflow import TINY, TinyBackend, TinyLM, encode

from cs182_project.e0 import StopRequest
from cs182_project.fresh_run import FixedBackend, make_spec, run


class Backend(TinyBackend, FixedBackend):
    pass


@pytest.mark.parametrize("method,c", [
    ("mezo", None), ("zomuon", None), ("soft-variance", .25), ("soft-variance", 4.),
    ("exploratory-variance", 8.), ("exploratory-variance", 16.), ("energy-shape", 8.),
])
def test_public_methods_construct_original_estimators(method, c):
    spec = make_spec(method, 2, c, TINY)
    estimator = Backend().estimator(TinyLM(), spec)
    assert estimator.calls_per_step == (2 if method == "mezo" else 5)


def test_public_run_selects_scores_and_reuses_existing_results(tmp_path, monkeypatch):
    monkeypatch.setattr("cs182_project.tokenization.encode_example", encode)
    backend = Backend()
    spec = make_spec("soft-variance", 0, 4., TINY)
    args = (tmp_path / "new-run", spec, {"fixture": True}, backend, StopRequest())
    assert run(*args, protocol=TINY, score_test=True) == "complete"
    assert backend.loads == 2
    assert (args[0] / "held-out/summary.json").is_file()
    assert run(*args, protocol=TINY, score_test=True) == "complete"
    assert backend.loads == 2
