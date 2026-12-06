"""Independent tiny analytical extraction checks; no pretrained model loads."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cs182_project.e2_measure import MetricAccumulator, _ExtractZOMuon, measure_context
from cs182_project.objective import objective
from cs182_project.soft_math import direction_variance
from cs182_project.soft_zomuon import SoftZOMuon
from cs182_project.zomuon import ZOMuon
from cs182_project.zomuon_math import production_filter


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[.2, -.1], [.3, .1], [-.2, .4]]))
        self.bias = nn.Parameter(torch.tensor([.1, -.2]))
        self.tied = self.weight


def state(model, **kwargs):
    return ZOMuon(model, rank=2, basis_seed=91, matrix_learning_rate=.03,
                  vector_learning_rate=1e-7, **kwargs).state_dict()


def linear_loss(model):
    return ((model.weight * torch.tensor([[1., -2.], [3., .5], [-1., 2.]])).sum()
            + (model.bias * torch.tensor([2., -3.])).sum())


def test_streamed_metrics_matches_explicit_stacking_and_zero_norm():
    accumulator = MetricAccumulator()
    d = [torch.tensor([[1., 2.], [3., -2.]]), torch.tensor([-.3, 1.])]
    g = [torch.tensor([[2., 3.], [-1., 2.]]), torch.tensor([2., .1])]
    for name, a, b in zip(("matrix", "vector"), d, g, strict=True):
        accumulator.add(name, a, b)
    actual = accumulator.result()
    ds = torch.cat([value.flatten().double() for value in d])
    gs = torch.cat([value.flatten().double() for value in g])
    assert actual["all"]["alignment"] == pytest.approx(torch.dot(ds, gs).item())
    assert actual["all"]["update_norm"] == pytest.approx(ds.norm().item())
    assert actual["all"]["gradient_norm"] == pytest.approx(gs.norm().item())
    assert actual["all"]["cosine"] == pytest.approx(torch.dot(ds, gs).item()/ds.norm()/gs.norm())
    zero = MetricAccumulator()
    zero.add("zero", torch.zeros(2), None)
    assert zero.result()["all"]["cosine"] is None
    assert zero.result()["all"]["undefined_cosine_reason"] == "zero_update_and_gradient_norm"


@pytest.mark.parametrize("completed", [0, 1000, 4000])
def test_extract_matches_baseline_estimates_stats_and_next_refresh(completed):
    model = Tiny()
    saved = state(model)
    if completed:
        # Build a valid archived state with deterministic cached last-update P.
        seed_opt = ZOMuon(model, rank=2, basis_seed=91, matrix_learning_rate=.03,
                          vector_learning_rate=1e-7)
        seed_opt._refresh_bases()
        saved = seed_opt.state_dict()
        saved["completed_updates"] = completed
        saved["basis_generation"] = completed // 100
    before = copy.deepcopy(saved)
    clone = Tiny()
    baseline = ZOMuon(clone, rank=2, basis_seed=91, matrix_learning_rate=.03,
                      vector_learning_rate=1e-7)
    baseline.load_state_dict(saved)
    capture = {}

    def grab(estimates, seed, coefficients):
        capture.update({n: value.clone() / 4 for n, value in estimates.items()})

    baseline._prepare_matrix_filters = grab
    reference = baseline.step(lambda: linear_loss(clone), seed=17)
    opt = _ExtractZOMuon(model, c=4., rank=2, basis_seed=91, matrix_learning_rate=.03,
                        vector_learning_rate=1e-7)
    opt.load_state_dict(saved)
    extracted = opt.step(lambda: linear_loss(model), seed=17)
    assert extracted["directional_coefficients"] == reference["directional_coefficients"]
    assert extracted["probe_losses"] == reference["probe_losses"]
    assert opt.basis_hash == baseline.basis_hash
    assert opt.basis_generation == completed // 100 + 1
    assert all(torch.equal(value, capture[name]) for name, value in opt.estimates.items())
    contributions = []
    for i, coefficient in enumerate(extracted["directional_coefficients"]):
        with opt.noise_stream(17 + i) as noise:
            contributions.append(dict(noise)["weight"] * coefficient)
    independent = direction_variance(opt.estimates["weight"], contributions, q=4, c=4.)
    assert opt._statistics["weight"] == independent
    assert torch.equal(saved["basis_rng"], before["basis_rng"])
    assert saved["basis_hash"] == before["basis_hash"]


def test_measure_all_groups_costs_exact_reset_rng_modes_and_reference():
    model = Tiny()
    model.train()
    model.bias.requires_grad_(False)
    saved = state(model)
    original = copy.deepcopy(model.state_dict())
    rng = torch.get_rng_state().clone()
    charges, snapshots, modes = [], [], []

    def loss():
        modes.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        assert not model.training
        snapshots.append(copy.deepcopy(model.state_dict()))
        return linear_loss(model)

    result = measure_context(model, loss, saved, 17, charge=charges.append)
    record = result["record"]
    assert charges.count("gradient_forward") == charges.count("backward") == 1
    assert charges.count("mezo_forward") == 2
    assert charges.count("zomuon_forward") == 5
    assert record["costs"]["model_forwards"] == len(snapshots) == 8
    assert modes == [(True, False)] + [(False, True)] * 7
    assert all(torch.equal(value, original[name]) for name, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
    assert model.training and not model.bias.requires_grad
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(snapshots[0]["weight"], original["weight"])
    # The shared estimator's center begins at original, after an exact reset.
    assert torch.equal(snapshots[3]["weight"], original["weight"])
    assert record["methods"]["mezo"]["all"]["parameter_groups"] == 2
    assert record["methods"]["soft"]["ordinary"] == record["methods"]["zomuon"]["ordinary"]
    gradient = torch.tensor([[1., -2.], [3., .5], [-1., 2.]])
    vg = torch.tensor([2., -3.])
    assert record["methods"]["mezo"]["all"]["gradient_norm"] == pytest.approx(
        torch.cat([gradient.flatten().double(), vg.double()]).norm().item())
    assert record["methods"]["mezo"]["all"]["alignment"] > 0
    assert record["reset_evidence"][-1]["before"] == "final_return_or_failure"
    # MeZO coefficient matches the source's Python central calculation.
    assert record["mezo"]["directional_derivative"] == (
        record["mezo"]["loss_plus"] - record["mezo"]["loss_minus"])/.002
    assert result["matrices"][0]["stats"]["S"] >= 0


@pytest.mark.parametrize("bad_call", [1, 2, 3, 4, 7, 8])
def test_failed_forward_restores_exact_original_and_counts_attempt(bad_call):
    model = Tiny()
    saved = state(model)
    original = copy.deepcopy(model.state_dict())
    calls, charges = 0, []

    def loss():
        nonlocal calls
        calls += 1
        if calls == bad_call:
            raise RuntimeError("injected forward failure")
        return linear_loss(model)

    with pytest.raises(Exception, match="injected forward failure"):
        measure_context(model, loss, saved, 33, charge=charges.append)
    assert sum(kind.endswith("forward") for kind in charges) == bad_call
    assert all(torch.equal(value, original[name]) for name, value in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_causal_candidate_ce_gradient_is_exact_original_gradient():
    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([[.1, -.2, .3, .4], [.2, .3, -.1, .2]]))
            self.bias = nn.Parameter(torch.zeros(4))

        def forward(self, input_ids, **kwargs):
            logits = self.weight[input_ids % 2] + self.bias
            return SimpleNamespace(logits=logits)

    model = TinyLM()
    batch = {"input_ids": torch.tensor([[0, 1, 2], [0, 1, 3]] * 2),
             "attention_mask": torch.ones(4, 3, dtype=torch.long),
             "answer_mask": torch.tensor([[0, 0, 1]] * 4)}
    labels = torch.tensor([0, 1])
    loss = objective(model, batch, labels).loss
    loss.backward()
    expected = math_norm([p.grad for p in model.parameters()])
    model.zero_grad(set_to_none=True)
    out = measure_context(model, lambda: objective(model, batch, labels).loss,
                          state(model), 33, charge=lambda _: None)
    assert out["record"]["gradient"]["loss"] == loss.item()
    assert out["record"]["methods"]["soft"]["all"]["gradient_norm"] == pytest.approx(expected)


def math_norm(tensors):
    return torch.cat([value.flatten().double() for value in tensors]).norm().item()


def test_candidate_metrics_independent_baseline_and_soft_update_reference():
    model = Tiny()
    saved = state(model)
    result = measure_context(model, lambda: linear_loss(model), saved, 17, charge=lambda _: None)
    h = result["matrices"][0]["h"]
    # Reconstruct the next basis independently; compare intended D, not the
    # baseline's rounded parameter subtraction, to avoid conflating drift.
    baseline = ZOMuon(model, rank=2, basis_seed=91, matrix_learning_rate=.03,
                      vector_learning_rate=1e-7)
    baseline.load_state_dict(saved)
    baseline._refresh_bases()
    g = torch.tensor([[1., -2.], [3., .5], [-1., 2.]])
    d = .03 * (baseline.bases["weight"] @ production_filter(h))
    assert result["record"]["methods"]["zomuon"]["matrix"]["alignment"] == pytest.approx(
        (d.double() * g.double()).sum().item(), rel=2e-7)
    # Actual accepted SoftZOMuon shares exact coefficients/stats from same state.
    soft_model = Tiny()
    soft = SoftZOMuon(soft_model, c=4., rank=2, basis_seed=91,
                     matrix_learning_rate=.03, vector_learning_rate=1e-7)
    # Different filter identity is deliberate, so initialize production soft's
    # state from baseline's numerical state fields using its own config.
    ss = soft.state_dict()
    for key in ("bases", "basis_generation", "basis_hash", "basis_rng", "completed_updates"):
        ss[key] = saved[key]
    soft.load_state_dict(ss)
    rec = soft.step(lambda: linear_loss(soft_model), seed=17)
    assert (rec["directional_coefficients"]
            == result["record"]["shared_estimate"]["directional_coefficients"])
    assert rec["soft_filter"]["details"][0]["S"] == result["matrices"][0]["stats"]["S"]


def test_zero_loss_gradients_and_candidates_give_explicit_null_cosine():
    model = Tiny()
    result = measure_context(model, lambda: sum(p.sum() * 0 for p in model.parameters()),
                             state(model), 1, charge=lambda _: None)
    for metrics in result["record"]["methods"].values():
        assert metrics["all"]["cosine"] is None
        assert metrics["all"]["undefined_cosine_reason"] == "zero_update_and_gradient_norm"


def test_mezo_accepted_coefficients_and_no_candidate_perturbation(monkeypatch):
    from cs182_project.mezo import MeZO

    model = Tiny()
    original = copy.deepcopy(model.state_dict())
    saved = state(model)
    scales = []
    perturb = MeZO.perturb

    def spy(self, seed, scale):
        scales.append(scale)
        return perturb(self, seed, scale)

    monkeypatch.setattr(MeZO, "perturb", spy)
    out = measure_context(model, lambda: linear_loss(model), saved, 17,
                          charge=lambda _: None)
    assert scales == [.001, -.002, .001]  # probes only, no candidate application
    clone = Tiny()
    clone.load_state_dict(original)
    accepted = MeZO(clone, epsilon=.001, learning_rate=3e-7)
    reference = accepted.step(lambda: linear_loss(clone), seed=out["record"]["mezo"]["seed"])
    assert (reference["directional_derivative"]
            == out["record"]["mezo"]["directional_derivative"])
    assert reference["loss_plus"] == out["record"]["mezo"]["loss_plus"]
    assert reference["loss_minus"] == out["record"]["mezo"]["loss_minus"]


def test_invalid_seed_refuses_before_charges_and_final_callback_cannot_break_reset():
    model = Tiny()
    saved = state(model)
    original = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="Base perturbation"):
        measure_context(model, lambda: pytest.fail("no calls"), saved, -1,
                        charge=lambda _: pytest.fail("no charges"))

    def phase(label):
        if label.startswith("shared ZO/soft probe 2/"):
            raise RuntimeError("dashboard error during probe")

    with pytest.raises(Exception, match="dashboard error"):
        measure_context(model, lambda: linear_loss(model), saved, 17,
                        charge=lambda _: None, phase=phase)
    assert all(torch.equal(value, original[name]) for name, value in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_tiny_actual_measurement_keeps_device_rng_and_original():
    model = Tiny().to("mps")
    saved = state(model)
    original = {name: value.cpu().clone() for name, value in model.state_dict().items()}
    rng = torch.mps.get_rng_state().clone()
    g = torch.tensor([[1., -2.], [3., .5], [-1., 2.]], device="mps")
    vg = torch.tensor([2., -3.], device="mps")
    out = measure_context(model, lambda: (model.weight * g).sum() + (model.bias * vg).sum(),
                          saved, 19, charge=lambda _: None)
    assert out["record"]["costs"]["model_forwards"] == 8
    assert out["record"]["costs"]["backwards"] == 1
    assert out["record"]["shared_estimate"]["direction_rng_device"] == "mps:0"
    assert torch.equal(rng, torch.mps.get_rng_state())
    assert all(torch.equal(value.cpu(), original[name])
               for name, value in model.state_dict().items())
    assert out["matrices"][0]["h"].device.type == "cpu"
