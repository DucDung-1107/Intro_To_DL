import math

import torch

from multisurv4.losses.discrete_time import DiscreteTimeSurvivalNLL


def _constant_q_logits(q: float, batch: int = 1, intervals: int = 3) -> torch.Tensor:
    value = math.log(q / (1 - q))
    return torch.full((batch, intervals), value)


def test_event_likelihood_survives_then_fails() -> None:
    loss = DiscreteTimeSurvivalNLL(
        torch.tensor([0.0, 1.0, 2.0, 3.0]), paper_normalization=False
    )
    actual = loss(_constant_q_logits(0.8), torch.tensor([1.5]), torch.tensor([1]))
    expected = -math.log(0.8) - math.log(0.2)
    assert torch.isclose(actual, torch.tensor(expected), atol=1e-6)


def test_event_on_boundary_enters_next_left_closed_interval() -> None:
    loss = DiscreteTimeSurvivalNLL(
        torch.tensor([0.0, 1.0, 2.0, 3.0]), paper_normalization=False
    )
    actual = loss(_constant_q_logits(0.8), torch.tensor([1.0]), torch.tensor([1]))
    expected = -math.log(0.8) - math.log(0.2)
    assert torch.isclose(actual, torch.tensor(expected), atol=1e-6)


def test_paper_midpoint_censoring_rule() -> None:
    loss = DiscreteTimeSurvivalNLL(
        torch.tensor([0.0, 1.0, 2.0, 3.0]),
        censoring="paper_midpoint",
        paper_normalization=False,
    )
    actual = loss(_constant_q_logits(0.8), torch.tensor([1.6]), torch.tensor([0]))
    assert torch.isclose(actual, torch.tensor(-2 * math.log(0.8)), atol=1e-6)


def test_completed_interval_censoring_rule() -> None:
    loss = DiscreteTimeSurvivalNLL(
        torch.tensor([0.0, 1.0, 2.0, 3.0]),
        censoring="completed_intervals",
        paper_normalization=False,
    )
    actual = loss(_constant_q_logits(0.8), torch.tensor([1.6]), torch.tensor([0]))
    assert torch.isclose(actual, torch.tensor(-math.log(0.8)), atol=1e-6)


def test_paper_normalization_matches_original_scale() -> None:
    base = DiscreteTimeSurvivalNLL(
        torch.tensor([0.0, 1.0, 2.0, 3.0]), paper_normalization=False
    )
    paper = DiscreteTimeSurvivalNLL(
        torch.tensor([0.0, 1.0, 2.0, 3.0]), paper_normalization=True
    )
    logits = _constant_q_logits(0.8)
    args = (logits, torch.tensor([1.5]), torch.tensor([1]))
    assert torch.isclose(paper(*args), base(*args) / 6, atol=1e-7)

