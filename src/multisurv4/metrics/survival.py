"""Dependency-light censoring-aware survival metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def harrell_c_index(time: ArrayLike, event: ArrayLike, risk: ArrayLike) -> float:
    """Compute Harrell's concordance index for right-censored outcomes.

    Higher ``risk`` must mean shorter predicted survival. Pairs are comparable
    when the earlier observed time is an event. Risk ties receive half credit.
    """

    time_array = np.asarray(time, dtype=np.float64).reshape(-1)
    event_array = np.asarray(event, dtype=bool).reshape(-1)
    risk_array = np.asarray(risk, dtype=np.float64).reshape(-1)
    if not (len(time_array) == len(event_array) == len(risk_array)):
        raise ValueError("time, event, and risk must have equal length.")
    if len(time_array) == 0:
        raise ValueError("Metric input cannot be empty.")
    if not np.isfinite(time_array).all() or not np.isfinite(risk_array).all():
        raise ValueError("time and risk must be finite.")

    earlier_event = event_array[:, None] & (time_array[:, None] < time_array[None, :])
    comparable = int(earlier_event.sum())
    if comparable == 0:
        return float("nan")
    risk_difference = risk_array[:, None] - risk_array[None, :]
    concordant = (risk_difference > 0)[earlier_event].sum()
    tied = (risk_difference == 0)[earlier_event].sum()
    return float((concordant + 0.5 * tied) / comparable)


class KaplanMeierCensoring:
    """Kaplan-Meier estimator of G(t)=P(C>t) from training outcomes."""

    def __init__(self, time: ArrayLike, event: ArrayLike) -> None:
        time_array = np.asarray(time, dtype=np.float64).reshape(-1)
        event_array = np.asarray(event, dtype=bool).reshape(-1)
        if len(time_array) == 0 or len(time_array) != len(event_array):
            raise ValueError("time and event must be non-empty and have equal length.")
        if not np.isfinite(time_array).all() or (time_array < 0).any():
            raise ValueError("time must be finite and non-negative.")

        unique_times = np.unique(time_array)
        survival_after: list[float] = []
        survival = 1.0
        for current in unique_times:
            at_risk = np.sum(time_array >= current)
            censorings = np.sum((time_array == current) & ~event_array)
            if at_risk:
                survival *= 1.0 - censorings / at_risk
            survival_after.append(survival)
        self.times = unique_times
        self.survival_after = np.asarray(survival_after, dtype=np.float64)

    def predict(self, values: ArrayLike, *, left_limit: bool = False) -> NDArray[np.float64]:
        query = np.asarray(values, dtype=np.float64)
        side = "left" if left_limit else "right"
        indices = np.searchsorted(self.times, query, side=side) - 1
        output = np.ones_like(query, dtype=np.float64)
        valid = indices >= 0
        output[valid] = self.survival_after[indices[valid]]
        return output


def ipcw_brier_scores(
    train_time: ArrayLike,
    train_event: ArrayLike,
    test_time: ArrayLike,
    test_event: ArrayLike,
    survival_probabilities: ArrayLike,
    evaluation_times: ArrayLike,
    *,
    epsilon: float = 1e-8,
) -> NDArray[np.float64]:
    """Return IPCW Brier scores at fixed evaluation times.

    ``survival_probabilities`` must have shape ``[N_test, N_times]`` and contain
    predicted S(t) values at ``evaluation_times``.
    """

    test_time_array = np.asarray(test_time, dtype=np.float64).reshape(-1)
    test_event_array = np.asarray(test_event, dtype=bool).reshape(-1)
    probabilities = np.asarray(survival_probabilities, dtype=np.float64)
    grid = np.asarray(evaluation_times, dtype=np.float64).reshape(-1)
    if probabilities.shape != (len(test_time_array), len(grid)):
        raise ValueError(
            f"survival_probabilities must have shape [N_test, N_times]; got {probabilities.shape}."
        )
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Survival probabilities must be finite and lie in [0, 1].")

    censoring = KaplanMeierCensoring(train_time, train_event)
    event_weights = 1.0 / np.maximum(censoring.predict(test_time_array, left_limit=True), epsilon)
    scores = np.empty(len(grid), dtype=np.float64)
    for column, horizon in enumerate(grid):
        prediction = probabilities[:, column]
        observed_event = (test_time_array <= horizon) & test_event_array
        still_observed = test_time_array > horizon
        weight_at_horizon = 1.0 / max(float(censoring.predict([horizon])[0]), epsilon)
        contributions = np.zeros(len(test_time_array), dtype=np.float64)
        contributions[observed_event] = (
            prediction[observed_event] ** 2 * event_weights[observed_event]
        )
        contributions[still_observed] = (1.0 - prediction[still_observed]) ** 2 * weight_at_horizon
        scores[column] = contributions.mean()
    return scores


def integrated_brier_score(evaluation_times: ArrayLike, brier_scores: ArrayLike) -> float:
    """Integrate a Brier-score curve and normalize by its time range."""

    grid = np.asarray(evaluation_times, dtype=np.float64).reshape(-1)
    scores = np.asarray(brier_scores, dtype=np.float64).reshape(-1)
    if len(grid) != len(scores) or len(grid) < 2:
        raise ValueError("evaluation_times and brier_scores need equal length >= 2.")
    if not np.all(np.diff(grid) > 0):
        raise ValueError("evaluation_times must be strictly increasing.")
    return float(np.trapz(scores, grid) / (grid[-1] - grid[0]))
