"""Leakage-safe adaptive inclusion-probability models.

The output is a marginal probability that each number appears in a draw.
Probabilities sum to the number of balls drawn (not one). Candidates are
accepted only if they beat the uniform inclusion baseline in both chronological
validation blocks. This is research tooling, not a claim of predictive edge.
"""
from __future__ import annotations

from math import exp, log
from typing import Sequence

CANDIDATES = (
    ("uniform", "uniform", 0),
    ("bayes_all", "bayes", 0),
    ("recent_30", "window", 30),
    ("recent_60", "window", 60),
    ("recent_100", "window", 100),
    ("decay_30", "decay", 30),
    ("decay_60", "decay", 60),
    ("decay_120", "decay", 120),
)


def _draw_values(draw: object, field: str) -> Sequence[int]:
    return getattr(draw, field)


def probabilities(
    draws: Sequence[object], field: str, maximum: int,
    kind: str = "bayes", parameter: int = 0, prior: float = 1.0,
) -> list[float]:
    """Estimate marginal inclusion probabilities for numbers 1..maximum."""
    if maximum < 1 or prior <= 0:
        raise ValueError("maximum and prior must be positive")
    if kind not in {"uniform", "bayes", "window", "decay"}:
        raise ValueError("unknown probability model")
    selected = list(draws)
    if kind == "window" and parameter:
        selected = selected[-parameter:]
    draw_size = (
        sum(len(_draw_values(d, field)) for d in selected) / len(selected)
        if selected else 0.0
    )
    if not selected or kind == "uniform":
        return [draw_size / maximum] * maximum
    counts = [0.0] * maximum
    total_weight = 0.0
    for age, draw in enumerate(reversed(selected)):
        weight = exp(-log(2) * age / parameter) if kind == "decay" and parameter else 1.0
        total_weight += weight
        for number in _draw_values(draw, field):
            if 1 <= number <= maximum:
                counts[number - 1] += weight
    # Beta-style shrinkage toward the known uniform inclusion rate k / N.
    prior_rate = draw_size / maximum
    denom = total_weight + prior
    return [
        min(1.0, max(1e-12, (value + prior * prior_rate) / denom))
        for value in counts
    ]


def _mean_log_score(
    history: Sequence[object], field: str, maximum: int,
    candidate: tuple[str, str, int], start: int, end: int,
) -> float:
    _, kind, parameter = candidate
    scores: list[float] = []
    for target_index in range(start, end):
        past = history[:target_index]
        q = probabilities(past, field, maximum, kind, parameter)
        actual = set(_draw_values(history[target_index], field))
        for number, probability in enumerate(q, start=1):
            p = min(1 - 1e-12, max(1e-12, probability))
            scores.append(log(p) if number in actual else log(1 - p))
    return sum(scores) / len(scores) if scores else float("-inf")


def select_model(
    history: Sequence[object], field: str, maximum: int,
    validation_size: int = 80, min_history: int = 160,
    minimum_gain: float = 0.0001,
) -> dict:
    """Select only if a candidate beats uniform in both validation halves.

    Each validation prediction sees only earlier draws. If no candidate passes,
    uniform is retained. The selected model is refit on all supplied history.
    """
    if maximum < 1:
        raise ValueError("maximum must be positive")
    if len(history) < min_history + validation_size:
        return {
            "selected": "uniform", "accepted": False,
            "reason": "历史数据不足，保留均匀基准",
            "probabilities": probabilities(history, field, maximum, "uniform"),
            "validation_size": 0,
        }
    start = len(history) - validation_size
    midpoint = start + validation_size // 2
    baseline = CANDIDATES[0]
    baseline_a = _mean_log_score(history, field, maximum, baseline, start, midpoint)
    baseline_b = _mean_log_score(history, field, maximum, baseline, midpoint, len(history))
    evaluated = []
    for candidate in CANDIDATES[1:]:
        a = _mean_log_score(history, field, maximum, candidate, start, midpoint)
        b = _mean_log_score(history, field, maximum, candidate, midpoint, len(history))
        evaluated.append((candidate, a, b))
    eligible = [
        item for item in evaluated
        if item[1] >= baseline_a + minimum_gain
        and item[2] >= baseline_b + minimum_gain
    ]
    if not eligible:
        return {
            "selected": "uniform", "accepted": False,
            "reason": "候选模型未能在两个时间验证区间稳定胜过均匀基准",
            "probabilities": probabilities(history, field, maximum, "uniform"),
            "validation_size": validation_size,
            "baseline_log_score": (baseline_a + baseline_b) / 2,
        }
    candidate, score_a, score_b = max(eligible, key=lambda item: item[1] + item[2])
    name, kind, parameter = candidate
    return {
        "selected": name, "accepted": True,
        "reason": "候选模型在两个时间验证区间均达到预设门槛",
        "probabilities": probabilities(history, field, maximum, kind, parameter),
        "validation_size": validation_size,
        "validation_log_score": (score_a + score_b) / 2,
        "baseline_log_score": (baseline_a + baseline_b) / 2,
    }
