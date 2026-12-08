"""Leakage-safe adaptive number scoring with a permanent uniform baseline.

This is a model-selection experiment, not a claim that past lottery draws predict
future independent draws. Candidate distributions are accepted only when they
beat the uniform baseline in both chronological validation blocks; otherwise
the selector returns uniform probabilities.
"""
from __future__ import annotations

from math import exp, log
from typing import Iterable, Sequence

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
    """Return a normalized marginal distribution over 1..maximum."""
    if maximum < 1 or prior <= 0:
        raise ValueError("maximum and prior must be positive")
    selected = list(draws)
    if kind == "window" and parameter:
        selected = selected[-parameter:]
    counts = [0.0] * maximum
    total_weight = 0.0
    for age, draw in enumerate(reversed(selected)):
        weight = exp(-log(2) * age / parameter) if kind == "decay" and parameter else 1.0
        total_weight += weight
        for number in _draw_values(draw, field):
            if 1 <= number <= maximum:
                counts[number - 1] += weight
    denom = sum(counts) + prior * maximum
    if denom <= 0:
        return [1.0 / maximum] * maximum
    return [(value + prior) / denom for value in counts]


def _mean_log_score(
    history: Sequence[object], field: str, maximum: int,
    candidate: tuple[str, str, int], start: int, end: int,
) -> float:
    _, kind, parameter = candidate
    scores: list[float] = []
    for target_index in range(start, end):
        past = history[:target_index]
        probs = probabilities(past, field, maximum, kind, parameter)
        actual = _draw_values(history[target_index], field)
        scores.extend(log(max(probs[n - 1], 1e-15)) for n in actual)
    return sum(scores) / len(scores) if scores else float("-inf")


def select_model(
    history: Sequence[object], field: str, maximum: int,
    validation_size: int = 80, min_history: int = 160,
    minimum_gain: float = 0.001,
) -> dict:
    """Select only if a candidate beats uniform in both validation halves.

    Validation is chronological and every validation prediction sees only
    earlier draws. The returned distribution is refit on all supplied history.
    """
    if len(history) < min_history + validation_size:
        return {
            "selected": "uniform", "accepted": False,
            "reason": "历史数据不足，保留均匀基准",
            "probabilities": [1.0 / maximum] * maximum,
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
            "probabilities": [1.0 / maximum] * maximum,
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
