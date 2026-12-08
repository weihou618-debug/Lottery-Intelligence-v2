"""Persistence-filtered lottery inclusion model.

This is a research candidate, not a claim that lottery draws are predictable.
It looks for number-specific deviations that persist with the same direction
across three chronological blocks. A strict walk-forward selector keeps the
uniform model unless the candidate improves Brier score in both validation
halves. No hot/cold or overdue-number rules are used.
"""
from __future__ import annotations

from math import log
from typing import Sequence

EPS = 1e-9
PRIOR_STRENGTHS = (100.0, 250.0, 500.0, 1000.0, 2000.0)


def _values(draw: object, field: str) -> Sequence[int]:
    return getattr(draw, field)


def _uniform(maximum: int, draw_size: int) -> list[float]:
    return [draw_size / maximum] * maximum


def _normalize(values: list[float], target: float) -> list[float]:
    """Project probabilities onto [0,1] with the requested sum."""
    lo, hi = -1.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        total = sum(min(1.0 - EPS, max(EPS, x + mid)) for x in values)
        if total < target:
            lo = mid
        else:
            hi = mid
    shift = (lo + hi) / 2
    return [min(1.0 - EPS, max(EPS, x + shift)) for x in values]


def predict_probabilities(
    history: Sequence[object],
    field: str,
    maximum: int,
    draw_size: int,
    prior_strength: float = 500.0,
    min_history: int = 90,
) -> list[float]:
    """Estimate marginal inclusion rates from persistent historical bias.

    A number receives a non-zero adjustment only when its deviation from the
    uniform inclusion rate is material (>=0.75 binomial standard errors) and
    has the same sign in all three chronological blocks. The adjustment is
    strongly shrunk toward uniform and normalized to sum to draw_size.
    """
    if maximum < 1 or not 0 < draw_size < maximum or prior_strength <= 0:
        raise ValueError("invalid lottery dimensions or prior strength")
    n = len(history)
    base = draw_size / maximum
    if n < min_history:
        return _uniform(maximum, draw_size)

    counts = [0.0] * maximum
    block_size = n // 3
    block_counts = [[0.0] * maximum for _ in range(3)]
    block_lengths = [block_size, block_size, n - 2 * block_size]
    for index, draw in enumerate(history):
        block_index = min(2, index // block_size)
        for number in _values(draw, field):
            if 1 <= number <= maximum:
                counts[number - 1] += 1.0
                block_counts[block_index][number - 1] += 1.0
    rates = [count / n for count in counts]

    stable = [False] * maximum
    for number in range(maximum):
        signs = []
        material = True
        for block_index in range(3):
            bn = block_lengths[block_index]
            delta = block_counts[block_index][number] / bn - base
            se = (base * (1.0 - base) / bn) ** 0.5
            if abs(delta) < 0.75 * se:
                material = False
            signs.append(1 if delta > 0 else (-1 if delta < 0 else 0))
        stable[number] = material and signs[0] == signs[1] == signs[2] != 0

    shrink = n / (n + prior_strength)
    raw = [
        base + (shrink * (rates[i] - base) if stable[i] else 0.0)
        for i in range(maximum)
    ]
    return _normalize(raw, float(draw_size))


def _brier(history: Sequence[object], field: str, maximum: int,
           draw_size: int, prior_strength: float, start: int, end: int) -> float:
    losses = []
    for index in range(start, end):
        q = predict_probabilities(history[:index], field, maximum, draw_size,
                                  prior_strength=prior_strength)
        actual = set(_values(history[index], field))
        losses.extend((q[j] - (1.0 if j + 1 in actual else 0.0)) ** 2
                      for j in range(maximum))
    return sum(losses) / len(losses) if losses else float("inf")


def select_model(
    history: Sequence[object],
    field: str,
    maximum: int,
    draw_size: int,
    validation_size: int = 120,
    min_history: int = 240,
    minimum_gain: float = 0.00001,
) -> dict:
    """Select shrinkage only when it beats uniform in both time-ordered halves."""
    if len(history) < min_history + validation_size:
        return {
            "selected": "uniform",
            "accepted": False,
            "reason": "历史长度不足，保留均匀基准",
            "prior_strength": None,
            "probabilities": _uniform(maximum, draw_size),
            "validation_brier": None,
        }

    start = len(history) - validation_size
    middle = start + validation_size // 2
    baseline_a = _brier(history, field, maximum, draw_size, 1e30, start, middle)
    baseline_b = _brier(history, field, maximum, draw_size, 1e30, middle, len(history))
    accepted = []
    for prior in PRIOR_STRENGTHS:
        a = _brier(history, field, maximum, draw_size, prior, start, middle)
        b = _brier(history, field, maximum, draw_size, prior, middle, len(history))
        if a <= baseline_a - minimum_gain and b <= baseline_b - minimum_gain:
            accepted.append((a + b, prior, a, b))

    if not accepted:
        return {
            "selected": "uniform",
            "accepted": False,
            "reason": "候选模型未能在两个连续时间验证区间同时胜过均匀基准",
            "prior_strength": None,
            "probabilities": _uniform(maximum, draw_size),
            "validation_brier": {"uniform": [baseline_a, baseline_b]},
        }

    _, prior, score_a, score_b = min(accepted)
    return {
        "selected": "persistent_bias",
        "accepted": True,
        "reason": "持续偏差模型通过双时间区间验证",
        "prior_strength": prior,
        "probabilities": predict_probabilities(
            history, field, maximum, draw_size, prior_strength=prior
        ),
        "validation_brier": {
            "uniform": [baseline_a, baseline_b],
            "candidate": [score_a, score_b],
        },
    }
