"""Walk-forward calendar-factor screening; experimental, not a prediction claim."""
from __future__ import annotations

import statistics
from typing import Sequence

from lottery.calendar_features import FEATURE_KEYS, extract_calendar_features

PRIOR_STRENGTHS = (100.0, 300.0, 800.0)


def _uniform(maximum: int, draw_size: int) -> list[float]:
    return [draw_size / maximum] * maximum


def _project(values: list[float], total: float) -> list[float]:
    lo, hi = -1.0, 1.0
    for _ in range(64):
        shift = (lo + hi) / 2
        current = sum(min(1 - 1e-9, max(1e-9, x + shift)) for x in values)
        if current < total:
            lo = shift
        else:
            hi = shift
    shift = (lo + hi) / 2
    return [min(1 - 1e-9, max(1e-9, x + shift)) for x in values]


def _predict(history: Sequence[object], history_features: Sequence[dict],
             target_features: dict, feature_key: str, maximum: int,
             draw_size: int, prior_strength: float) -> list[float]:
    base = draw_size / maximum
    target_value = target_features.get(feature_key)
    matched_counts = [0.0] * maximum
    matched = 0
    for draw, features in zip(history, history_features):
        if target_value is None or features.get(feature_key) != target_value:
            continue
        matched += 1
        for number in getattr(draw, "front" if maximum in (33, 35) else "back"):
            if 1 <= number <= maximum:
                matched_counts[number - 1] += 1.0
    if matched == 0:
        return _uniform(maximum, draw_size)
    raw = [
        (matched_counts[i] + prior_strength * base) / (matched + prior_strength)
        for i in range(maximum)
    ]
    return _project(raw, float(draw_size))


def _brier(q: list[float], actual: set[int]) -> float:
    return sum((q[i] - (1.0 if i + 1 in actual else 0.0)) ** 2
               for i in range(len(q))) / len(q)


def select_calendar_model(draws: Sequence[object],
                          features: Sequence[dict[str, str]],
                          field: str, maximum: int, draw_size: int,
                          validation_size: int = 120,
                          min_history: int = 240,
                          max_training: int = 800) -> dict:
    if len(draws) != len(features):
        raise ValueError("开奖数据与历法特征数量不一致")
    if len(draws) < min_history + validation_size:
        return {"accepted": False, "selected": "uniform", "feature": None,
                "prior_strength": None, "reason": "历史长度不足"}

    start = len(draws) - validation_size
    middle = start + validation_size // 2
    baseline_scores = [[], []]
    candidate_scores: dict[tuple[str, float], tuple[list[float], list[float]]] = {}
    for key in FEATURE_KEYS:
        for prior in PRIOR_STRENGTHS:
            candidate_scores[(key, prior)] = ([], [])
    for index in range(start, len(draws)):
        segment = 0 if index < middle else 1
        history_start = max(0, index - max_training)
        past = draws[history_start:index]
        past_features = features[history_start:index]
        actual = set(getattr(draws[index], field))
        baseline_scores[segment].append(_brier(_uniform(maximum, draw_size), actual))
        for key in FEATURE_KEYS:
            for prior in PRIOR_STRENGTHS:
                q = _predict(past, past_features, features[index], key,
                             maximum, draw_size, prior)
                candidate_scores[(key, prior)][segment].append(_brier(q, actual))

    baseline = [statistics.mean(x) for x in baseline_scores]
    accepted = []
    for (key, prior), scores in candidate_scores.items():
        means = [statistics.mean(x) for x in scores]
        gains = [baseline[i] - means[i] for i in range(2)]
        if all(gain > 0.00001 for gain in gains):
            accepted.append((sum(means), key, prior, means, gains))
    if not accepted:
        return {
            "accepted": False, "selected": "uniform", "feature": None,
            "prior_strength": None,
            "reason": "历法因子未能在两个连续时间验证区间同时胜过均匀基准",
            "validation_brier_uniform": baseline,
        }
    _, key, prior, means, gains = min(accepted)
    return {
        "accepted": True, "selected": "calendar_conditioned",
        "feature": key, "prior_strength": prior,
        "reason": "历法因子通过双区间样本外验证",
        "validation_brier_uniform": baseline,
        "validation_brier_candidate": means,
        "validation_gain": gains,
    }


def predict_selected(history: Sequence[object],
                     history_features: Sequence[dict[str, str]],
                     target_features: dict[str, str],
                     selection: dict, field: str,
                     maximum: int, draw_size: int) -> list[float]:
    if not selection.get("accepted"):
        return _uniform(maximum, draw_size)
    return _predict(history, history_features, target_features,
                    selection["feature"], maximum, draw_size,
                    selection["prior_strength"])
