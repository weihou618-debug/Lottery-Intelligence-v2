"""Transparent descriptive statistics and walk-forward evaluation.

No historical statistic can predict a genuinely random draw.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import random
from typing import Iterable

@dataclass(frozen=True)
class Draw:
    issue: str
    date: str
    front: tuple[int, ...]
    back: tuple[int, ...]

CONFIG = {
    "ssq": {"front_n": 6, "front_max": 33, "back_n": 1, "back_max": 16},
    "dlt": {"front_n": 5, "front_max": 35, "back_n": 2, "back_max": 12},
}

def validate_draw(game: str, draw: Draw) -> bool:
    c = CONFIG[game]
    return (len(draw.front) == c["front_n"] and len(set(draw.front)) == len(draw.front)
            and all(1 <= n <= c["front_max"] for n in draw.front)
            and len(draw.back) == c["back_n"] and len(set(draw.back)) == len(draw.back)
            and all(1 <= n <= c["back_max"] for n in draw.back))

def frequency(draws: Iterable[Draw], field: str = "front") -> Counter:
    result = Counter()
    for draw in draws:
        result.update(getattr(draw, field))
    return result

def number_table(draws: list[Draw], maximum: int, field: str = "front") -> list[dict]:
    counts = frequency(draws, field)
    last_seen = {}
    for index, draw in enumerate(draws):
        for n in getattr(draw, field):
            last_seen[n] = index
    total = len(draws)
    return [{"number": n, "count": counts[n], "rate": counts[n] / total if total else 0.0,
             "gap": total - 1 - last_seen[n] if n in last_seen else total}
            for n in range(1, maximum + 1)]

def shape_metrics(numbers: tuple[int, ...]) -> dict:
    nums = sorted(numbers)
    return {"sum": sum(nums), "span": nums[-1] - nums[0],
            "odd": sum(n % 2 for n in nums), "even": sum(n % 2 == 0 for n in nums),
            "consecutive_pairs": sum(1 for a, b in zip(nums, nums[1:]) if b == a + 1)}

def _weighted_pick(population: list[int], weights: list[float], count: int, rng: random.Random) -> tuple[int, ...]:
    chosen = []
    pool, w = population[:], weights[:]
    for _ in range(count):
        total = sum(w)
        target = rng.random() * total
        acc, idx = 0.0, len(pool) - 1
        for i, value in enumerate(w):
            acc += value
            if acc >= target:
                idx = i
                break
        chosen.append(pool.pop(idx)); w.pop(idx)
    return tuple(sorted(chosen))

def generate_ticket(game: str, history: list[Draw], seed: int | None = None) -> dict:
    c = CONFIG[game]
    rng = random.Random(seed)
    recent = history[-100:]
    def weights(field: str, maximum: int) -> list[float]:
        counts = frequency(recent, field)
        # Small smoothing keeps every legal number selectable. This is a transparent
        # heuristic, not a probability estimate or a claim of predictive advantage.
        return [1.0 + counts[n] * 0.65 for n in range(1, maximum + 1)]
    front = _weighted_pick(list(range(1, c["front_max"] + 1)), weights("front", c["front_max"]), c["front_n"], rng)
    back = _weighted_pick(list(range(1, c["back_max"] + 1)), weights("back", c["back_max"]), c["back_n"], rng)
    return {"front": front, "back": back, "metrics": shape_metrics(front),
            "method": "近100期频次平滑加权（启发式；不代表中奖概率更高）"}

def walk_forward_backtest(game: str, draws: list[Draw], window: int = 100, trials: int = 300, seed: int = 20261208) -> dict:
    """Evaluate one generated ticket per held-out draw using only earlier history.
    Compare aggregate hit counts with random tickets under the same rules.
    """
    if len(draws) <= window + 1:
        raise ValueError(f"至少需要 {window + 2} 期数据才能回测")
    c = CONFIG[game]
    test = draws[window:]
    rng = random.Random(seed)
    model_front = model_back = random_front = random_back = 0
    exact_front = exact_back = 0
    for i, actual in enumerate(test):
        past = draws[:window + i]
        ticket = generate_ticket(game, past, seed=seed + i)
        model_front += len(set(ticket["front"]) & set(actual.front))
        model_back += len(set(ticket["back"]) & set(actual.back))
        exact_front += int(set(ticket["front"]) == set(actual.front))
        exact_back += int(set(ticket["back"]) == set(actual.back))
        rf = set(rng.sample(range(1, c["front_max"] + 1), c["front_n"]))
        rb = set(rng.sample(range(1, c["back_max"] + 1), c["back_n"]))
        random_front += len(rf & set(actual.front))
        random_back += len(rb & set(actual.back))
    n = len(test)
    return {"draws": n, "window": window, "model_front_avg": model_front / n,
            "random_front_avg": random_front / n, "model_back_avg": model_back / n,
            "random_back_avg": random_back / n, "model_exact_front": exact_front,
            "model_exact_back": exact_back}
