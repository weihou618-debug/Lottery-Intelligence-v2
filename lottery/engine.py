"""Transparent lottery statistics, walk-forward evaluation and cautious parameter tuning.

This software does not predict random draws. "Training" here means selecting
heuristic parameters on earlier historical validation windows, never fitting
or claiming to learn a hidden lottery pattern.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import random
import math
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
    if game not in CONFIG: return False
    c = CONFIG[game]
    return (len(draw.front) == c["front_n"] and len(set(draw.front)) == len(draw.front)
            and all(1 <= n <= c["front_max"] for n in draw.front)
            and len(draw.back) == c["back_n"] and len(set(draw.back)) == len(draw.back)
            and all(1 <= n <= c["back_max"] for n in draw.back))

def frequency(draws: Iterable[Draw], field: str = "front") -> Counter:
    result = Counter()
    for draw in draws: result.update(getattr(draw, field))
    return result

def number_table(draws: list[Draw], maximum: int, field: str = "front") -> list[dict]:
    counts = frequency(draws, field); last_seen = {}
    for index, draw in enumerate(draws):
        for n in getattr(draw, field): last_seen[n] = index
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
    chosen = []; pool, w = population[:], weights[:]
    for _ in range(count):
        total = sum(w); target = rng.random() * total; acc = 0.0; idx = len(pool) - 1
        for i, value in enumerate(w):
            acc += value
            if acc >= target: idx = i; break
        chosen.append(pool.pop(idx)); w.pop(idx)
    return tuple(sorted(chosen))

def generate_ticket(game: str, history: list[Draw], seed: int | None = None,
                    alpha: float = 0.0, window: int = 100) -> dict:
    c = CONFIG[game]; rng = random.Random(seed); recent = history[-window:]
    def weights(field: str, maximum: int) -> list[float]:
        counts = frequency(recent, field)
        values = [counts[n] for n in range(1, maximum + 1)]
        mean = sum(values) / maximum
        variance = sum((x - mean) ** 2 for x in values) / maximum
        scale = variance ** 0.5
        if scale == 0:
            return [1.0] * maximum
        # Positive alpha favors recent hot numbers; negative alpha tests cold-number
        # bias. Exponential z-score weights stay positive and are scale-stable.
        zscores = [(x - mean) / scale for x in values]
        return [math.exp(max(-4.0, min(4.0, alpha * z))) for z in zscores]
    front = _weighted_pick(list(range(1, c["front_max"] + 1)), weights("front", c["front_max"]), c["front_n"], rng)
    back = _weighted_pick(list(range(1, c["back_max"] + 1)), weights("back", c["back_max"]), c["back_n"], rng)
    return {"front": front, "back": back, "metrics": shape_metrics(front),
            "alpha": alpha, "window": window,
            "method": f"近{window}期标准化频次权重 α={alpha:g}（正值偏热、负值偏冷；仅为启发式）"}

def _score_ticket(game: str, ticket: dict, actual: Draw) -> tuple[int, int]:
    return len(set(ticket["front"]) & set(actual.front)), len(set(ticket["back"]) & set(actual.back))

def tune_strategy(game: str, history: list[Draw], min_history: int = 160,
                  validation_size: int = 40, seed: int = 20261208) -> dict:
    """Choose heuristic settings on a trailing validation segment of supplied past data.
    Caller must pass only data available before the future draw being predicted.
    """
    if len(history) < min_history:
        raise ValueError(f"训练至少需要 {min_history} 期历史数据")
    split = len(history) - validation_size
    train, valid = history[:split], history[split:]
    candidates = [(w, a) for w in (30, 60, 100, 200) if w <= len(train)
                  for a in (-1.0, -0.5, -0.25, 0.0, 0.15, 0.35, 0.65, 1.0)]
    results = []
    for window, alpha in candidates:
        front_hits = back_hits = 0
        for i, actual in enumerate(valid):
            past = history[:split + i]
            ticket = generate_ticket(game, past, seed=seed + i, alpha=alpha, window=window)
            f, b = _score_ticket(game, ticket, actual); front_hits += f; back_hits += b
        results.append({"window": window, "alpha": alpha,
                        "front_avg": front_hits / len(valid), "back_avg": back_hits / len(valid)})
    # Front and back averages are normalized by number of balls to make games comparable.
    c = CONFIG[game]
    best = max(results, key=lambda x: (x["front_avg"] / c["front_n"] + x["back_avg"] / c["back_n"]))
    return {"selected": best, "validation_draws": len(valid), "candidates_tested": len(results),
            "warning": "参数只在过去验证段中表现较好，可能是随机波动；不代表未来中奖概率提升。"}

def walk_forward_backtest(game: str, draws: list[Draw], window: int = 100,
                          trials: int = 300, seed: int = 20261208) -> dict:
    if len(draws) <= window + 1:
        raise ValueError(f"至少需要 {window + 2} 期数据才能回测")
    c = CONFIG[game]; test = draws[window:]; rng = random.Random(seed)
    model_front = model_back = random_front = random_back = 0
    exact_front = exact_back = 0
    for i, actual in enumerate(test):
        past = draws[:window + i]
        ticket = generate_ticket(game, past, seed=seed + i, alpha=0.0, window=window)
        f, b = _score_ticket(game, ticket, actual)
        model_front += f; model_back += b
        exact_front += int(f == c["front_n"]); exact_back += int(b == c["back_n"])
        rf = set(rng.sample(range(1, c["front_max"] + 1), c["front_n"]))
        rb = set(rng.sample(range(1, c["back_max"] + 1), c["back_n"]))
        random_front += len(rf & set(actual.front)); random_back += len(rb & set(actual.back))
    n = len(test)
    return {"draws": n, "window": window, "model_front_avg": model_front / n,
            "random_front_avg": random_front / n, "model_back_avg": model_back / n,
            "random_back_avg": random_back / n, "model_exact_front": exact_front,
            "model_exact_back": exact_back}
