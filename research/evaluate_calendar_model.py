"""Strict chronological test of lunar/Ganzhi/Gregorian calendar factors."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from lottery.calendar_features import extract_calendar_features
from lottery.calendar_model import predict_selected, select_calendar_model
from lottery.data import load_history
from lottery.engine import CONFIG


def _brier(q: list[float], actual: set[int]) -> float:
    return sum((q[i] - (1.0 if i + 1 in actual else 0.0)) ** 2
               for i in range(len(q))) / len(q)


def _logloss(q: list[float], actual: set[int]) -> float:
    import math
    return -sum(
        math.log(max(1e-12, q[i])) if i + 1 in actual
        else math.log(max(1e-12, 1.0 - q[i]))
        for i in range(len(q))
    ) / len(q)


def _block_ci(values: list[float], seed: int, samples: int = 3000,
              block: int = 5) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(samples):
        sample = []
        while len(sample) < n:
            start = rng.randrange(n)
            sample.extend(values[(start + j) % n] for j in range(block))
        means.append(statistics.mean(sample[:n]))
    means.sort()
    return means[int(.025 * (samples - 1))], means[int(.975 * (samples - 1))]


def evaluate(game: str, test_draws: int = 1000, max_training: int = 800,
             update_every: int = 100, seed: int = 20261208,
             start_index: int | None = None) -> dict:
    draws = load_history(game)
    cfg = CONFIG[game]
    features = [extract_calendar_features(d.date) for d in draws]
    start = len(draws) - test_draws if start_index is None else start_index
    if start < 360 or start + test_draws > len(draws):
        raise ValueError("需要至少360期训练历史和指定测试期")

    rows = []
    selections = []
    test_end = start + test_draws
    for block_start in range(start, test_end, update_every):
        block_end = min(test_end, block_start + update_every)
        train_start = max(0, block_start - max_training)
        training = draws[train_start:block_start]
        training_features = features[train_start:block_start]
        front_selection = select_calendar_model(
            training, training_features, "front", cfg["front_max"],
            cfg["front_n"], validation_size=120, min_history=240,
            max_training=max_training,
        )
        back_selection = select_calendar_model(
            training, training_features, "back", cfg["back_max"],
            cfg["back_n"], validation_size=120, min_history=240,
            max_training=max_training,
        )
        selections.append({
            "first_target_issue": draws[block_start].issue,
            "front": {k: front_selection.get(k) for k in
                      ("accepted", "feature", "prior_strength", "reason")},
            "back": {k: back_selection.get(k) for k in
                     ("accepted", "feature", "prior_strength", "reason")},
        })
        for index in range(block_start, block_end):
            history_start = max(0, index - max_training)
            past = draws[history_start:index]
            past_features = features[history_start:index]
            target = draws[index]
            qf = predict_selected(
                past, past_features, features[index], front_selection,
                "front", cfg["front_max"], cfg["front_n"],
            )
            qb = predict_selected(
                past, past_features, features[index], back_selection,
                "back", cfg["back_max"], cfg["back_n"],
            )
            uf = [cfg["front_n"] / cfg["front_max"]] * cfg["front_max"]
            ub = [cfg["back_n"] / cfg["back_max"]] * cfg["back_max"]
            af, ab = set(target.front), set(target.back)
            rows.append({
                "issue": target.issue,
                "front_feature": front_selection.get("feature") if front_selection.get("accepted") else "uniform",
                "back_feature": back_selection.get("feature") if back_selection.get("accepted") else "uniform",
                "model_brier": (_brier(qf, af) + _brier(qb, ab)) / 2,
                "uniform_brier": (_brier(uf, af) + _brier(ub, ab)) / 2,
                "model_logloss": (_logloss(qf, af) + _logloss(qb, ab)) / 2,
                "uniform_logloss": (_logloss(uf, af) + _logloss(ub, ab)) / 2,
                "model_expected_hits": sum(qf[n - 1] for n in af) + sum(qb[n - 1] for n in ab),
                "uniform_expected_hits": sum(uf[n - 1] for n in af) + sum(ub[n - 1] for n in ab),
            })

    brier_gain = [r["uniform_brier"] - r["model_brier"] for r in rows]
    logloss_gain = [r["uniform_logloss"] - r["model_logloss"] for r in rows]
    low, high = _block_ci(brier_gain, seed)
    return {
        "game": game,
        "model": "Gregorian + lunar + Ganzhi + zodiac + five-element + solar-term factors",
        "tested_draws": len(rows),
        "test_start_index": start,
        "first_test_issue": rows[0]["issue"],
        "last_test_issue": rows[-1]["issue"],
        "max_training_draws": max_training,
        "refit_every_draws": update_every,
        "mean_brier_gain_vs_uniform": statistics.mean(brier_gain),
        "paired_block_bootstrap_95pct_ci_brier_gain": [low, high],
        "mean_logloss_gain_vs_uniform": statistics.mean(logloss_gain),
        "mean_expected_hits_model": statistics.mean(r["model_expected_hits"] for r in rows),
        "mean_expected_hits_uniform": statistics.mean(r["uniform_expected_hits"] for r in rows),
        "calendar_feature_selection_by_block": selections,
        "rows": rows,
        "leakage_rule": "target-date calendar is known; outcome labels are never used until after prediction; each model is selected on earlier history only and frozen for the next block",
        "interpretation": "Positive Brier/log-loss gain favors calendar factors. A confidence interval containing zero is not reliable evidence of advantage. This is exploratory association testing, not evidence that metaphysical factors affect fair random draws.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", choices=("ssq", "dlt"), default=("ssq", "dlt"))
    parser.add_argument("--test-draws", type=int, default=1000)
    parser.add_argument("--max-training", type=int, default=800)
    parser.add_argument("--update-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path, default=Path("research/results/calendar_model"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for game in args.games:
        result = evaluate(game, args.test_draws, args.max_training,
                          args.update_every, args.seed)
        summaries.append({k: v for k, v in result.items() if k != "rows"})
        (args.output / f"{game}_calendar_model.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summaries[-1], ensure_ascii=True, indent=2))
    (args.output / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
