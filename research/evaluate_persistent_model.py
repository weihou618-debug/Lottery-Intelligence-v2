"""Strict rolling evaluation for the persistence-filtered model."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from lottery.data import load_history
from lottery.engine import CONFIG
from lottery.persistent_model import predict_probabilities, select_model


def _losses(q: list[float], actual: set[int]) -> tuple[float, float, float]:
    brier = sum((q[i] - (1.0 if i + 1 in actual else 0.0)) ** 2
                for i in range(len(q))) / len(q)
    logloss = -sum(
        (1.0 if i + 1 in actual else 0.0) *
        __import__("math").log(max(1e-12, q[i])) +
        (0.0 if i + 1 in actual else 1.0) *
        __import__("math").log(max(1e-12, 1.0 - q[i]))
        for i in range(len(q))
    ) / len(q)
    expected_hits = sum(q[i] for i in range(len(q)) if i + 1 in actual)
    return brier, logloss, expected_hits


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
             update_every: int = 100, seed: int = 20261208) -> dict:
    draws = load_history(game)
    cfg = CONFIG[game]
    start = len(draws) - test_draws
    if start < 360:
        raise ValueError("需要至少360期训练历史和指定测试期")
    rows = []
    accepted_blocks = 0
    total_blocks = 0
    selected_priors = []
    for block_start in range(start, len(draws), update_every):
        block_end = min(len(draws), block_start + update_every)
        training = draws[max(0, block_start - max_training):block_start]
        selection = select_model(
            training, "front", cfg["front_max"], cfg["front_n"],
            validation_size=120, min_history=240,
        )
        front_prior = selection["prior_strength"] if selection["accepted"] else None
        back_selection = select_model(
            training, "back", cfg["back_max"], cfg["back_n"],
            validation_size=120, min_history=240,
        )
        back_prior = back_selection["prior_strength"] if back_selection["accepted"] else None
        accepted_blocks += int(selection["accepted"] or back_selection["accepted"])
        total_blocks += 1
        selected_priors.append({
            "start_issue": draws[block_start].issue,
            "front": front_prior,
            "back": back_prior,
        })
        for index in range(block_start, block_end):
            past = draws[max(0, index - max_training):index]
            actual = draws[index]
            if front_prior is None:
                qf = [cfg["front_n"] / cfg["front_max"]] * cfg["front_max"]
            else:
                qf = predict_probabilities(past, "front", cfg["front_max"],
                                           cfg["front_n"], front_prior)
            if back_prior is None:
                qb = [cfg["back_n"] / cfg["back_max"]] * cfg["back_max"]
            else:
                qb = predict_probabilities(past, "back", cfg["back_max"],
                                           cfg["back_n"], back_prior)
            bf, lf, hf = _losses(qf, set(actual.front))
            bb, lb, hb = _losses(qb, set(actual.back))
            uf = [cfg["front_n"] / cfg["front_max"]] * cfg["front_max"]
            ub = [cfg["back_n"] / cfg["back_max"]] * cfg["back_max"]
            ubf, ulf, uhf = _losses(uf, set(actual.front))
            ubb, ulb, uhb = _losses(ub, set(actual.back))
            rows.append({
                "issue": actual.issue,
                "model_brier": (bf + bb) / 2,
                "uniform_brier": (ubf + ubb) / 2,
                "model_logloss": (lf + lb) / 2,
                "uniform_logloss": (ulf + ulb) / 2,
                "model_expected_hits": hf + hb,
                "uniform_expected_hits": uhf + uhb,
            })
    brier_gain = [r["uniform_brier"] - r["model_brier"] for r in rows]
    logloss_gain = [r["uniform_logloss"] - r["model_logloss"] for r in rows]
    low, high = _block_ci(brier_gain, seed)
    return {
        "game": game,
        "method": "persistence-filtered empirical bias; no hot/cold or overdue features",
        "tested_draws": len(rows),
        "first_test_issue": rows[0]["issue"],
        "last_test_issue": rows[-1]["issue"],
        "update_every_draws": update_every,
        "training_cap": max_training,
        "accepted_model_blocks": accepted_blocks,
        "total_model_blocks": total_blocks,
        "mean_brier_gain_vs_uniform": statistics.mean(brier_gain),
        "paired_block_bootstrap_95pct_ci_brier_gain": [low, high],
        "mean_logloss_gain_vs_uniform": statistics.mean(logloss_gain),
        "mean_expected_hits_model": statistics.mean(r["model_expected_hits"] for r in rows),
        "mean_expected_hits_uniform": statistics.mean(r["uniform_expected_hits"] for r in rows),
        "selected_prior_strengths": selected_priors,
        "leakage_rule": "each block selects parameters using only earlier history; each draw prediction uses only draws strictly before that target; parameters are frozen within each 100-draw block",
        "interpretation": "Positive Brier/log-loss gain favors the model. If the confidence interval includes zero, no reliable advantage is established. Expected hits are a probabilistic expectation, not a prize or win rate.",
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", choices=("ssq", "dlt"), default=("ssq", "dlt"))
    parser.add_argument("--test-draws", type=int, default=1000)
    parser.add_argument("--max-training", type=int, default=800)
    parser.add_argument("--update-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path, default=Path("research/results/persistent_model"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for game in args.games:
        result = evaluate(game, args.test_draws, args.max_training,
                          args.update_every, args.seed)
        summaries.append({k: v for k, v in result.items() if k != "rows"})
        (args.output / f"{game}_persistent_model.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summaries[-1], ensure_ascii=False, indent=2))
    (args.output / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
