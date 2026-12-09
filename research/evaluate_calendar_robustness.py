"""Robustness checks for calendar factors across time windows and bootstrap seeds."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from lottery.data import load_history
from research.evaluate_calendar_model import _block_ci, evaluate


def run_game(game: str, test_draws: int, max_training: int,
             update_every: int, seeds: list[int]) -> dict:
    draws = load_history(game)
    latest_start = len(draws) - test_draws
    if latest_start < 360:
        raise ValueError(f"{game}: insufficient history for requested windows")
    middle_start = max(360, (latest_start + 360) // 2)
    starts = sorted(set((360, middle_start, latest_start)))
    windows = []
    for window_no, start in enumerate(starts, 1):
        result = evaluate(
            game, test_draws=test_draws, max_training=max_training,
            update_every=update_every, seed=seeds[0], start_index=start,
        )
        rows = result["rows"]
        brier_gain = [r["uniform_brier"] - r["model_brier"] for r in rows]
        logloss_gain = [r["uniform_logloss"] - r["model_logloss"] for r in rows]
        seed_intervals = []
        for seed in seeds:
            low, high = _block_ci(brier_gain, seed)
            seed_intervals.append({
                "seed": seed, "ci95_brier_gain": [low, high],
                "ci_excludes_zero_on_positive_side": low > 0,
            })
        mean_gain = statistics.mean(brier_gain)
        windows.append({
            "window": window_no,
            "first_issue": rows[0]["issue"],
            "last_issue": rows[-1]["issue"],
            "tested_draws": len(rows),
            "mean_brier_gain_vs_uniform": mean_gain,
            "mean_logloss_gain_vs_uniform": statistics.mean(logloss_gain),
            "mean_expected_hits_model": statistics.mean(
                r["model_expected_hits"] for r in rows
            ),
            "mean_expected_hits_uniform": statistics.mean(
                r["uniform_expected_hits"] for r in rows
            ),
            "bootstrap_by_seed": seed_intervals,
            "positive_brier_gain": mean_gain > 0,
            "all_seed_intervals_positive": all(
                x["ci_excludes_zero_on_positive_side"] for x in seed_intervals
            ),
        })
    stable = all(
        w["positive_brier_gain"] and w["all_seed_intervals_positive"]
        for w in windows
    )
    return {
        "game": game,
        "method": "three chronological 1000-draw windows; five paired moving-block bootstrap seeds",
        "tested_windows": len(windows),
        "bootstrap_seeds": seeds,
        "windows": windows,
        "stable_superiority_over_uniform": stable,
        "decision": (
            "stable_superiority" if stable
            else "not_stably_better_than_uniform"
        ),
        "seed_interpretation": (
            "The model is deterministic. Seeds change only the paired block-bootstrap "
            "resampling used to assess uncertainty; they are not independent model fits."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", nargs="+", choices=("ssq", "dlt"),
                        default=("ssq", "dlt"))
    parser.add_argument("--test-draws", type=int, default=1000)
    parser.add_argument("--max-training", type=int, default=800)
    parser.add_argument("--update-every", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=(20261208, 20261209, 20261210, 20261211, 20261212))
    parser.add_argument("--output", type=Path,
                        default=Path("research/results/calendar_robustness"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for game in args.games:
        result = run_game(game, args.test_draws, args.max_training,
                          args.update_every, args.seeds)
        summaries.append(result)
        (args.output / f"{game}_robustness.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(result, ensure_ascii=True, indent=2))
    (args.output / "summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
