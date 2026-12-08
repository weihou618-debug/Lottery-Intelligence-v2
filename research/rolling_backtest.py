"""Reproducible, strictly chronological paired rolling backtest.

For each target draw, parameter tuning and ticket generation receive only earlier
draws. Outputs one row per evaluated draw plus a machine-readable summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

from lottery.engine import CONFIG, Draw, generate_ticket, tune_strategy
from lottery.data import load_history


def _hits(ticket: dict, actual: Draw) -> tuple[int, int]:
    return (len(set(ticket["front"]) & set(actual.front)),
            len(set(ticket["back"]) & set(actual.back)))


def _ticket_text(values) -> str:
    return " ".join(f"{n:02d}" for n in values)


def _score(front_hits: int, back_hits: int, game: str) -> float:
    cfg = CONFIG[game]
    return front_hits / cfg["front_n"] + back_hits / cfg["back_n"]


def _bootstrap_ci(values: list[float], seed: int, samples: int = 5000, block_length: int = 5) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    block_length = max(1, min(block_length, n))
    means = []
    for _ in range(samples):
        sample = []
        while len(sample) < n:
            start = rng.randrange(n)
            sample.extend(values[(start + j) % n] for j in range(block_length))
        means.append(sum(sample[:n]) / n)
    means.sort()
    return means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]


def run_backtest(game: str, draws: list[Draw], test_draws: int = 300,
                 max_training: int = 800, validation_size: int = 80,
                 seed: int = 20261208) -> dict:
    if game not in CONFIG:
        raise ValueError(f"未知彩种: {game}")
    if test_draws < 1 or max_training < 160 or validation_size < 1:
        raise ValueError("test_draws、max_training 或 validation_size 参数无效")
    if len(draws) <= test_draws or len(draws) - test_draws < 160:
        raise ValueError("历史数据不足：测试段之前至少需要160期训练数据")
    start = len(draws) - test_draws
    rows = []
    for idx in range(start, len(draws)):
        # Critical leakage barrier: target draw is never passed to tuning/generation.
        past_all = draws[:idx]
        past = past_all[-max_training:]
        actual = draws[idx]
        tuning = tune_strategy(
            game, past, min_history=160,
            validation_size=min(validation_size, len(past) - 1),
            seed=seed + idx * 17,
        )
        params = tuning["selected"]
        model = generate_ticket(
            game, past, seed=seed + idx * 31,
            alpha=params["alpha"], window=params["window"],
        )
        # Independent uniform random baseline, paired on the exact same target draw.
        cfg = CONFIG[game]
        rrng = random.Random(seed + 1_000_003 + idx * 37)
        random_ticket = {
            "front": tuple(sorted(rrng.sample(range(1, cfg["front_max"] + 1), cfg["front_n"]))),
            "back": tuple(sorted(rrng.sample(range(1, cfg["back_max"] + 1), cfg["back_n"]))),
        }
        mf, mb = _hits(model, actual)
        rf, rb = _hits(random_ticket, actual)
        rows.append({
            "game": game,
            "target_issue": actual.issue,
            "target_date": actual.date,
            "training_start_issue": past[0].issue,
            "training_end_issue": past[-1].issue,
            "training_draws": len(past),
            "validation_draws": tuning["validation_draws"],
            "candidates_tested": tuning["candidates_tested"],
            "selected_window": params["window"],
            "selected_alpha": params["alpha"],
            "model_front": _ticket_text(model["front"]),
            "model_back": _ticket_text(model["back"]),
            "random_front": _ticket_text(random_ticket["front"]),
            "random_back": _ticket_text(random_ticket["back"]),
            "actual_front": _ticket_text(actual.front),
            "actual_back": _ticket_text(actual.back),
            "model_front_hits": mf,
            "model_back_hits": mb,
            "random_front_hits": rf,
            "random_back_hits": rb,
            "model_normalized_score": _score(mf, mb, game),
            "random_normalized_score": _score(rf, rb, game),
            "paired_score_difference": _score(mf, mb, game) - _score(rf, rb, game),
        })

    n = len(rows)
    diffs = [r["paired_score_difference"] for r in rows]
    ci_low, ci_high = _bootstrap_ci(diffs, seed + 77)
    summary = {
        "game": game,
        "method": "strict expanding/rolling-origin paired evaluation",
        "seed": seed,
        "tested_draws": n,
        "first_test_issue": rows[0]["target_issue"],
        "last_test_issue": rows[-1]["target_issue"],
        "model_front_hits_per_draw": statistics.mean(r["model_front_hits"] for r in rows),
        "random_front_hits_per_draw": statistics.mean(r["random_front_hits"] for r in rows),
        "model_back_hits_per_draw": statistics.mean(r["model_back_hits"] for r in rows),
        "random_back_hits_per_draw": statistics.mean(r["random_back_hits"] for r in rows),
        "model_normalized_score": statistics.mean(r["model_normalized_score"] for r in rows),
        "random_normalized_score": statistics.mean(r["random_normalized_score"] for r in rows),
        "paired_mean_score_difference": statistics.mean(diffs),
        "paired_difference_bootstrap_95pct_ci": [ci_low, ci_high],
        "confidence_interval_method": "paired circular moving-block bootstrap, block_length=5, 5000 resamples",
        "positive_draw_differences": sum(x > 0 for x in diffs),
        "negative_draw_differences": sum(x < 0 for x in diffs),
        "tie_draw_differences": sum(x == 0 for x in diffs),
        "warning": "历史回测不证明未来优势；即使均值为正，也可能是随机波动或参数选择偏差。",
        "leakage_rule": "每期只使用 target draw 之前的历史；调参验证段也完全位于目标期之前。",
    }
    return {"summary": summary, "rows": rows}


def write_outputs(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    game = result["summary"]["game"]
    csv_path = output_dir / f"{game}_rolling_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])
    (output_dir / f"{game}_rolling_summary.json").write_text(
        json.dumps(result["summary"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    s = result["summary"]
    report = [
        f"# {game.upper()} 严格滚动回测",
        "",
        f"- 测试期数：{s['tested_draws']}",
        f"- 测试区间：{s['first_test_issue']} 至 {s['last_test_issue']}",
        f"- 模型前区平均命中：{s['model_front_hits_per_draw']:.4f}",
        f"- 随机前区平均命中：{s['random_front_hits_per_draw']:.4f}",
        f"- 模型后区平均命中：{s['model_back_hits_per_draw']:.4f}",
        f"- 随机后区平均命中：{s['random_back_hits_per_draw']:.4f}",
        f"- 模型归一化得分：{s['model_normalized_score']:.6f}",
        f"- 随机归一化得分：{s['random_normalized_score']:.6f}",
        f"- 配对平均差：{s['paired_mean_score_difference']:.6f}",
        f"- 配对差异 Bootstrap 95% CI：[{s['paired_difference_bootstrap_95pct_ci'][0]:.6f}, {s['paired_difference_bootstrap_95pct_ci'][1]:.6f}]",
        "",
        f"> 注意：{s['warning']}",
        "",
        "逐期开奖号码与命中明细见同目录 CSV；每行记录训练数据截止期、调参结果、模型票、随机票和实际开奖。",
    ]
    (output_dir / f"{game}_rolling_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="严格滚动回测：模型策略 vs 随机选号")
    parser.add_argument("--games", nargs="+", choices=("ssq", "dlt"), default=("ssq", "dlt"))
    parser.add_argument("--test-draws", type=int, default=300)
    parser.add_argument("--max-training", type=int, default=800)
    parser.add_argument("--validation-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path, default=Path("research/results"))
    args = parser.parse_args()
    summaries = []
    for game in args.games:
        result = run_backtest(game, load_history(game), args.test_draws,
                              args.max_training, args.validation_size, args.seed)
        write_outputs(result, args.output)
        summaries.append(result["summary"])
        print(json.dumps(result["summary"], ensure_ascii=True, indent=2))
    (args.output / "combined_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
