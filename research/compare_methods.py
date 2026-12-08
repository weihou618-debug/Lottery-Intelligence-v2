"""Compare a small, fixed set of single-ticket generation methods.

No parameter fitting: every method is fixed before the 300-draw test.
For each target draw, only earlier draws are available. Uniform sampling is
the baseline; hot/cold methods only tilt the sampling weights from the last
100 draws. Results are paired by target draw.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

from lottery.engine import CONFIG, Draw, generate_ticket
from lottery.data import load_history


METHODS = {
    "uniform": {"alpha": 0.0, "label": "均匀随机（基准）"},
    "recent_hot": {"alpha": 0.25, "label": "近100期偏热"},
    "recent_cold": {"alpha": -0.25, "label": "近100期偏冷"},
}
WINDOW = 100


def _hits(ticket: dict, actual: Draw) -> tuple[int, int]:
    return (len(set(ticket["front"]) & set(actual.front)),
            len(set(ticket["back"]) & set(actual.back)))


def _score(game: str, front_hits: int, back_hits: int) -> float:
    cfg = CONFIG[game]
    return front_hits / cfg["front_n"] + back_hits / cfg["back_n"]


def _block_ci(values: list[float], seed: int, samples: int = 5000,
              block_length: int = 5) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    block_length = min(max(1, block_length), n)
    means = []
    for _ in range(samples):
        sample = []
        while len(sample) < n:
            start = rng.randrange(n)
            sample.extend(values[(start + j) % n] for j in range(block_length))
        means.append(statistics.mean(sample[:n]))
    means.sort()
    return means[int(0.025 * (samples - 1))], means[int(0.975 * (samples - 1))]


def compare_methods(game: str, draws: list[Draw], test_draws: int = 300,
                    max_training: int = 800, seed: int = 20261208) -> dict:
    if game not in CONFIG:
        raise ValueError(f"未知彩种: {game}")
    if test_draws < 1 or max_training < WINDOW:
        raise ValueError("test_draws 必须大于0，max_training 至少为100")
    if len(draws) <= test_draws or len(draws) - test_draws < WINDOW:
        raise ValueError("历史数据不足：测试期之前至少需要100期历史")
    start = len(draws) - test_draws
    rows = []
    for idx in range(start, len(draws)):
        actual = draws[idx]
        # Leakage barrier: no target or future draw enters this history slice.
        past = draws[max(0, idx - max_training):idx]
        draw_seed = seed + idx * 101
        for method, spec in METHODS.items():
            ticket = generate_ticket(
                game, past, seed=draw_seed, alpha=spec["alpha"], window=WINDOW
            )
            front_hits, back_hits = _hits(ticket, actual)
            rows.append({
                "game": game,
                "target_issue": actual.issue,
                "target_date": actual.date,
                "training_end_issue": past[-1].issue,
                "training_draws": len(past),
                "method": method,
                "method_label": spec["label"],
                "alpha": spec["alpha"],
                "window": WINDOW,
                "front_ticket": " ".join(f"{n:02d}" for n in ticket["front"]),
                "back_ticket": " ".join(f"{n:02d}" for n in ticket["back"]),
                "actual_front_hits": front_hits,
                "actual_back_hits": back_hits,
                "normalized_score": _score(game, front_hits, back_hits),
            })

    by_method = {}
    uniform_by_issue = {
        r["target_issue"]: r for r in rows if r["method"] == "uniform"
    }
    for method, spec in METHODS.items():
        method_rows = [r for r in rows if r["method"] == method]
        differences = [
            r["normalized_score"] - uniform_by_issue[r["target_issue"]]["normalized_score"]
            for r in method_rows
        ]
        low, high = _block_ci(differences, seed + 999 + len(method))
        by_method[method] = {
            "label": spec["label"],
            "alpha": spec["alpha"],
            "window": WINDOW,
            "tested_draws": len(method_rows),
            "front_hits_per_draw": statistics.mean(r["actual_front_hits"] for r in method_rows),
            "back_hits_per_draw": statistics.mean(r["actual_back_hits"] for r in method_rows),
            "normalized_score": statistics.mean(r["normalized_score"] for r in method_rows),
            "mean_difference_vs_uniform": statistics.mean(differences),
            "paired_block_bootstrap_95pct_ci_vs_uniform": [low, high],
            "positive_draws_vs_uniform": sum(x > 0 for x in differences),
            "negative_draws_vs_uniform": sum(x < 0 for x in differences),
            "tie_draws_vs_uniform": sum(x == 0 for x in differences),
        }
    summary = {
        "game": game,
        "method": "fixed-method strict rolling-origin comparison; no parameter tuning",
        "seed": seed,
        "tested_draws": test_draws,
        "first_test_issue": draws[start].issue,
        "last_test_issue": draws[-1].issue,
        "methods": by_method,
        "confidence_interval": "paired circular moving-block bootstrap; block length 5; 5000 resamples",
        "leakage_rule": "each target ticket uses only draws strictly before that target; method parameters fixed before test",
        "warning": "The hot/cold weighting only changes number-selection frequencies. It cannot change the theoretical odds of any valid single combination in a fair draw. A CI containing zero is not evidence of an advantage.",
    }
    return {"summary": summary, "rows": rows}


def write_outputs(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    game = result["summary"]["game"]
    csv_path = output_dir / f"{game}_method_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(result["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(result["rows"])
    summary_path = output_dir / f"{game}_method_comparison.json"
    summary_path.write_text(json.dumps(result["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        f"# {game.upper()} 单注选号方法对比",
        "",
        f"- 测试期数：{result['summary']['tested_draws']}",
        f"- 测试区间：{result['summary']['first_test_issue']} 至 {result['summary']['last_test_issue']}",
        "",
        "| 方法 | 前区平均命中 | 后区平均命中 | 归一化得分 | 相对均匀基准差异 | 95%区间 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, item in result["summary"]["methods"].items():
        lo, hi = item["paired_block_bootstrap_95pct_ci_vs_uniform"]
        lines.append(
            f"| {item['label']} | {item['front_hits_per_draw']:.4f} | "
            f"{item['back_hits_per_draw']:.4f} | {item['normalized_score']:.6f} | "
            f"{item['mean_difference_vs_uniform']:+.6f} | [{lo:+.6f}, {hi:+.6f}] |"
        )
    lines += ["", f"> {result['summary']['warning']}", "",
              "逐期号码和命中明细见同目录 CSV。"]
    (output_dir / f"{game}_method_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="固定单注选号方法对比，不进行参数调优")
    parser.add_argument("--games", nargs="+", choices=("ssq", "dlt"), default=("ssq", "dlt"))
    parser.add_argument("--test-draws", type=int, default=300)
    parser.add_argument("--max-training", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--output", type=Path, default=Path("research/results"))
    args = parser.parse_args()
    summaries = []
    for game in args.games:
        result = compare_methods(game, load_history(game), args.test_draws,
                                 args.max_training, args.seed)
        write_outputs(result, args.output)
        summaries.append(result["summary"])
        print(json.dumps(result["summary"], ensure_ascii=True, indent=2))
    (args.output / "method_comparison_summary.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
