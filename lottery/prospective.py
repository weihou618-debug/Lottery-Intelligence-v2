"""Pre-registered paired forward test: frozen tuned heuristic vs random baseline."""
from __future__ import annotations
import json, os, tempfile
from pathlib import Path
from .engine import CONFIG, Draw, generate_ticket, tune_strategy

VERSION = "paired-forward-v2"

def _default_path() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    return root / "LotteryIntelligence" / "research" / "prospective.json"

def _read(path: Path) -> dict:
    if not path.exists():
        return {"version": 2, "games": {"ssq": [], "dlt": []}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 2 or not isinstance(data.get("games"), dict):
        raise ValueError("前瞻记录版本不匹配；为保护旧记录，已停止写入")
    data["games"].setdefault("ssq", [])
    data["games"].setdefault("dlt", [])
    return data

def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="prospective-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def _hits(ticket: dict, draw: Draw) -> dict:
    return {"front": len(set(ticket["front"]) & set(draw.front)),
            "back": len(set(ticket["back"]) & set(draw.back))}

def _seed(text: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(text))

def _make_record(game: str, history: list[Draw]) -> dict:
    if len(history) < 160:
        raise ValueError("前瞻测试至少需要160期历史数据")
    anchor = history[-1]
    # Tune once using only data available at registration; freeze the selected parameters.
    tuned = tune_strategy(game, history[-500:], min_history=160, validation_size=40,
                          seed=_seed(game + anchor.issue + VERSION))
    selected = tuned["selected"]
    model = generate_ticket(game, history, seed=_seed(game + anchor.issue + "model"),
                            alpha=selected["alpha"], window=selected["window"])
    baseline = generate_ticket(game, history, seed=_seed(game + anchor.issue + "random"),
                                alpha=0.0, window=100)
    model_ticket = {"front": list(model["front"]), "back": list(model["back"])}
    random_ticket = {"front": list(baseline["front"]), "back": list(baseline["back"])}
    return {
        "anchor_issue": anchor.issue, "anchor_date": anchor.date,
        "target": "下一期尚未开奖", "version": VERSION,
        "locked_parameters": dict(selected),
        "training_validation_draws": tuned["validation_draws"],
        "training_candidates_tested": tuned["candidates_tested"],
        "model_ticket": model_ticket, "random_ticket": random_ticket,
        # Backward-compatible display field; explicitly the model ticket.
        "ticket": model_ticket, "status": "pending"
    }

def advance_tracking(game: str, history: list[Draw], path: str | Path | None = None) -> dict:
    """Score pending paired tickets against the first subsequent draw, then preregister."""
    if game not in CONFIG:
        raise ValueError("未知彩种")
    if not history:
        raise ValueError("没有历史开奖数据")
    target_path = Path(path) if path else _default_path()
    data = _read(target_path)
    records = data["games"][game]
    latest = history[-1]
    if records and records[-1]["status"] == "pending":
        pending = records[-1]
        index = next((i for i, d in enumerate(history) if d.issue == pending["anchor_issue"]), None)
        if index is not None and index + 1 < len(history):
            actual = history[index + 1]
            pending["target"] = actual.issue
            pending["actual"] = {"front": list(actual.front), "back": list(actual.back)}
            pending["model_hits"] = _hits(pending["model_ticket"], actual)
            pending["random_hits"] = _hits(pending["random_ticket"], actual)
            pending["status"] = "scored"
            pending["extra_draws_skipped"] = max(0, len(history) - index - 2)
        elif index is None and latest.issue > pending["anchor_issue"]:
            pending["status"] = "unscored_missing_anchor"
            pending["note"] = "本地历史已不含预测锚点，未擅自补算"
    if not records or records[-1]["status"] != "pending":
        records.append(_make_record(game, history))
    _write(target_path, data)
    scored = [r for r in records if r["status"] == "scored"]
    cfg = CONFIG[game]
    n = len(scored)
    def avg(key: str, field: str):
        return sum(r[key][field] for r in scored) / n if n else None
    return {
        "pending": records[-1] if records[-1]["status"] == "pending" else None,
        "scored": n,
        "model_front_avg": avg("model_hits", "front"),
        "model_back_avg": avg("model_hits", "back"),
        "random_front_avg": avg("random_hits", "front"),
        "random_back_avg": avg("random_hits", "back"),
        "random_front_expected": cfg["front_n"] ** 2 / cfg["front_max"],
        "random_back_expected": cfg["back_n"] ** 2 / cfg["back_max"],
        "records": records
    }
