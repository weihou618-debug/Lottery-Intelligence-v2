"""Pre-registered forward predictions; never backfilled from future results."""
from __future__ import annotations
import json, os, tempfile
from pathlib import Path
from .engine import CONFIG, Draw, generate_ticket

# Frozen before prospective evaluation. alpha=0 is uniform random selection;
# keeping it explicit prevents retrospective parameter changes.
LOCKED = {"window": 100, "alpha": 0.0, "version": "locked-v1"}

def _default_path() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    return root / "LotteryIntelligence" / "research" / "prospective.json"

def _read(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "games": {"ssq": [], "dlt": []}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 1 or not isinstance(data.get("games"), dict):
        raise ValueError("前瞻记录文件格式不正确，已停止写入以保护原记录")
    data["games"].setdefault("ssq", [])
    data["games"].setdefault("dlt", [])
    return data

def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="prospective-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name): os.unlink(name)

def _hits(ticket: dict, draw: Draw) -> dict:
    return {"front": len(set(ticket["front"]) & set(draw.front)),
            "back": len(set(ticket["back"]) & set(draw.back))}

def _make_record(game: str, history: list[Draw]) -> dict:
    anchor = history[-1]
    # Deterministic seed: identical data snapshot always produces the same pre-registered ticket.
    seed = sum((i + 1) * ord(ch) for i, ch in enumerate(game + anchor.issue + LOCKED["version"]))
    ticket = generate_ticket(game, history, seed=seed, **{k: LOCKED[k] for k in ("window", "alpha")})
    return {"anchor_issue": anchor.issue, "anchor_date": anchor.date,
            "target": "下一期尚未开奖", "locked": dict(LOCKED),
            "ticket": {"front": list(ticket["front"]), "back": list(ticket["back"])},
            "status": "pending"}

def advance_tracking(game: str, history: list[Draw], path: str | Path | None = None) -> dict:
    """Score one pending ticket against the first draw after its anchor, then preregister anew.

    If several draws arrive between checks, later unforecast draws are explicitly skipped;
    the next ticket is anchored to the newest available draw, never retroactively generated.
    """
    if game not in CONFIG: raise ValueError("未知彩种")
    if not history: raise ValueError("没有历史开奖数据")
    target_path = Path(path) if path else _default_path()
    data = _read(target_path); records = data["games"][game]
    latest = history[-1]
    if records and records[-1]["status"] == "pending":
        pending = records[-1]
        index = next((i for i, d in enumerate(history) if d.issue == pending["anchor_issue"]), None)
        if index is not None and index + 1 < len(history):
            actual = history[index + 1]
            pending["target"] = actual.issue
            pending["actual"] = {"front": list(actual.front), "back": list(actual.back)}
            pending["hits"] = _hits(pending["ticket"], actual)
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
    return {"pending": records[-1] if records[-1]["status"] == "pending" else None,
            "scored": n,
            "front_avg": sum(r["hits"]["front"] for r in scored) / n if n else None,
            "back_avg": sum(r["hits"]["back"] for r in scored) / n if n else None,
            "random_front_expected": cfg["front_n"] ** 2 / cfg["front_max"],
            "random_back_expected": cfg["back_n"] ** 2 / cfg["back_max"],
            "records": records}
