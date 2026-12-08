"""CSV loading, validation, local caching and best-effort upstream refresh."""
from __future__ import annotations
import csv, json, os, urllib.request
from pathlib import Path
from .engine import Draw, validate_draw

ROOT = Path(__file__).resolve().parent.parent
BUNDLED = ROOT / "data"
USER_DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LotteryIntelligence" / "data"
SOURCES = {
    "ssq": "https://raw.githubusercontent.com/cs4745/PickWise/main/data/ssq.csv",
    "dlt": "https://raw.githubusercontent.com/cs4745/PickWise/main/data/dlt.csv",
}

def _parse(path: Path, game: str) -> list[Draw]:
    result = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                front = tuple(sorted(int(x) for x in row["front"].split()))
                back = tuple(sorted(int(x) for x in row["back"].split()))
                draw = Draw(str(row["issue"]).strip(), str(row.get("date", "")).strip(), front, back)
                if validate_draw(game, draw): result.append(draw)
            except (KeyError, ValueError, TypeError):
                continue
    # CSV source is newest first; engine uses chronological order.
    unique = {d.issue: d for d in result}
    return sorted(unique.values(), key=lambda d: d.issue)

def load_history(game: str) -> list[Draw]:
    if game not in SOURCES: raise ValueError("未知彩种")
    local = USER_DATA / f"{game}.csv"
    path = local if local.exists() else BUNDLED / f"{game}.csv"
    return _parse(path, game)

def update_history(timeout: int = 12) -> dict:
    """Refresh both files from the upstream public data mirror; keep old data on failure."""
    USER_DATA.mkdir(parents=True, exist_ok=True)
    status = {}
    for game, url in SOURCES.items():
        target = USER_DATA / f"{game}.csv"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LotteryIntelligence/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as response:
                payload = response.read()
            temp = target.with_suffix(".tmp")
            temp.write_bytes(payload)
            parsed = _parse(temp, game)
            if len(parsed) < 100 or not parsed:
                raise ValueError("数据量异常，拒绝覆盖本地数据")
            temp.replace(target)
            status[game] = {"ok": True, "count": len(parsed), "latest": parsed[-1].issue}
        except Exception as exc:
            status[game] = {"ok": False, "error": str(exc)}
    (USER_DATA / "last_update.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return status
