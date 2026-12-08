"""Validated historical CSV loading and refresh from the daily-updated public mirror."""
from __future__ import annotations
import csv, json, os, urllib.request
from pathlib import Path
from .engine import Draw, validate_draw

ROOT = Path(__file__).resolve().parent.parent
BUNDLED = ROOT / "data"
USER_DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "LotteryIntelligence" / "data"
SOURCES = {
    "ssq": "https://raw.githubusercontent.com/ahbencat/futurefortune/master/datas/ssq_all_data.json",
    "dlt": "https://raw.githubusercontent.com/ahbencat/futurefortune/master/datas/dlt_all_data.json",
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
            except (KeyError, ValueError, TypeError): continue
    unique = {d.issue: d for d in result}
    return sorted(unique.values(), key=lambda d: d.issue)

def load_history(game: str) -> list[Draw]:
    if game not in SOURCES: raise ValueError("未知彩种")
    local = USER_DATA / f"{game}.csv"
    path = local if local.exists() else BUNDLED / f"{game}.csv"
    return _parse(path, game)

def _json_to_csv(payload: bytes, game: str) -> str:
    rows = json.loads(payload.decode("utf-8-sig"))
    if not isinstance(rows, list): raise ValueError("数据格式不是列表")
    import io
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["issue", "date", "front", "back", "source"])
    for row in rows:
        issue = str(row.get("issue_no", "")).strip()
        front = row.get("front", []); back = row.get("back", [])
        draw = Draw(issue, str(row.get("date", "")),
                    tuple(sorted(int(x) for x in front)), tuple(sorted(int(x) for x in back)))
        if not validate_draw(game, draw): continue
        writer.writerow([issue, draw.date, " ".join(f"{n:02d}" for n in draw.front),
                         " ".join(f"{n:02d}" for n in draw.back), "ahbencat/futurefortune"])
    return output.getvalue()

def update_history(timeout: int = 20) -> dict:
    USER_DATA.mkdir(parents=True, exist_ok=True); status = {}
    for game, url in SOURCES.items():
        target = USER_DATA / f"{game}.csv"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LotteryIntelligence/0.2"})
            with urllib.request.urlopen(req, timeout=timeout) as response: payload = response.read()
            temp = target.with_suffix(".tmp")
            temp.write_text(_json_to_csv(payload, game), encoding="utf-8", newline="")
            parsed = _parse(temp, game)
            bundled = _parse(BUNDLED / f"{game}.csv", game)
            if len(parsed) < 100 or len(parsed) < len(bundled):
                raise ValueError("数据量少于现有版本，拒绝覆盖")
            if bundled and parsed[-1].issue < bundled[-1].issue:
                raise ValueError("最新期号早于内置数据，拒绝覆盖")
            temp.replace(target)
            status[game] = {"ok": True, "count": len(parsed), "latest": parsed[-1].issue,
                            "date": parsed[-1].date}
        except Exception as exc:
            status[game] = {"ok": False, "error": str(exc)}
    (USER_DATA / "last_update.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    return status
