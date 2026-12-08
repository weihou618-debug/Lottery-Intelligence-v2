"""Audit raw lottery history CSVs without silently discarding bad rows."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = {
    "ssq": {"front_n": 6, "front_max": 33, "back_n": 1, "back_max": 16},
    "dlt": {"front_n": 5, "front_max": 35, "back_n": 2, "back_max": 12},
}


def audit_game(game: str, metadata: dict) -> dict:
    cfg = RULES[game]
    path = ROOT / "data" / f"{game}.csv"
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"issue", "date", "front", "back"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing columns {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)

    errors, warnings = [], []
    issues = [str(r["issue"]).strip() for r in rows]
    dates, signatures = [], []
    seen_issues, seen_dates = Counter(issues), Counter()
    year_sequences = defaultdict(list)
    previous_issue = previous_date = None

    for line_no, row in enumerate(rows, start=2):
        issue = str(row["issue"]).strip()
        raw_date = str(row["date"]).strip()
        try:
            date.fromisoformat(raw_date)
        except ValueError:
            errors.append({"line": line_no, "issue": issue, "error": "invalid_date", "value": raw_date})
        if previous_issue is not None and issue <= previous_issue:
            errors.append({"line": line_no, "issue": issue, "error": "issue_not_strictly_increasing"})
        if previous_date is not None and raw_date <= previous_date:
            errors.append({"line": line_no, "issue": issue, "error": "date_not_strictly_increasing"})
        previous_issue, previous_date = issue, raw_date
        dates.append(raw_date)
        seen_dates[raw_date] += 1

        expected_len = 7 if game == "ssq" else 5
        if len(issue) != expected_len or not issue.isdigit():
            errors.append({"line": line_no, "issue": issue, "error": "invalid_issue_format"})
        else:
            year = issue[:4] if game == "ssq" else "20" + issue[:2]
            sequence = int(issue[-3:])
            year_sequences[year].append(sequence)

        try:
            front = [int(x) for x in str(row["front"]).split()]
            back = [int(x) for x in str(row["back"]).split()]
        except ValueError:
            errors.append({"line": line_no, "issue": issue, "error": "non_integer_number"})
            continue
        if len(front) != cfg["front_n"] or len(back) != cfg["back_n"]:
            errors.append({"line": line_no, "issue": issue, "error": "wrong_number_count"})
        if len(set(front)) != len(front) or len(set(back)) != len(back):
            errors.append({"line": line_no, "issue": issue, "error": "duplicate_number_within_zone"})
        if front != sorted(front) or back != sorted(back):
            errors.append({"line": line_no, "issue": issue, "error": "numbers_not_sorted"})
        if any(n < 1 or n > cfg["front_max"] for n in front):
            errors.append({"line": line_no, "issue": issue, "error": "front_out_of_range"})
        if any(n < 1 or n > cfg["back_max"] for n in back):
            errors.append({"line": line_no, "issue": issue, "error": "back_out_of_range"})
        signatures.append((tuple(front), tuple(back)))

    duplicate_issues = sorted(k for k, n in seen_issues.items() if n > 1)
    duplicate_dates = sorted(k for k, n in seen_dates.items() if n > 1)
    if duplicate_issues:
        errors.append({"error": "duplicate_issue_ids", "values": duplicate_issues})
    if duplicate_dates:
        errors.append({"error": "duplicate_draw_dates", "values": duplicate_dates})

    gaps = {}
    for year, seqs in sorted(year_sequences.items()):
        present = set(seqs)
        missing = [n for n in range(min(seqs), max(seqs) + 1) if n not in present]
        if missing:
            gaps[year] = missing
            errors.append({"error": "missing_issue_numbers", "year": year, "values": missing})

    duplicate_combinations = Counter(signatures)
    repeated_draws = [
        {"front": list(k[0]), "back": list(k[1]), "count": n}
        for k, n in duplicate_combinations.items() if n > 1
    ]
    if repeated_draws:
        warnings.append({
            "warning": "same_number_combination_in_different_issues_is_possible_by_chance",
            "count": len(repeated_draws),
            "examples": repeated_draws[:10],
        })

    game_meta = metadata.get("games", {}).get(game, {})
    if game_meta.get("count") != len(rows):
        errors.append({"error": "metadata_count_mismatch", "metadata": game_meta.get("count"), "actual": len(rows)})
    latest = rows[-1] if rows else {}
    if game_meta.get("latest", {}).get("issue") != latest.get("issue"):
        errors.append({"error": "metadata_latest_issue_mismatch", "metadata": game_meta.get("latest", {}).get("issue"), "actual": latest.get("issue")})
    source_rows = game_meta.get("source_rows", {})
    source_total = sum(v for v in source_rows.values() if isinstance(v, int))
    if source_rows and source_total not in (len(rows), len(rows) * 2):
        warnings.append({
            "warning": "source_rows_metadata_does_not_reconcile_to_csv_count",
            "csv_count": len(rows), "source_rows_sum": source_total,
            "note": "Needs source-level explanation; not proof of bad draw rows.",
        })

    return {
        "game": game, "file": str(path.relative_to(ROOT)), "rows": len(rows),
        "first_issue": issues[0] if issues else None, "last_issue": latest.get("issue"),
        "first_date": dates[0] if dates else None, "last_date": dates[-1] if dates else None,
        "duplicate_issue_count": len(duplicate_issues), "duplicate_date_count": len(duplicate_dates),
        "missing_issue_numbers_by_year": gaps, "error_count": len(errors),
        "errors": errors, "warning_count": len(warnings), "warnings": warnings,
        "repeated_number_combinations_count": len(repeated_draws),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "research" / "history_audit.json")
    args = parser.parse_args()
    metadata_path = ROOT / "data" / "source_validation.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    results = [audit_game(game, metadata) for game in RULES]
    report = {"audit_date": date.today().isoformat(), "games": results,
              "passed": all(x["error_count"] == 0 for x in results)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
