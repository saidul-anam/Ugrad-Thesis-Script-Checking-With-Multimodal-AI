#!/usr/bin/env python3
"""
List the questions students answered twice, for the thesis team to check.

A student sometimes answers a question twice, for example a first copy crossed out with one long stroke and a
rewrite. Transcription often misses such a stroke, so Stage 4 grades each copy on its own. When the copies get
different marks the question gets status `team_check`: the report shows both marks and the total as a range.

This script collects those questions from every stage4_evaluation.json under --eval-dir into one CSV, one row per
question. The team opens the listed pages, writes the number of the copy that counts in `chosen_copy` (and a
note if useful), and passes the file to `scripts/benchmark_evaluation.py --team-check <csv>`. Running the script
again keeps the decisions already written in --out.

Usage:
  python scripts/team_check.py --eval-dir outputs/evaluated/english --out outputs/team_check/english.csv
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.ground_truth import canonicalize_question_key

FIELDS = ["script_id", "q_no", "max_marks", "copies", "copy_starts", "chosen_copy", "note"]


def first_line(text: str, width: int = 70) -> str:
    line = next((l.strip() for l in (text or "").splitlines() if l.strip()), "")
    return line[:width]


def collect(eval_dir: Path) -> list:
    rows = []
    for s4_path in sorted(eval_dir.rglob("stage4_evaluation.json")):
        data = json.load(open(s4_path, "r", encoding="utf-8"))
        for qe in data.get("question_evaluations", []):
            if qe.get("scoring_status") != "team_check":
                continue
            marks, pages, texts = qe.get("attempt_marks") or [], qe.get("attempt_pages") or [], qe.get("attempt_writing") or []
            rows.append({
                "script_id": s4_path.parent.name,
                "q_no": str(qe.get("q_no", "")),
                "max_marks": f"{float(qe.get('max_marks', 0.0)):g}",
                "copies": " | ".join(f"{i}: pages {','.join(map(str, pg))}, {m:g} marks"
                                     for i, (m, pg) in enumerate(zip(marks, pages), 1)),
                "copy_starts": " | ".join(f"{i}: {first_line(t)}" for i, t in enumerate(texts, 1)),
                "chosen_copy": "",
                "note": "",
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="List questions answered twice for the team check")
    ap.add_argument("--eval-dir", default="outputs/evaluated/english")
    ap.add_argument("--out", default="outputs/team_check/english.csv")
    args = ap.parse_args()

    rows = collect(Path(args.eval_dir))
    decided = {}
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            decided = {(r["script_id"], canonicalize_question_key(r["q_no"])): r for r in csv.DictReader(f)}
    for r in rows:
        old = decided.get((r["script_id"], canonicalize_question_key(r["q_no"])))
        if old:
            r["chosen_copy"], r["note"] = old.get("chosen_copy", ""), old.get("note", "")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    open_rows = sum(1 for r in rows if not r["chosen_copy"].strip())
    print(f"{len(rows)} question(s) answered twice with different marks; {open_rows} still to check. Written: {args.out}")


if __name__ == "__main__":
    main()
