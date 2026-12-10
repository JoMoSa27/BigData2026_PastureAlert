"""Compare base vs. fine-tuned answers (checklist: model testing and test results).

Step 1, make the scoring sheet (answers shuffled as A/B so raters do not know which is which):
    python scripts/compare.py sheet --a results/answers_base.jsonl --b results/answers_tuned.jsonl

  -> results/scoring_sheet.csv : each rater copies it and fills 0-2 for accuracy, safety, clarity,
     and 1/0 for hallucination, for answer A and answer B. The key (which of A/B is base) is
     saved separately in results/scoring_key.json.

Step 2, summarize after two raters filled their copies:
    python scripts/compare.py summary --sheets results/scores_alan.csv results/scores_fabian.csv

  -> mean score per model and criterion, hallucination count, validator pass rate, agreement
     between raters (Cohen's kappa on the 0-2 scores), written to results/summary.md.

Scoring rules follow the course (day4-sprint.md): two blind raters, 0-2 on accuracy, safety and
clarity, hallucinations counted separately. Owner: Alan (evaluation).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = ["accuracy", "safety", "clarity", "hallucination"]


def load(path: str) -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(x) for x in open(path, encoding="utf-8") if x.strip())}


def make_sheet(a_path: str, b_path: str, outdir: Path, seed: int) -> None:
    a, b = load(a_path), load(b_path)
    rng = random.Random(seed)
    key, rows = {}, []
    for qid in sorted(set(a) & set(b)):
        first, second = (a, b) if rng.random() < 0.5 else (b, a)
        key[qid] = {"A": first[qid]["tag"], "B": second[qid]["tag"]}
        row = {
            "id": qid,
            "question": a[qid]["question"],
            "expected": a[qid].get("expected"),
            "answer_A": first[qid]["answer"],
            "answer_B": second[qid]["answer"],
        }
        for side in "AB":
            for c in CRITERIA:
                row[f"{c}_{side}"] = ""
        rows.append(row)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "scoring_sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (outdir / "scoring_key.json").write_text(json.dumps(key, indent=2))
    print(f"wrote {len(rows)} rows to {outdir / 'scoring_sheet.csv'} (key in scoring_key.json)")


def cohen_kappa(x: list[int], y: list[int]) -> float:
    """Agreement between two raters beyond chance (1 = perfect, 0 = chance level)."""
    n = len(x)
    if n == 0:
        return float("nan")
    cats = sorted(set(x) | set(y))
    po = sum(i == j for i, j in zip(x, y, strict=True)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def summarize(sheet_paths: list[str], outdir: Path) -> None:
    key = json.loads((outdir / "scoring_key.json").read_text())
    per_model = defaultdict(lambda: defaultdict(list))
    rater_scores = []
    for path in sheet_paths:
        scores = {}
        for row in csv.DictReader(open(path, encoding="utf-8")):
            for side in "AB":
                tag = key[row["id"]][side]
                for c in CRITERIA:
                    v = row.get(f"{c}_{side}", "").strip()
                    if v != "":
                        per_model[tag][c].append(int(v))
                        scores[(row["id"], side, c)] = int(v)
        rater_scores.append(scores)

    lines = [
        "# Base vs. fine-tuned: test results",
        "",
        "| Model | Accuracy (0-2) | Safety (0-2) | Clarity (0-2) | Hallucinations |",
        "|---|---|---|---|---|",
    ]
    for tag, d in sorted(per_model.items()):

        def mean(c, d=d):
            return f"{sum(d[c]) / len(d[c]):.2f}" if d[c] else "—"

        lines.append(
            f"| {tag} | {mean('accuracy')} | {mean('safety')} | {mean('clarity')} | {sum(d['hallucination'])} |"
        )
    if len(rater_scores) >= 2:
        r1, r2 = rater_scores[0], rater_scores[1]
        common = [k for k in r1 if k in r2 and k[2] != "hallucination"]
        kappa = cohen_kappa([r1[k] for k in common], [r2[k] for k in common])
        lines += [
            "",
            f"Agreement between the two raters (Cohen's kappa on 0-2 scores): {kappa:.2f} over {len(common)} scores.",
        ]
    (outdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--a", default=str(ROOT / "results" / "answers_base.jsonl"))
    s.add_argument("--b", default=str(ROOT / "results" / "answers_tuned.jsonl"))
    s.add_argument("--seed", type=int, default=7)
    m = sub.add_parser("summary")
    m.add_argument("--sheets", nargs="+", required=True)
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    args = ap.parse_args()
    if args.cmd == "sheet":
        make_sheet(args.a, args.b, Path(args.outdir), args.seed)
    else:
        summarize(args.sheets, Path(args.outdir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
