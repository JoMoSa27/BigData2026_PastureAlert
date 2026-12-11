"""Merge several conversation files into the final train/val split (contract C4).

    # 1. paddock conversations into their own folder
    python scripts/build_conversations.py --n 200 --holdout 4 --outdir data/parts/paddocks
    # 2. merge them with the manuals conversations (Arturo) and any hand-written gold examples
    python scripts/merge_datasets.py \\
        --part paddocks=data/parts/paddocks/train.jsonl,data/parts/paddocks/val.jsonl:200 \\
        --part manuals=data/parts/manuals.jsonl:80 \\
        --part gold=data/gold.jsonl:all

Each --part is NAME=FILE[,FILE...]:COUNT, where COUNT is how many lines to take
(random, fixed seed) or "all".

What it checks and fixes, so the final file follows the course format (day4-dataset-guide.md):
  - every line has exactly system, user and assistant messages and a "source"
  - the system prompt is the same on every line: lines with a different one are
    rewritten to llm.SYSTEM_PROMPT and counted (use --keep-system to refuse instead)
  - duplicated user turns are dropped
  - total must be 150-300 conversations; 95/5 train/validation split
It writes data/train.jsonl, data/val.jsonl and data/dataset_card.json (counts per part,
for the slides and the Hugging Face model card).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasturealert.llm import SYSTEM_PROMPT  # noqa: E402


def parse_part(spec: str) -> tuple[str, list[str], str]:
    name, rest = spec.split("=", 1)
    files, _, count = rest.rpartition(":")
    if not files:  # no ":COUNT" given
        files, count = rest, "all"
    return name, files.split(","), count


def check_line(c: dict) -> str | None:
    """Return a problem description, or None if the line is usable."""
    msgs = c.get("messages")
    if not isinstance(msgs, list) or [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        return "roles must be exactly system, user, assistant"
    if any(not str(m.get("content", "")).strip() for m in msgs[1:]):
        return "empty user or assistant message"
    if not c.get("source"):
        return "missing source"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", action="append", required=True, help="NAME=FILE[,FILE...]:COUNT")
    ap.add_argument("--outdir", default=str(ROOT / "data"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-system", action="store_true", help="reject lines with another system prompt")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    merged, seen, card = [], set(), {"parts": {}, "system_prompt_rewritten": 0, "rejected": {}}
    for spec in args.part:
        name, files, count = parse_part(spec)
        lines = []
        for f in files:
            for i, raw in enumerate(open(f, encoding="utf-8"), 1):
                if not raw.strip():
                    continue
                try:
                    c = json.loads(raw)
                except json.JSONDecodeError:
                    card["rejected"][f"{f}:{i}"] = "not valid JSON"
                    continue
                problem = check_line(c)
                if problem:
                    card["rejected"][f"{f}:{i}"] = problem
                    continue
                if c["messages"][0]["content"] != SYSTEM_PROMPT:
                    if args.keep_system:
                        card["rejected"][f"{f}:{i}"] = "different system prompt"
                        continue
                    c["messages"][0]["content"] = SYSTEM_PROMPT
                    card["system_prompt_rewritten"] += 1
                lines.append(c)
        rng.shuffle(lines)
        taken = 0
        for c in lines:
            if count != "all" and taken >= int(count):
                break
            key = c["messages"][1]["content"]
            if key in seen:
                continue
            seen.add(key)
            merged.append(c)
            taken += 1
        card["parts"][name] = {"available": len(lines), "taken": taken, "files": files}
        print(f"{name}: took {taken} of {len(lines)} valid lines")

    rng.shuffle(merged)
    n_val = max(1, round(len(merged) * 0.05))
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for fname, part in (("val.jsonl", merged[:n_val]), ("train.jsonl", merged[n_val:])):
        with open(out / fname, "w", encoding="utf-8") as f:
            for c in part:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    card.update({"total": len(merged), "train": len(merged) - n_val, "val": n_val})
    (out / "dataset_card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False))
    print(
        f"total {len(merged)} (train {len(merged) - n_val}, val {n_val}); "
        f"system prompt rewritten on {card['system_prompt_rewritten']} lines; rejected {len(card['rejected'])}"
    )
    if not 150 <= len(merged) <= 300:
        print("WARNING: the course asks for 150-300 conversations")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
