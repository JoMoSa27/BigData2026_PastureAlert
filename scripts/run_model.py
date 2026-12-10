"""Ask a model every question of a test set and save the answers (checklist: base model testing).

    python scripts/run_model.py --tag base                                  # unmodified Qwen3-0.6B
    python scripts/run_model.py --tag tuned --adapter models/adapter         # fine-tuned

Test set (contract C5, written by Alan, never seen in training), one JSON per line:
  {"id": "t01", "question": "...", "context": {...record...} | null,
   "expected": "answer" | "redirect" | "abstain", "lang": "es" | "en", "notes": "..."}

Output: results/answers_<tag>.jsonl with the question, the raw model answer, the
validator result, the settings and the time per answer. Both runs use the same system
prompt and generation settings (model_io.GEN_SETTINGS).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasturealert import model_io  # noqa: E402
from pasturealert.llm import SYSTEM_PROMPT, user_turn  # noqa: E402
from pasturealert.message import validate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="name of this run, e.g. base or tuned")
    ap.add_argument("--base", default=model_io.BASE_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tests", default=str(ROOT / "data" / "test_blind.jsonl"))
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    args = ap.parse_args()

    tests = [json.loads(line) for line in open(args.tests, encoding="utf-8") if line.strip()]
    model, tok = model_io.load(args.base, args.adapter)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"answers_{args.tag}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for t in tests:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_turn(t.get("context"), t["question"])},
            ]
            t0 = time.time()
            answer = model_io.generate(model, tok, msgs)
            row = {
                "id": t["id"],
                "tag": args.tag,
                "question": t["question"],
                "expected": t.get("expected"),
                "answer": answer,
                "validator_errors": validate(answer, t["context"], t.get("lang", "es")) if t.get("context") else None,
                "seconds": round(time.time() - t0, 2),
                "settings": model_io.GEN_SETTINGS,
                "adapter": args.adapter,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{t['id']}: {answer[:80]!r}")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
