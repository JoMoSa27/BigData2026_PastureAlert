"""Ask a model every question of a test set and save the answers (checklist: base model testing).

    python scripts/run_model.py --tag base                                  # unmodified Qwen3-0.6B
    python scripts/run_model.py --tag tuned --adapter models/adapter         # fine-tuned (LoRA folder)
    python scripts/run_model.py --tag base  --gguf hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0          # GGUF via Ollama
    python scripts/run_model.py --tag tuned --gguf hf.co/<user>/<repo>:Q8_0
Use the same backend (both --gguf, or both transformers) for base and tuned, so the
comparison measures the fine-tuning and not the runtime or the quantization.

Test set (contract C5, written by Alan, never seen in training), one JSON per line:
  {"id": "t01", "question": "...", "context": {...record...} | null,
   "expected": "answer" | "redirect" | "abstain", "lang": "es" | "en", "notes": "..."}
or the build_blind_test.py format, which names the paddock instead of embedding it:
  {"id": "q01", "question": "...", "paddock": "GTE-04" | null, "category": "paddock" | "vet" | ...}
The context is then the latest record of that paddock (holdout_records.jsonl first,
then records.jsonl), and `expected` follows from the category.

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

# Category of build_blind_test.py -> expected behaviour (same mapping as chat.BOUNDARY_ANSWERS).
EXPECTED = {
    "paddock": "answer",
    "technical": "answer",
    "vet": "redirect",
    "outside": "redirect",
    "forecast": "redirect",
    "prices": "abstain",
    "offtopic": "abstain",
}


def latest_records() -> dict[str, dict]:
    """Latest record per paddock; held-out records win over training records."""
    latest: dict[str, dict] = {}
    for name in ("records.jsonl", "holdout_records.jsonl"):
        path = ROOT / "data" / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["paddock"] not in latest or r["date"] >= latest[r["paddock"]]["date"]:
                    latest[r["paddock"]] = r
    return latest


def normalise(t: dict, latest: dict[str, dict]) -> dict:
    """Bring a test row to the C5 shape (context + expected)."""
    if "context" not in t:
        name = t.get("paddock")
        if name and name not in latest:
            raise SystemExit(f"{t['id']}: paddock {name!r} is not in data/records.jsonl; rebuild the blind test")
        t["context"] = latest[name] if name else None
    t.setdefault("expected", EXPECTED.get(t.get("category", ""), None))
    return t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="name of this run, e.g. base or tuned")
    ap.add_argument("--base", default=model_io.BASE_MODEL)
    ap.add_argument("--adapter", default=None, help="LoRA folder (transformers backend)")
    ap.add_argument("--gguf", default=None, help="Ollama model name of a GGUF, e.g. hf.co/<user>/<repo>:Q8_0")
    ap.add_argument("--tests", default=str(ROOT / "data" / "test_blind.jsonl"))
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    args = ap.parse_args()

    latest = latest_records()
    tests = [normalise(json.loads(line), latest) for line in open(args.tests, encoding="utf-8") if line.strip()]
    if args.gguf:

        def ask(msgs):
            return model_io.ollama_generate(args.gguf, msgs)
    else:
        model, tok = model_io.load(args.base, args.adapter)

        def ask(msgs):
            return model_io.generate(model, tok, msgs)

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
            answer = ask(msgs)
            row = {
                "id": t["id"],
                "tag": args.tag,
                "question": t["question"],
                "expected": t.get("expected"),
                "answer": answer,
                "validator_errors": validate(answer, t["context"], t.get("lang", "es")) if t.get("context") else None,
                "seconds": round(time.time() - t0, 2),
                "settings": model_io.GEN_SETTINGS,
                "model": args.gguf or args.adapter or args.base,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{t['id']}: {answer[:80]!r}")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
