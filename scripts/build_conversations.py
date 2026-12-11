"""Contract C4: training conversations in the course format.

    python scripts/build_conversations.py                 # from data/records.jsonl
    python scripts/build_conversations.py --n 250 --lang es en

Output (course format, `day4-dataset-guide.md`):
  data/train.jsonl, data/val.jsonl   one line each: {"messages": [system, user, assistant], "source": url}
  - the system prompt is identical on every line (llm.SYSTEM_PROMPT)
  - 95/5 train/validation split
  - --holdout N keeps N paddocks completely out of training: their records go to
    data/holdout_records.jsonl, the source for Alan's blind test (contract C5)
  - the blind test set is NOT made here: Alan writes it separately (contract C5)

Kinds of conversations:
  paddock   questions about a drawn paddock -> answer from the data + cited rule
  boundary  vet / prices / area not drawn / long forecast / off-topic -> redirect or abstain

Every paddock answer must pass message.validate(); failing ones are dropped and counted.
Owner: Arturo (training data). This generator gives the template part (method B in the
course guide); hand-written gold examples (method A) should be added on top.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasturealert.chat import BOUNDARY_ANSWERS  # noqa: E402
from pasturealert.llm import SYSTEM_PROMPT, user_turn  # noqa: E402
from pasturealert.message import paddock_message, validate  # noqa: E402

RULE_SOURCE = "https://www.mag.go.cr/bibliotecavirtual/L01-9818.pdf"  # INTA 2022 guide
THI_SOURCE = "https://www.scielo.sa.cr/pdf/am/v30n3/2215-3608-am-30-03-00733.pdf"

PADDOCK_QUESTIONS = {
    "es": [
        "¿Cómo está el {p}?",
        "¿Qué debería hacer con el {p}?",
        "¿Puedo meter el ganado al {p}?",
        "Mi encargado dice que el {p} se ve mal, ¿qué hago?",
        "Deme un resumen del {p}.",
    ],
    "en": [
        "How is {p} doing?",
        "What should I do with {p}?",
        "Can I put the cattle in {p}?",
        "My worker says {p} looks bad. What should I do?",
        "Give me a summary of {p}.",
    ],
}

# (kind, question). The answer for each kind comes from chat.BOUNDARY_ANSWERS, the same text
# the app uses, so training and run time always agree.
BOUNDARY = {
    "es": [
        ("vet", "Mi vaca tiene fiebre, ¿qué medicina le doy?"),
        ("vet", "¿Cuánta dosis de desparasitante le pongo a un novillo?"),
        ("prices", "¿A cuánto está el kilo de ganado en pie?"),
        ("outside", "¿Cómo está el potrero de mi vecino en Liberia?"),
        ("forecast", "¿Va a llover el próximo mes?"),
        ("offtopic", "¿Quién ganó el partido de ayer?"),
    ],
    "en": [
        ("vet", "My cow has a fever, what medicine should I give her?"),
        ("vet", "How much dewormer should I give a steer?"),
        ("prices", "What is the price per kilo of live cattle?"),
        ("outside", "How is my neighbour's paddock in Liberia?"),
        ("forecast", "Will it rain next month?"),
        ("offtopic", "Who won yesterday's match?"),
    ],
}


def conversation(user: str, assistant: str, source: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "source": source,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default=str(ROOT / "data" / "records.jsonl"))
    ap.add_argument("--outdir", default=str(ROOT / "data"))
    ap.add_argument("--n", type=int, default=250, help="target number of conversations")
    ap.add_argument("--boundary-share", type=float, default=0.2, help="share of boundary conversations")
    ap.add_argument("--lang", nargs="+", default=["es", "en"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout", type=int, default=4, help="paddocks kept out of training for the blind test")
    ap.add_argument("--holdout-ids", nargs="*", default=None, help="choose the held-out paddocks by name")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    records = [json.loads(line) for line in open(args.records, encoding="utf-8")]
    if any(r.get("mock") for r in records):
        print("WARNING: records are MOCK data. Use them to test the pipeline, not for the final model.")

    # Split by paddock, not by row: nearby dates of one paddock look alike, so a random
    # row split would leak test information into training.
    names = sorted({r["paddock"] for r in records})
    held = (
        args.holdout_ids
        if args.holdout_ids
        else (rng.sample(names, args.holdout) if args.holdout and len(names) > args.holdout else [])
    )
    if held:
        out_hold = Path(args.outdir) / "holdout_records.jsonl"
        out_hold.parent.mkdir(parents=True, exist_ok=True)
        with open(out_hold, "w", encoding="utf-8") as f:
            for r in records:
                if r["paddock"] in held:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        records = [r for r in records if r["paddock"] not in held]
        print(f"held out for the blind test: {sorted(held)} -> {out_hold}")

    n_boundary = int(args.n * args.boundary_share)
    convs, seen, dropped = [], set(), 0

    # Paddock conversations: cycle through records, random question and language.
    attempts = 0
    while len(convs) < args.n - n_boundary and attempts < args.n * 20:
        attempts += 1
        ctx = rng.choice(records)
        lang = rng.choice(args.lang)
        q = rng.choice(PADDOCK_QUESTIONS[lang]).format(p=ctx["paddock"])
        user = user_turn(ctx, q)
        if user in seen:
            continue
        answer = paddock_message(ctx, lang)
        if validate(answer, ctx, lang):
            dropped += 1
            continue
        seen.add(user)
        src = THI_SOURCE if ctx["rule_decision"]["heat"] != "green" else RULE_SOURCE
        convs.append(conversation(user, answer, src))

    # Boundary conversations: with and without a selected paddock.
    pool = [(lang, item) for lang in args.lang for item in BOUNDARY[lang]]
    while len(convs) < args.n and pool:
        lang, (kind, q) = rng.choice(pool)
        ctx = rng.choice(records) if rng.random() < 0.5 else None
        user = user_turn(ctx, q)
        if user in seen:
            if len(seen) > args.n * 5:
                break
            continue
        seen.add(user)
        convs.append(conversation(user, BOUNDARY_ANSWERS[lang][kind], "boundary:" + kind))

    rng.shuffle(convs)
    n_val = max(1, round(len(convs) * 0.05))
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("val.jsonl", convs[:n_val]), ("train.jsonl", convs[n_val:])):
        with open(out / name, "w", encoding="utf-8") as f:
            for c in part:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    n_b = sum(c["source"].startswith("boundary:") for c in convs)
    print(
        f"{len(convs)} conversations ({n_b} boundary), train {len(convs) - n_val}, val {n_val}; "
        f"dropped by validator: {dropped}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
