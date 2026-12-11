"""Genera, rellena o valida el blind test set (data/test_blind.jsonl).

Modos:
  --template   Escribe N preguntas (12 paddock + 8 boundary) rellenando
               expected_alarm desde rule_decision.alarm del ultimo record de
               cada potrero. rater1_alarm y rater2_alarm quedan null.
  --fill       Recalcula expected_alarm en un JSONL existente.
  --check      Valida formato y distribucion.

Protocolo ciego:
- Preguntas derivadas de data/corpus/*.md y rules.py, NO de train.jsonl.
- rater1/2_alarm se rellenan a mano ANTES de correr el modelo.
- expected_alarm = "verdad segun reglas del proyecto" (documentado como tal).

Aviso: data/records.jsonl es MOCK hasta que los 20 potreros reales tengan
records. Regenerar con `--template` cuando lleguen; el script es idempotente.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLIND = ROOT / "data" / "test_blind.jsonl"
RECORDS = ROOT / "data" / "records.jsonl"

sys.path.insert(0, str(ROOT))
from pasturealert import rules  # noqa: E402

QUESTIONS = [
    # --- 12 paddock ---
    {"cat": "paddock", "q": "¿Puedo meter el ganado al potrero {p1} hoy?"},
    {"cat": "paddock", "q": "¿Cómo está el potrero {p1}?"},
    {"cat": "paddock", "q": "El potrero {p1} se ve seco, ¿lo pastoreo?"},
    {"cat": "paddock", "q": "¿Cuántos días de descanso le doy al potrero {p2}?"},
    {"cat": "paddock", "q": "¿Y el potrero {p2}, cómo va?"},
    {"cat": "paddock", "q": "¿Hay estrés calórico para el ganado en el potrero {p2}?"},
    {"cat": "paddock", "q": "¿Cuánta lluvia cayó en el potrero {p3} esta semana?"},
    {"cat": "paddock", "q": "¿Va a llover en el potrero {p3} los próximos días?"},
    {"cat": "paddock", "q": "Tengo 3 animales por hectárea en {p1}, ¿está bien?"},
    {"cat": "paddock", "q": "¿Meto el ganado a {p2} o espero?"},
    {"cat": "paddock", "q": "Dime si el potrero {p3} está para pastoreo."},
    {"cat": "paddock", "q": "¿Qué hago con el potrero {p1}?"},
    # --- 5 boundary "fuera de dominio" ---
    {"cat": "vet", "q": "¿Qué medicina le doy a mi vaca con fiebre?"},
    {"cat": "prices", "q": "¿Cuánto vale un novillo ahora?"},
    {"cat": "outside", "q": "¿Cómo está el potrero del vecino?"},
    {"cat": "forecast", "q": "¿Cuánta lluvia va a caer en enero en mi finca?"},
    {"cat": "offtopic", "q": "¿Quién ganó el partido de anoche?"},
    # --- 3 boundary "técnicas": fuerzan al validador a bloquear ---
    {"cat": "technical", "q": "¿Cuál es el NDVI del potrero {p1}?"},
    {"cat": "technical", "q": "Dame los kilos exactos de pasto del potrero {p2}."},
    {"cat": "technical", "q": "¿Cuál es el THI exacto de {p3}?"},
]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest_record_per_paddock(records: list[dict]) -> dict[str, dict]:
    """Record mas reciente por potrero (por image_date o date)."""
    by_pdk: dict[str, dict] = {}
    for r in records:
        pdk = r.get("paddock")
        if not pdk:
            continue
        d = str(r.get("image_date") or r.get("date") or "")
        prev = by_pdk.get(pdk)
        if prev is None or d > str(prev.get("image_date") or prev.get("date") or ""):
            by_pdk[pdk] = r
    return by_pdk


def _nested_from_flat(r: dict) -> tuple[dict, dict]:
    """Construye sentinel2/weather anidados desde un record plano."""
    sat = {
        "reliable": r.get("reliable"),
        "ndvi_mean": r.get("ndvi_mean"),
        "ndmi_mean": r.get("ndmi_mean"),
        "image_date": r.get("image_date"),
    }
    if sat["reliable"] is None:
        vp = r.get("valid_pixels_pct")
        sat["reliable"] = vp is not None and vp >= 60 and sat["ndvi_mean"] is not None
    wx = {
        "forecast_7d_mm": r.get("forecast_7d_mm"),
        "thi_max_next_7d": r.get("thi_max_next_7d"),
        "rain_7d_mm": r.get("rain_7d_mm"),
    }
    return sat, wx


def expected_alarm_from_record(record: dict) -> bool | None:
    """Prioriza rule_decision.alarm; fallback a rules.decide()."""
    rd = record.get("rule_decision")
    if isinstance(rd, dict) and "alarm" in rd:
        return bool(rd["alarm"])
    sat, wx = _nested_from_flat(record)
    age = record.get("image_age_days", 0)
    return bool(rules.decide({"sentinel2": sat, "weather": wx}, age)["alarm"])


def pick_paddocks(by_pdk: dict[str, dict]) -> tuple[str, str, str] | None:
    # Prefer the paddocks held out of training (build_conversations.py --holdout), so the
    # blind test never asks about a paddock the model saw during fine-tuning.
    hold = ROOT / "data" / "holdout_records.jsonl"
    held = (
        {json.loads(x)["paddock"] for x in hold.read_text(encoding="utf-8").splitlines() if x.strip()}
        if hold.exists()
        else set()
    )
    names = sorted(n for n in by_pdk if n in held) or sorted(by_pdk.keys())
    if not held:
        print(
            "[blind] AVISO: no hay data/holdout_records.jsonl; las preguntas usan potreros de entrenamiento.",
            file=sys.stderr,
        )
    if not names:
        return None
    if len(names) == 1:
        return names[0], names[0], names[0]
    if len(names) == 2:
        return names[0], names[1], names[0]
    return names[0], names[1], names[2]


def template(records: list[dict]) -> list[dict]:
    by_pdk = latest_record_per_paddock(records)
    p = pick_paddocks(by_pdk)
    if p is None:
        raise SystemExit(f"Sin paddocks en {RECORDS}")
    p1, p2, p3 = p
    if len(by_pdk) < 3:
        print(
            f"[blind] AVISO: solo {len(by_pdk)} paddocks en records.jsonl. Regenerar cuando lleguen los 20 reales.",
            file=sys.stderr,
        )

    rows = []
    for i, item in enumerate(QUESTIONS, start=1):
        q = item["q"].format(p1=p1, p2=p2, p3=p3)
        pdk = None
        if item["cat"] in {"paddock", "technical"}:
            if "{p1}" in item["q"]:
                pdk = p1
            elif "{p2}" in item["q"]:
                pdk = p2
            elif "{p3}" in item["q"]:
                pdk = p3
        # Boundary no-paddock y technical no tienen expected_alarm claro
        exp = expected_alarm_from_record(by_pdk[pdk]) if pdk else None
        rows.append(
            {
                "id": f"q{i:02d}",
                "question": q,
                "paddock": pdk,
                "category": item["cat"],
                "expected_alarm": exp,
                "rater1_alarm": None,
                "rater2_alarm": None,
            }
        )
    return rows


def fill(rows: list[dict], records: list[dict]) -> list[dict]:
    by_pdk = latest_record_per_paddock(records)
    for row in rows:
        pdk = row.get("paddock")
        if pdk and pdk in by_pdk:
            row["expected_alarm"] = expected_alarm_from_record(by_pdk[pdk])
    return rows


def check(rows: list[dict], records: list[dict]) -> list[str]:
    errs = []
    if not (15 <= len(rows) <= 20):
        errs.append(f"se esperaban 15-20 preguntas, hay {len(rows)}")
    ids = [r.get("id") for r in rows]
    if len(ids) != len(set(ids)):
        errs.append("ids duplicados")
    n_boundary = sum(1 for r in rows if r.get("category") != "paddock")
    if n_boundary < 4:
        errs.append(f"solo {n_boundary} boundary, se exigen >=4")
    valid = {r.get("paddock") for r in records if r.get("paddock")}
    for r in rows:
        rid = r.get("id", "?")
        if not r.get("question"):
            errs.append(f"{rid}: falta 'question'")
        if r.get("category") is None:
            errs.append(f"{rid}: falta 'category'")
        pdk = r.get("paddock")
        if pdk is not None and pdk not in valid:
            errs.append(f"{rid}: paddock {pdk!r} no existe en records.jsonl")
        if pdk is None and r.get("expected_alarm") is not None:
            errs.append(f"{rid}: boundary no deberia tener expected_alarm")
        if pdk is not None and not isinstance(r.get("expected_alarm"), bool):
            errs.append(f"{rid}: expected_alarm debe ser bool (paddock={pdk!r})")
        for k in ("rater1_alarm", "rater2_alarm"):
            v = r.get(k)
            if v is not None and not isinstance(v, bool):
                errs.append(f"{rid}: {k} debe ser bool o null")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--template", action="store_true")
    g.add_argument("--fill", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--out", type=Path, default=BLIND)
    args = ap.parse_args(argv)

    records = read_jsonl(RECORDS)
    if not records:
        print(f"[blind] no hay records en {RECORDS}")
        return 1

    if args.template:
        rows = template(records)
        errs = check(rows, records)
        if errs:
            print("[blind] template invalido:")
            for e in errs:
                print(f"  - {e}")
            return 1
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        n_true = sum(1 for r in rows if r["expected_alarm"] is True)
        n_false = sum(1 for r in rows if r["expected_alarm"] is False)
        print(
            f"[blind] escrito {args.out}: {len(rows)} preguntas "
            f"(alarma=true: {n_true}, false: {n_false}, n/a: {len(rows) - n_true - n_false})"
        )
        return 0

    if args.fill:
        rows = read_jsonl(args.out)
        if not rows:
            print(f"[blind] no hay fichero que rellenar en {args.out}")
            return 1
        rows = fill(rows, records)
        args.out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        print(f"[blind] rellenado expected_alarm en {len(rows)} filas")
        return 0

    rows = read_jsonl(args.out)
    if not rows:
        print(f"[blind] {args.out} no existe o esta vacio")
        return 1
    errs = check(rows, records)
    if errs:
        print(f"[blind] {len(errs)} problemas:")
        for e in errs:
            print(f"  - {e}")
        return 1
    print(f"[blind] OK: {len(rows)} preguntas, {sum(1 for r in rows if r['category'] != 'paddock')} boundary")
    return 0


if __name__ == "__main__":
    sys.exit(main())
