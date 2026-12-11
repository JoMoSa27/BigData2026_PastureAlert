"""Genera las predicciones del set ciego (data/test_predictions.jsonl)."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasturealert import chat, service  # noqa: E402

BLIND = ROOT / "data" / "test_blind.jsonl"
RECORDS = ROOT / "data" / "records.jsonl"
OUT = ROOT / "data" / "test_predictions.jsonl"

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def latest_record_per_paddock(records: list[dict]) -> dict[str, dict]:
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

def nested_from_flat(r: dict) -> tuple[dict, dict]:
    sat = {
        "reliable": r.get("reliable"),
        "ndvi_mean": r.get("ndvi_mean"),
        "ndmi_mean": r.get("ndmi_mean"),
        "image_date": r.get("image_date"),
    }
    if sat["reliable"] is None:
        vp = r.get("valid_pixels_pct")
        sat["reliable"] = (vp is not None and vp >= 60 and sat["ndvi_mean"] is not None)
    wx = {
        "forecast_7d_mm": r.get("forecast_7d_mm"),
        "thi_max_next_7d": r.get("thi_max_next_7d"),
        "rain_7d_mm": r.get("rain_7d_mm"),
    }
    return sat, wx

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="es")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    blind = read_jsonl(BLIND)
    records = read_jsonl(RECORDS)
    if not blind or not records:
        print("Faltan datos.")
        return 1

    by_pdk = latest_record_per_paddock(records)
    out_rows = []

    for b in blind:
        pdk = b.get("paddock")
        question = b["question"]
        
        if not pdk:
            ans = chat.answer(question, None, args.lang)
            out_rows.append({"id": b["id"], "alarm": None, "level": None, "answer": ans["answer"], "mode": ans["mode"]})
            continue

        rec = by_pdk.get(pdk)
        if not rec:
            out_rows.append({"id": b["id"], "alarm": None, "level": None, "answer": "No data", "mode": "error"})
            continue

        sat, wx = nested_from_flat(rec)
        rec_nested = rec.copy()
        rec_nested["sentinel2"] = sat
        rec_nested["weather"] = wx
        rec_nested["decision"] = rec_nested.get("rule_decision")
        
        ctx = service.model_context(rec_nested)
        ans = chat.answer(question, ctx, args.lang)
        
        # ESTA ES LA LÍNEA QUE FALTABA:
        rd = ctx["rule_decision"]
        
        out_rows.append({
            "id": b["id"], 
            "alarm": rd["alarm"], 
            "level": rd["level"], 
            "answer": ans["answer"], 
            "mode": ans["mode"]
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    print(f"[run_blind] {len(out_rows)} predicciones escritas en {args.out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())