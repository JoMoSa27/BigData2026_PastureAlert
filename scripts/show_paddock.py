"""Muestra los datos de un potrero para etiquetado ciego.

Uso:
    python scripts/show_paddock.py                  # todos los potreros
    python scripts/show_paddock.py "Paddock 1"      # uno (busqueda parcial)

Muestra, por potrero, el ultimo record con los campos que necesitas para
aplicar rules.py tu mismo. NO muestra rule_decision: para mantener el
etiquetado ciego, el rater debe llegar a su propio juicio.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "data" / "records.jsonl"

sys.path.insert(0, str(ROOT))
from pasturealert import rules  # noqa: E402


def latest_per_paddock(records: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in records:
        pdk = r.get("paddock")
        if not pdk:
            continue
        d = str(r.get("image_date") or r.get("date") or "")
        prev = out.get(pdk)
        if prev is None or d > str(prev.get("image_date") or prev.get("date") or ""):
            out[pdk] = r
    return out


def main() -> int:
    query = sys.argv[1] if len(sys.argv) > 1 else None

    if not RECORDS.exists():
        print(f"No existe {RECORDS}")
        return 1

    records = [json.loads(line) for line in RECORDS.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest = latest_per_paddock(records)

    if query:
        latest = {k: v for k, v in latest.items() if query.lower() in k.lower()}
    if not latest:
        print(f"Ningun potrero coincide con {query!r}")
        return 1

    th = rules.THRESHOLDS
    print("Umbrales de rules.py (aplicados a mano por el rater):")
    print(f"  NDVI < {th['ndvi_alarm']}            -> alarma de pasto")
    print(f"  THI  >= {th['thi_moderate']}            -> estres moderado")
    print(f"  THI  >= {th['thi_severe']}            -> estres severo")
    print(f"  imagen > {th['max_image_age_days']} dias        -> sin dato fiable")
    print(f"  forecast_7d >= {th['rain_rescue_mm']} mm   -> rescata de rojo a amarillo")
    print("  pixeles validos < 60 %  -> sin dato fiable (decision del equipo)")
    print()

    for pdk in sorted(latest):
        r = latest[pdk]
        print(f"=== {pdk} ===")
        print(f"  fecha imagen:    {r.get('image_date') or r.get('date')}  (edad {r.get('image_age_days')} dias)")
        print(f"  NDVI medio:      {r.get('ndvi_mean')}   (delta 15d: {r.get('ndvi_delta_15d')})")
        print(f"  NDMI medio:      {r.get('ndmi_mean')}")
        print(f"  pixeles validos: {r.get('valid_pixels_pct')} %")
        print(f"  lluvia 7d:       {r.get('rain_7d_mm')} mm")
        print(f"  pronostico 7d:   {r.get('forecast_7d_mm')} mm")
        print(f"  THI max 7d:      {r.get('thi_max_next_7d')}")
        print()


if __name__ == "__main__":
    sys.exit(main())
