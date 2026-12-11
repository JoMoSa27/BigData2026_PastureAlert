"""Contract C2: one record per paddock and clear Sentinel-2 date (data/records.jsonl).

    python scripts/build_history.py --mock          # synthetic records, no internet (for parallel work)
    python scripts/build_history.py --days 365      # real records for config/paddocks.geojson

Each line has the same fields as service.model_context(), plus:
  "date"                  the image date used as "today"
  "forecast_is_observed"  True: in history, the "forecast" is the rain that actually fell the next 7 days
  "mock"                  True for synthetic records (never use them for the final evaluation)

Owner: Josué (integration). Consumers: Arturo (conversations) and Alan (physics checks).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pasturealert import rules, service  # noqa: E402
from pasturealert.sources import open_meteo, sentinel2  # noqa: E402


def make_context(name: str, date: str, s2: dict, wx: dict, image_age_days: int = 2) -> dict:
    """Build the same dict the model sees at run time, for one past date."""
    rec = {"sentinel2": s2, "weather": wx}
    return {
        "paddock": name,
        "date": date,
        "image_date": date,
        "image_age_days": image_age_days,
        "ndvi_mean": s2.get("ndvi_mean"),
        "ndvi_delta_15d": s2.get("ndvi_delta_15d"),
        "ndmi_mean": s2.get("ndmi_mean"),
        "valid_pixels_pct": s2.get("valid_pixels_pct"),
        "rain_7d_mm": wx.get("rain_7d_mm"),
        "forecast_7d_mm": wx.get("forecast_7d_mm"),
        "thi_max_next_7d": wx.get("thi_max_next_7d"),
        "thi_mean_next_7d": wx.get("thi_mean_next_7d"),  # used by rules.py; not part of the model context
        "forecast_is_observed": wx.get("forecast_is_observed", False),
        "rule_decision": rules.decide(rec, image_age_days),
    }


def real_history(paddock: service.Paddock, days: int) -> list[dict]:
    """Every reliable Sentinel-2 date of the paddock, with the weather around it."""
    rows = sentinel2.paddock_series(paddock.polygon, days=days)
    good = sorted(
        (r for r in rows if r["ndvi_mean"] is not None and r["valid_pixels_pct"] >= 60 and r["valid_pixels"] >= 10),
        key=lambda r: r["date"],
    )
    if not good:
        return []
    lat, lon = paddock.centroid
    first = dt.date.fromisoformat(good[0]["date"]) - dt.timedelta(days=8)
    last = min(dt.date.fromisoformat(good[-1]["date"]) + dt.timedelta(days=8), dt.date.today() - dt.timedelta(days=6))
    raw = open_meteo.fetch_archive(lat, lon, first, last)

    out = []
    for i, r in enumerate(good):
        day = dt.date.fromisoformat(r["date"])
        if day + dt.timedelta(days=7) > last:
            # the 7 days after this image are not in the weather archive yet: skip
            # instead of storing a truncated "forecast"
            continue
        earlier = [g for g in good[:i] if (day - dt.date.fromisoformat(g["date"])).days >= 10]
        s2 = {
            "reliable": True,
            "ndvi_mean": r["ndvi_mean"],
            "ndmi_mean": r["ndmi_mean"],
            "valid_pixels_pct": r["valid_pixels_pct"],
            "ndvi_delta_15d": round(r["ndvi_mean"] - earlier[-1]["ndvi_mean"], 3) if earlier else None,
        }
        out.append(make_context(paddock.name, r["date"], s2, open_meteo.summarize_window(raw, day)))
    return out


def mock_history(paddock: service.Paddock, n: int, rng: random.Random) -> list[dict]:
    """Synthetic but plausible records: a dry-season / rainy-season cycle with noise.

    Only for starting work before real data exists. Marked "mock": True.
    """
    out = []
    start = dt.date.today() - dt.timedelta(days=365)
    prev = None
    for k in range(n):
        day = start + dt.timedelta(days=int(k * 365 / n))
        rainy = 5 <= day.month <= 10  # Pacific slope rainy season May-October (IMN)
        ndvi = round(min(0.85, max(0.15, (0.65 if rainy else 0.38) + rng.gauss(0, 0.08))), 3)
        rain = round(max(0.0, rng.gauss(45 if rainy else 3, 20 if rainy else 4)), 1)
        fc = round(max(0.0, rng.gauss(40 if rainy else 4, 20 if rainy else 5)), 1)
        thi = round(rng.gauss(69 if rainy else 75, 4), 1)
        reliable = rng.random() > (0.35 if rainy else 0.1)
        s2 = {
            "reliable": reliable,
            "ndvi_mean": ndvi if reliable else None,
            "ndmi_mean": None,
            "valid_pixels_pct": rng.randint(70, 99) if reliable else rng.randint(0, 40),
            "ndvi_delta_15d": round(ndvi - prev, 3) if (reliable and prev is not None) else None,
        }
        if reliable:
            prev = ndvi
        # mock: the weekly mean runs about 5.5 THI units below the weekly hourly maximum (real 2026 records)
        wx = {
            "rain_7d_mm": rain,
            "forecast_7d_mm": fc,
            "thi_max_next_7d": thi,
            "thi_mean_next_7d": round(thi - 5.5, 1),
            "forecast_is_observed": True,
        }
        ctx = make_context(paddock.name, str(day), s2, wx)
        ctx["mock"] = True
        out.append(ctx)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paddocks", default=str(ROOT / "config" / "paddocks.geojson"))
    ap.add_argument("--out", default=str(ROOT / "data" / "records.jsonl"))
    ap.add_argument("--days", type=int, default=365, help="how far back to look for clear images")
    ap.add_argument("--mock", action="store_true", help="synthetic records, no internet")
    ap.add_argument("--mock-per-paddock", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.mock:
        # Fail fast with a clear message instead of failing once per paddock.
        missing = []
        for mod in ("pystac_client", "planetary_computer", "odc.stac", "rasterio", "pyproj", "shapely", "requests"):
            try:
                __import__(mod)
            except ImportError:
                missing.append(mod)
        if missing:
            print(
                f"Missing libraries: {missing}. Activate the project environment first: "
                "source .venv/bin/activate  (or: pip install -r requirements.txt)"
            )
            return 2

    rng = random.Random(args.seed)
    paddocks = service.load_paddocks(args.paddocks)
    records = []
    # Each paddock is appended to a .partial file as soon as it is done, so an
    # interrupted run keeps what it already downloaded. The final file is
    # replaced only at the end, and only if there is at least one record.
    partial = Path(args.out + ".partial")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_text("", encoding="utf-8")
    for p in paddocks:
        try:
            recs = mock_history(p, args.mock_per_paddock, rng) if args.mock else real_history(p, args.days)
        except Exception as e:  # noqa: BLE001 - one bad paddock must not stop the others
            print(f"{p.id}: FAILED {type(e).__name__}: {e}")
            continue
        print(f"{p.id} {p.name}: {len(recs)} records", flush=True)
        records += recs
        with open(partial, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if not records:
        # Never overwrite an existing file with an empty one.
        print(f"no records produced; {args.out} was left unchanged")
        return 1
    partial.replace(args.out)
    levels = {}
    for r in records:
        levels[r["rule_decision"]["level"]] = levels.get(r["rule_decision"]["level"], 0) + 1
    print(f"wrote {len(records)} records to {args.out}; levels: {levels}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
